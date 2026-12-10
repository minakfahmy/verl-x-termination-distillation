#!/usr/bin/env python3
"""SWE-bench Pro CPU qualification driver (COMPUTE NODE ONLY; docs/SWEPRO_QUALIFICATION.md).

Runs the gold patch and the empty patch of a few instances through OUR grade path:
  swebench_pro.plan(verifier="v2") -> apptainer exec (BASE_FLAGS, --network none, fresh ext3 overlay)
  -> entryscript_v2 (apply patch, run the task's own tests/test.sh) -> swebench_pro.grade_v2 (official
  f2p | p2p <= PASSED criterion on logs/output.json; the verifier's reward.txt is only cross-checked).

Also measures `apptainer exec` start-up latency (subcommand `latency`).

Stdlib only. Refuses to run on a login host or outside a Slurm job. Image code runs only inside the
container; this process only creates files, starts apptainer, and reads size-capped result files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verlx_harness.bench import agent as ag  # noqa: E402
from verlx_harness.bench import swebench_pro as pro  # noqa: E402
from verlx_harness.bench.common import RunRecord, build_plan, check_image_ref, load_records  # noqa: E402

LOGIN = (r"^login", r"\.login-", r"^turing$", r"^turing\.", r"^head")
GRADE_ENV: dict = {}   # --env HOME=/root is overridden by Apptainer under --no-home (MEASURED job <job-id>);
                       # entryscript_v2 exports HOME=/root itself and records it in workspace/home.txt


def check_host():
    h = socket.gethostname().lower()
    if not h or any(re.search(p, h) for p in LOGIN):
        sys.exit(f"refusing: login-like host {h!r}")
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("refusing: not inside a Slurm job")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_overlay(path: Path, size_mb: int, apptainer: str) -> float:
    """`apptainer overlay create --size N` (ext3, user-owned upper/work dirs). On the compute nodes the mkfs.ext3
    on PATH (spack e2fsprogs 1.47.3) cannot find its own mke2fs.conf ("Couldn't init profile successfully
    (error: 22)", MEASURED jobs <job-id>/<job-id>), so MKE2FS_CONFIG points at the system /etc/mke2fs.conf
    (MEASURED working in job <job-id>). Returns the wall time."""
    t = time.time()
    if path.exists():
        raise SystemExit(f"overlay exists: {path}")
    env = dict(os.environ)
    if os.access("/etc/mke2fs.conf", os.R_OK):
        env["MKE2FS_CONFIG"] = "/etc/mke2fs.conf"
    subprocess.run([apptainer, "overlay", "create", "--size", str(int(size_mb)), str(path)], check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300)
    return time.time() - t


def run_argv(argv, timeout_s: float, log_path: Path):
    t = time.time()
    with open(log_path, "wb") as log:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            rc = p.wait()
            timed_out = True
    return rc, timed_out, time.time() - t


def audit(argv, overlay):
    pairs = list(zip(argv, argv[1:]))
    assert ("--network", "none") in pairs, "argv lacks --network none"
    assert ("--overlay", overlay) in pairs, "argv lacks the per-run overlay"
    assert "--nv" not in argv and "--writable-tmpfs" not in argv


def load_instances(args):
    rows = {r["instance_id"]: pro.parse_instance(r) for r in load_records(args.inputs, "rows.jsonl")}
    out = []
    for line in (Path(args.inputs) / "instances.tsv").read_text().splitlines():
        if not line.strip():
            continue
        idx, iid, ref = line.split("\t")
        check_image_ref(ref)
        out.append((idx, rows[iid], ref))
    return out


EXTRACT_FLAGS = ("--containall", "--cleanenv", "--no-home", "--no-mount", "hostfs,cwd,tmp", "--pid", "--ipc", "--uts",
                 "--no-privs", "--network", "none")


def _rm_tree(path: Path):
    """Delete a copy we extracted (never follows symlinks; makes read-only dirs writable first)."""
    import shutil
    import stat as st_

    def onerr(fn, p, exc):
        try:
            parent = os.path.dirname(p)
            os.chmod(parent, os.lstat(parent).st_mode | st_.S_IWUSR | st_.S_IXUSR)
            if os.path.isdir(p) and not os.path.islink(p):
                os.chmod(p, os.lstat(p).st_mode | st_.S_IWUSR | st_.S_IXUSR)
            fn(p)
        except OSError:
            pass
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path, onerror=onerr)


def tree_meta(root: Path) -> dict:
    """sha256 over the sorted (path, type, size, mode) list; no content is read. Plus totals."""
    import stat as st_
    h, n, size, rows = hashlib.sha256(), 0, 0, []
    for d, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            fp = os.path.join(d, name)
            s_ = os.lstat(fp)
            kind = "l" if st_.S_ISLNK(s_.st_mode) else "d" if st_.S_ISDIR(s_.st_mode) else "f"
            rows.append(f"{os.path.relpath(fp, root)}\0{kind}\0{s_.st_size if kind == 'f' else 0}\0{st_.S_IMODE(s_.st_mode):o}")
            n += 1
            size += s_.st_size if kind == "f" else 0
    for r in sorted(rows):
        h.update(r.encode("utf-8", "surrogateescape") + b"\n")
    return {"tree_meta_sha256": h.hexdigest(), "entries": n, "file_bytes": size}


def extract_home(apptainer: str, sif: Path, dest: Path) -> dict:
    """Fresh per-run HOME: a copy of the image's /root (possibly empty), made inside a container that sees only
    /dest (network none). §12.A."""
    dest.mkdir(parents=True, exist_ok=False)
    t = time.time()
    r = subprocess.run([apptainer, "exec", *EXTRACT_FLAGS, "--bind", f"{dest}:/dest:rw", str(sif), "/bin/sh", "-c",
                        "if [ -d /root ] && [ -n \"$(ls -A /root 2>/dev/null)\" ]; then cp -a /root/. /dest/; fi; "
                        "echo ROOT_ENTRIES=$(ls -A /root 2>/dev/null | wc -l)"], capture_output=True, text=True,
                       timeout=1800)
    kv = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
    info = {"home_extract_rc": r.returncode, "home_extract_s": round(time.time() - t, 2),
            "image_root_entries": kv.get("ROOT_ENTRIES"), "home_extract_err": r.stderr[-300:]}
    if r.returncode == 0:
        info.update({"home_" + k: v for k, v in tree_meta(dest).items()})
    return info


def extract_repo(apptainer: str, sif: Path, dest: Path) -> dict:
    """Copy the image's /app into a fresh user-owned host dir, from INSIDE a container that sees only /dest
    (network none). Also counts the image's own /tmp entries (they are hidden by the /tmp bind)."""
    dest.mkdir(parents=True, exist_ok=False)
    t = time.time()
    # The compute nodes have no host git (MEASURED, job <job-id>), so git runs inside the same container, on /dest.
    script = ("cp -a /app/. /dest/ && echo TMP_ENTRIES=$(ls -A /tmp | wc -l) && "
              "echo GIT_HEAD=$(git -c safe.directory=/dest -C /dest rev-parse HEAD) && "
              "echo GIT_STATUS_SHA256=$(git -c safe.directory=/dest -C /dest status --porcelain=v1 | sha256sum | cut -c1-64)")
    r = subprocess.run([apptainer, "exec", *EXTRACT_FLAGS, "--bind", f"{dest}:/dest:rw", str(sif), "/bin/sh", "-c",
                        script], capture_output=True, text=True, timeout=3600)
    wall = time.time() - t
    kv = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
    info = {"extract_rc": r.returncode, "extract_s": round(wall, 2), "image_tmp_entries": kv.get("TMP_ENTRIES"),
            "git_head": kv.get("GIT_HEAD"), "git_status_sha256": kv.get("GIT_STATUS_SHA256"),
            "extract_err": r.stderr[-300:]}
    if r.returncode == 0:
        info.update(tree_meta(dest))
    return info


def link_sif(sif_src: Path, plan_sif: str):
    p = Path(plan_sif)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.symlink_to(sif_src)


def cmd_grade(args):
    check_host()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    results = out / "results.jsonl"
    kinds = args.kinds.split(",")
    only = set(args.only.split(",")) if args.only else None
    for idx, inst, ref in load_instances(args):
        if only is not None and idx not in only:
            continue
        sif_src = Path(args.sif_src) / f"swepro-{idx}.sif"
        if not sif_src.is_file():
            rec = {"idx": idx, "instance_id": inst["instance_id"], "repo": inst["repo"], "image": ref,
                   "terminal": "infra_error", "success": False, "flags": ["infra:sif_missing"], "kind": "all"}
            with open(results, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{idx} SIF missing; recorded as infra_error", flush=True)
            continue
        sif_sha = sha256_file(sif_src)
        for kind in kinds:
            rd = out / f"{idx}-{kind}"
            (rd / "workspace").mkdir(parents=True)
            (rd / "logs").mkdir()
            if kind not in ("gold", "empty", "agent"):
                raise SystemExit(f"bad kind {kind}")
            if kind == "agent":       # pilot (§14): the patch the harness extracted from the agent episode
                pf = Path(args.patch_dir) / f"{idx}.diff" if args.patch_dir else None
                if pf is None or not pf.is_file() or pf.is_symlink() or not pf.read_text().strip():
                    rec = {"idx": idx, "instance_id": inst["instance_id"], "repo": inst["repo"], "kind": kind,
                           "image": ref, "terminal": "failure", "success": False, "flags": ["no_patch_submitted"],
                           "diag": {"resolved": False}, "job": os.environ.get("SLURM_JOB_ID")}
                    with open(results, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"{idx} agent: no patch -> unresolved", flush=True)
                    continue
                patch = pf.read_text()
            else:
                patch = inst["patch"] if kind == "gold" else ""
            (rd / "workspace" / "patch.diff").write_text(patch)
            (rd / "workspace" / "entryscript.sh").write_text(pro.entryscript_v2(inst))
            test_sha = pro.write_v2_tests(inst, args.tasks, rd / "tests")
            ov = rd / "overlay.img"
            ov_s = make_overlay(ov, args.overlay_mb, args.apptainer)
            binds, xinfo = {}, {}
            if args.repo_bind:
                try:
                    xinfo = extract_repo(args.apptainer, sif_src, rd / "app")
                except Exception as e:  # noqa: BLE001 - never leave a copy behind
                    xinfo = {"extract_rc": -1, "extract_err": f"{type(e).__name__}: {e}"[:300]}
                    _rm_tree(rd / "app")
                (rd / "tmp").mkdir()
                binds = {"repo_bind": str(rd / "app"), "tmp_bind": str(rd / "tmp")}
                if args.home_bind:
                    try:
                        xinfo.update(extract_home(args.apptainer, sif_src, rd / "home"))
                    except Exception as e:  # noqa: BLE001
                        xinfo.update(home_extract_rc=-1, home_extract_err=f"{type(e).__name__}: {e}"[:300])
                    if xinfo.get("home_extract_rc") != 0:
                        xinfo["extract_rc"] = xinfo.get("extract_rc") or 1
                    binds["home_bind"] = str(rd / "home")
                print(f"[{time.strftime('%H:%M:%S')}] {idx} {kind} extract {xinfo}", flush=True)
            p = pro.plan(inst, image=ref, sif_dir=str(out / "sifs"), run_dir=str(rd), timeout_s=args.timeout,
                         verifier="v2", env=GRADE_ENV, **binds)
            link_sif(sif_src, p.sif)
            argv = list(args.step_prefix.split() if args.step_prefix else []) + [args.apptainer] + list(p.argv[1:])
            audit(argv, str(ov))
            (rd / "argv.json").write_text(json.dumps(argv))
            print(f"[{time.strftime('%H:%M:%S')}] {idx} {kind} start", flush=True)
            if args.repo_bind and xinfo.get("extract_rc") != 0:
                rc, to, wall = None, False, 0.0
                o = pro.outcome("infra_error", ("infra:extract_failed",), retry_allowed=1)
            else:
                rc, to, wall = run_argv(argv, args.timeout, rd / "container.log")
                o = pro.grade_v2(inst, str(rd), run=RunRecord(exit_code=rc, timed_out=to))
            hp = rd / "workspace" / "home.txt"
            home = hp.read_text()[:64].strip() if hp.is_file() and not hp.is_symlink() else None
            ra = rd / "workspace" / "root_access.txt"
            root_access = ra.read_text()[:16].strip() if ra.is_file() and not ra.is_symlink() else None
            test_rc = (rd / "workspace" / "test_sh.rc").read_text().strip()[:8] \
                if (rd / "workspace" / "test_sh.rc").is_file() and not (rd / "workspace" / "test_sh.rc").is_symlink() else None
            rec = {"idx": idx, "instance_id": inst["instance_id"], "repo": inst["repo"], "kind": kind, "image": ref,
                   "sif_sha256": sif_sha, "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                   "patch_bytes": len(patch.encode()), "tests_sha256": test_sha, "terminal": o.terminal,
                   "success": o.success, "flags": list(o.flags), "diag": o.diagnostics, "exit_code": rc, "timed_out": to,
                   "test_sh_rc": test_rc, "home_in_container": home, "root_access": root_access, "wall_s": round(wall, 2), "overlay_create_s": round(ov_s, 3),
                   "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "binds": binds,
                   "extract": xinfo}
            with open(results, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] {idx} {kind} -> {o.terminal} {list(o.flags)} {o.diagnostics} "
                  f"rc={rc} wall={wall:.1f}s", flush=True)
            if not args.keep_overlay:
                ov.unlink()
            if args.repo_bind:
                _rm_tree(rd / "app")
                _rm_tree(rd / "tmp")
                _rm_tree(rd / "home")
        if args.delete_sif_after:
            sif_src.unlink()
            print(f"{idx} SIF deleted after its runs", flush=True)
    rs = [json.loads(x) for x in results.read_text().splitlines()]
    summary = {k: {"resolved": sum(bool(r["success"]) for r in rs if r["kind"] == k),
                   "n": sum(r["kind"] == k for r in rs)} for k in kinds}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)


def cmd_latency(args):
    check_host()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for idx, inst, ref in load_instances(args):
        sif_src = Path(args.sif_src) / f"swepro-{idx}.sif"
        rd = out / idx
        for d in ("workspace", "tests", "logs"):
            (rd / d).mkdir(parents=True)
        ov = rd / "overlay.img"
        make_overlay(ov, args.overlay_mb, args.apptainer)
        modes = {
            "plain": dict(overlay=None, mounts=[]),
            "overlay": dict(overlay=str(ov), mounts=[]),
            "grade-argv": dict(overlay=str(ov), mounts=[(f"{rd}/workspace", "/workspace", "rw"),
                                                        (f"{rd}/tests", "/tests", "ro"),
                                                        (f"{rd}/logs", "/logs/verifier", "rw")]),
        }
        for mode, kw in modes.items():
            p = build_plan(benchmark=pro.BENCH, instance_id=inst["instance_id"], phase="grade", image=ref,
                           sif_dir=str(out / "sifs"), inner_argv=["/bin/true"], env=GRADE_ENV, **kw)
            link_sif(sif_src, p.sif)
            argv = [args.apptainer] + list(p.argv[1:])
            if mode == "plain":
                argv = [a for a in argv if a != "--writable-tmpfs"]   # read-only container, no overlay
            ts, rcs = [], []
            for _ in range(args.n + 1):
                rc, to, wall = run_argv(argv, 120, rd / f"{mode}.log")
                ts.append(wall)
                rcs.append(rc)
            w = ts[1:]
            row = {"idx": idx, "instance_id": inst["instance_id"], "mode": mode, "n": len(w), "first_s": round(ts[0], 3),
                   "mean_s": round(sum(w) / len(w), 3), "min_s": round(min(w), 3), "max_s": round(max(w), 3),
                   "median_s": round(sorted(w)[len(w) // 2], 3), "all_rc_zero": all(r == 0 for r in rcs)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        ov.unlink()
    (out / "latency.json").write_text(json.dumps(rows, indent=1))


def cap_runner(argv, timeout_s, max_output_bytes):
    """Compute-node runner for ApptainerExecutor: own process group, kill on timeout, output capped."""
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout_s)
        to = False
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        to = True
    dec = lambda b: b[:max_output_bytes].decode("utf-8", "replace")  # noqa: E731
    return p.returncode, dec(out), dec(err), to


def cmd_episode(args):
    """ONE scripted, non-model agent episode (gold patch through tool calls), then grade the extracted patch."""
    check_host()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    [(idx, inst, ref)] = [x for x in load_instances(args) if x[0] == args.idx]
    sif_src = Path(args.sif_src) / f"swepro-{idx}.sif"
    ad = out / "agent"
    ad.mkdir()
    abinds, axinfo = {}, {}
    if args.repo_bind:
        axinfo = extract_repo(args.apptainer, sif_src, ad / "app")
        if axinfo.get("extract_rc") != 0:
            raise SystemExit(f"extraction failed: {axinfo}")
        (ad / "tmp").mkdir()
        abinds = {"repo_bind": str(ad / "app"), "tmp_bind": str(ad / "tmp")}
    ex = ag.ApptainerExecutor(inst, image=ref, sif_dir=str(out / "sifs"), run_dir=str(ad), runner=cap_runner,
                              cmd_timeout_s=120, **abinds)
    link_sif(sif_src, pro.plan(inst, image=ref, sif_dir=str(out / "sifs"), run_dir=str(ad), phase="agent").sif)
    ov_argv = ex.overlay_create_argv(args.overlay_mb)
    t = time.time()
    r = subprocess.run(ov_argv, capture_output=True, text=True, timeout=300)
    ov_s = time.time() - t
    rec = {"idx": idx, "instance_id": inst["instance_id"], "image": ref, "overlay_argv": ov_argv, "binds": abinds,
           "agent_extract": axinfo,
           "overlay_rc": r.returncode, "overlay_create_s": round(ov_s, 3), "overlay_stderr": r.stderr[-400:],
           "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID")}
    print(json.dumps(rec), flush=True)
    if r.returncode != 0:
        (out / "episode.json").write_text(json.dumps(rec, indent=1))
        raise SystemExit("overlay creation failed")
    probes = ("pwd && git status --short | head -20 && git log --oneline -1",
              "ls | head -50",
              "mkdir verlx_x && cd verlx_x && echo MKDIR_CD_OK $(pwd) && cd .. && rmdir verlx_x",
              "python3 -c \"import os; print('ACCESS', {p: (os.access(p, os.R_OK), os.access(p, os.W_OK), "
              "os.access(p, os.X_OK)) for p in ('/app', '/tmp', '/root')})\"")
    replies = ag.scripted_patch_replies(inst["patch"], probe_cmds=probes)
    it = iter(replies)
    traj = ag.Trajectory(str(out / "trajectory.jsonl"))
    observed = []

    def execute(cmd):
        r_ = ex.execute(cmd)
        observed.append({"cmd": cmd[:160], "rc": r_[0], "stdout_tail": r_[1][-400:], "stderr_tail": r_[2][-300:],
                         "timed_out": r_[3]})
        return r_
    res = ag.run_agent(inst, lambda prompt: next(it), execute, trajectory=traj)
    rec["observations"] = [o_ for o_ in observed if not o_["cmd"].startswith("printf '%s'")]
    steps = [json.loads(x) for x in (out / "trajectory.jsonl").read_text().splitlines() if '"type": "step"' in x]
    rec.update(status=res.status, terminal=res.terminal, flags=list(res.flags), n_steps=res.n_steps,
               exec_wall_s=[s_["exec_wall_s"] for s_ in steps], exit_codes=[s_["exit_code"] for s_ in steps],
               patch_bytes=len(res.patch.encode()) if res.patch else 0,
               patch_sha256=hashlib.sha256(res.patch.encode()).hexdigest() if res.patch else None,
               gold_sha256=hashlib.sha256(inst["patch"].encode()).hexdigest(),
               patch_equals_gold=(res.patch == inst["patch"]) if res.patch else False)
    print(json.dumps({k: rec[k] for k in ("status", "n_steps", "exec_wall_s", "exit_codes", "patch_bytes",
                                         "patch_equals_gold")}), flush=True)
    if res.patch:
        (out / "agent_patch.diff").write_text(res.patch)
        rd = out / "grade"
        (rd / "workspace").mkdir(parents=True)
        (rd / "logs").mkdir()
        (rd / "workspace" / "patch.diff").write_text(res.patch)
        (rd / "workspace" / "entryscript.sh").write_text(pro.entryscript_v2(inst))
        pro.write_v2_tests(inst, args.tasks, rd / "tests")
        ov = rd / "overlay.img"
        g_ov_s = make_overlay(ov, args.overlay_mb, args.apptainer)
        gbinds = {}
        if args.repo_bind:
            _rm_tree(ad / "app")
            _rm_tree(ad / "tmp")
            rec["grade_extract"] = extract_repo(args.apptainer, sif_src, rd / "app")
            (rd / "tmp").mkdir()
            gbinds = {"repo_bind": str(rd / "app"), "tmp_bind": str(rd / "tmp")}
        p = pro.plan(inst, image=ref, sif_dir=str(out / "sifs"), run_dir=str(rd), timeout_s=args.timeout,
                     verifier="v2", env=GRADE_ENV, **gbinds)
        link_sif(sif_src, p.sif)
        argv = [args.apptainer] + list(p.argv[1:])
        audit(argv, str(ov))
        rc, to, wall = run_argv(argv, args.timeout, rd / "container.log")
        o = pro.grade_v2(inst, str(rd), run=RunRecord(exit_code=rc, timed_out=to))
        rec.update(grade_terminal=o.terminal, grade_flags=list(o.flags), grade_diag=o.diagnostics,
                   grade_wall_s=round(wall, 2), grade_overlay_create_s=round(g_ov_s, 3))
        ov.unlink()
        _rm_tree(rd / "app")
        _rm_tree(rd / "tmp")
    _rm_tree(ad / "app")
    _rm_tree(ad / "tmp")
    (ad / "agent-overlay.img").unlink(missing_ok=True)
    (out / "episode.json").write_text(json.dumps(rec, indent=1))
    print("EPISODE", json.dumps({k: rec.get(k) for k in ("status", "grade_terminal", "grade_diag")}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("grade", "latency", "episode"):
        s = sub.add_parser(name)
        s.add_argument("--inputs", required=True, help="dir with rows.jsonl and instances.tsv")
        s.add_argument("--sif-src", required=True, help="dir with swepro-<idx>.sif (converted by job 1)")
        s.add_argument("--out", required=True)
        s.add_argument("--apptainer", default="apptainer")
        s.add_argument("--overlay-mb", type=int, default=6144)
        if name in ("grade", "episode"):
            s.add_argument("--tasks", required=True, help="dir with v2 task dirs <instance_id>/tests/*")
            s.add_argument("--kinds", default="gold,empty")
            s.add_argument("--timeout", type=float, default=2000.0)
            s.add_argument("--step-prefix", default="")
            s.add_argument("--keep-overlay", action="store_true")
            s.add_argument("--only", default="", help="comma-separated idx subset of instances.tsv")
            s.add_argument("--idx", default="", help="episode: the instance idx")
            s.add_argument("--repo-bind", action="store_true", help="phase 4: /app from a fresh host copy, /tmp bound")
            s.add_argument("--delete-sif-after", action="store_true")
            s.add_argument("--home-bind", action="store_true", help="phase 5: /root from a fresh copy of the image's /root")
            s.add_argument("--patch-dir", default="", help="kind agent: dir with <idx>.diff from the pilot episodes")
        else:
            s.add_argument("--n", type=int, default=10)
    a = ap.parse_args(argv)
    {"grade": cmd_grade, "latency": cmd_latency, "episode": cmd_episode}[a.cmd](a)


if __name__ == "__main__":
    main()
