#!/usr/bin/env python3
"""SWE-bench Pro 3-instance agent pilot (docs/SWEPRO_QUALIFICATION.md §14). GPU node, inside one Slurm job.

  smoke    container smoke check on THIS node with the pilot runtime (overlay via MKE2FS, /app copy, scratch /tmp,
           seeded /root, --network none): mkdir/cd, access() on /app /tmp /root, a TCP connect that must fail.
           Exit 5 on any failure (the sbatch then stops before the model is loaded).
  episode  ONE agent episode: frozen C4096 generator (gpu_wiring) + ApptainerExecutor on the bind runtime; writes
           trajectory.jsonl, episode.json and (if submitted) patch.diff + the gather_patches record. Never grades.

Model-generated commands run only inside the networkless container. DEVELOPMENT EVIDENCE ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import swepro_qual as q  # noqa: E402
from verlx_harness.bench import agent as ag  # noqa: E402
from verlx_harness.bench import gpu_wiring as gw  # noqa: E402

MANIFEST_SEED = 20261019
PILOT_CFG = ag.AgentConfig(max_wall_s=9000.0)          # §14: every other field is the AgentConfig default
CMD_TIMEOUT_S = 120.0
MAX_OUTPUT_BYTES = 2 << 20
OVERLAY_MB = 6144
LABEL = "ULTRON + VERL-X minimal agent (C4096 sampling, per-step T=2048 / A=768) - DEVELOPMENT EVIDENCE ONLY"

SMOKE_CMDS = (
    ("mkdir_cd", "mkdir verlx_smoke && cd verlx_smoke && echo MKDIR_CD_OK $(pwd) && cd .. && rmdir verlx_smoke",
     lambda rc, out: rc == 0 and "MKDIR_CD_OK /app/verlx_smoke" in out),
    ("access", "python3 -c \"import os,json; print('ACCESS', json.dumps({p: [os.access(p, m) for m in (os.R_OK, os.W_OK, "
               "os.X_OK)] for p in ('/app', '/tmp', '/root')}))\"",
     lambda rc, out: rc == 0 and "ACCESS" in out and all(all(v) for v in json.loads(out.split("ACCESS", 1)[1]).values())),
    ("network_off", "python3 -c \"import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
                    "    print('NET_OPEN')\nexcept OSError as e:\n    print('NET_BLOCKED', type(e).__name__)\"",
     lambda rc, out: rc == 0 and "NET_BLOCKED" in out and "NET_OPEN" not in out),
    ("whoami_home", "echo HOME=$HOME TMPDIR=$TMPDIR; id -u; ls -A /root | wc -l",
     lambda rc, out: rc == 0 and "HOME=/root TMPDIR=/tmp" in out),
)


def pick(args):
    [(idx, inst, ref)] = [x for x in q.load_instances(args) if x[0] == args.idx]
    return idx, inst, ref, Path(args.sif_src) / f"swepro-{idx}.sif"


def runtime(args, inst, ref, sif, rd: Path, runner):
    """Fresh bind runtime in rd: /app copy, /tmp scratch, seeded /root, overlay. Returns (executor, record)."""
    rd.mkdir(parents=True)
    rec = {"app": q.extract_repo(args.apptainer, sif, rd / "app")}
    if rec["app"].get("extract_rc") != 0:
        raise SystemExit(f"/app extraction failed: {rec['app']}")
    rec["home"] = q.extract_home(args.apptainer, sif, rd / "home")
    if rec["home"].get("home_extract_rc") != 0:
        raise SystemExit(f"/root extraction failed: {rec['home']}")
    (rd / "tmp").mkdir()
    ex = ag.ApptainerExecutor(inst, image=ref, sif_dir=str(rd / "sifs"), run_dir=str(rd), runner=runner,
                              cmd_timeout_s=CMD_TIMEOUT_S, max_output_bytes=MAX_OUTPUT_BYTES,
                              repo_bind=str(rd / "app"), tmp_bind=str(rd / "tmp"), home_bind=str(rd / "home"))
    from verlx_harness.bench import swebench_pro as pro
    q.link_sif(sif, pro.plan(inst, image=ref, sif_dir=str(rd / "sifs"), run_dir=str(rd), phase="agent").sif)
    import subprocess
    argv = ex.overlay_create_argv(OVERLAY_MB)
    argv = [args.apptainer if a == "apptainer" else a for a in argv]
    t = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    rec["overlay"] = {"argv": argv, "rc": r.returncode, "s": round(time.time() - t, 3), "err": r.stderr[-300:]}
    if r.returncode != 0:
        raise SystemExit(f"overlay creation failed: {rec['overlay']}")
    return ex, rec


def cleanup(rd: Path):
    for d in ("app", "tmp", "home"):
        q._rm_tree(rd / d)
    (rd / "agent-overlay.img").unlink(missing_ok=True)


def cmd_smoke(args):
    q.check_host()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    idx, inst, ref, sif = pick(args)
    rd = out / "rt"
    res = {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "instance_id": inst["instance_id"],
           "checks": [], "ok": False}
    try:
        ex, rec = runtime(args, inst, ref, sif, rd, q.cap_runner)
        res["runtime"] = rec
        for name, cmd, ok in SMOKE_CMDS:
            t = time.time()
            rc, so, se, to = ex.execute(cmd)
            good = bool(not to and ok(rc, so))
            res["checks"].append({"name": name, "rc": rc, "timed_out": to, "ok": good, "s": round(time.time() - t, 3),
                                  "stdout": so[-400:], "stderr": se[-300:]})
        res["ok"] = all(c["ok"] for c in res["checks"]) and len(res["checks"]) == len(SMOKE_CMDS)
    except SystemExit as e:
        res["error"] = str(e)[:600]
    finally:
        cleanup(rd)
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    print("SMOKE", json.dumps({"ok": res["ok"], "checks": [(c["name"], c["ok"]) for c in res["checks"]],
                               "error": res.get("error")}), flush=True)
    return 0 if res["ok"] else 5


def cmd_episode(args):
    q.check_host()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    idx, inst, ref, sif = pick(args)
    fz, mc = gw.frozen_config(REPO)
    sys.path.insert(0, str(Path(args.ultron_core).resolve()))
    from ultron_eval.backends.hf import HFBackend
    from ultron_eval.common import derive_seed
    from verlx_harness.backends.hf_continue import CLOSE_ID, Continuer

    t_load = time.time()
    gen_cfg = gw.gen_cfg(fz, seed=MANIFEST_SEED, max_new_tokens=PILOT_CFG.answer_budget, name="verlx-swepro-pilot")
    backend = HFBackend(mc, gen_cfg, {"items": [], "batch_size": 1})
    cont = Continuer(backend, mc["max_context_tokens"], 1800, gw.inference_block(fz))
    if cont.close_id != CLOSE_ID:
        raise SystemExit("tokenizer </think> id differs from the planning id")
    gen, enc = gw.build_generator(backend, cont, fz, mc, derive_seed=derive_seed, manifest_seed=MANIFEST_SEED,
                                  instance_id=inst["instance_id"], cfg=PILOT_CFG)
    load_s = time.time() - t_load
    rd = out / "rt"
    ex, rt_rec = runtime(args, inst, ref, sif, rd, q.cap_runner)
    traj_path = out / "trajectory.jsonl"
    t0 = time.time()
    try:
        res = ag.run_agent(inst, gen, ex.execute, cfg=PILOT_CFG, trajectory=ag.Trajectory(str(traj_path)),
                           count_tokens=enc.count_tokens)
    finally:
        cleanup(rd)
    wall = time.time() - t0
    recs = [json.loads(x) for x in traj_path.read_text().splitlines()]
    ag.check_trajectory(recs)
    steps = [r for r in recs if r["type"] == "step"]
    patch = res.patch
    if patch:
        (out / "patch.diff").write_text(patch)
        (out / "patch_record.json").write_text(json.dumps(res.patch_record("ultron-verlx-minimal-agent-dev")))
    ep = {"label": LABEL, "instance_id": inst["instance_id"], "image": ref, "job": os.environ.get("SLURM_JOB_ID"),
          "host": socket.gethostname(), "status": res.status, "terminal": res.terminal, "infra": res.infra,
          "flags": list(res.flags), "n_steps": res.n_steps, "totals": res.totals,
          "prompt_tokens": sum((s["prompt_tokens"] or 0) for s in steps),
          "output_tokens": sum((s["output_tokens"] or 0) for s in steps),
          "think_tokens": sum((s["think_tokens"] or 0) for s in steps),
          "forced_steps": sum(bool(s["forced"]) for s in steps),
          "format_errors": sum(s["action"] == "malformed" for s in steps),
          "commands": sum(s["action"] == "command" for s in steps),
          "gen_wall_s": round(sum((s["gen_wall_s"] or 0) for s in steps), 1),
          "exec_wall_s": round(sum((s["exec_wall_s"] or 0) for s in steps), 1),
          "episode_wall_s": round(wall, 1), "model_load_s": round(load_s, 1),
          "patch_bytes": len(patch.encode()) if patch else 0,
          "patch_sha256": hashlib.sha256(patch.encode()).hexdigest() if patch else None,
          "runtime": rt_rec, "agent_config": asdict(PILOT_CFG), "manifest_seed": MANIFEST_SEED,
          "frozen_config_sha256": gw.FROZEN_SHA, "cmd_timeout_s": CMD_TIMEOUT_S, "max_output_bytes": MAX_OUTPUT_BYTES,
          "row_stats_last": gen.row_stats[-1] if gen.row_stats else None}
    (out / "episode.json").write_text(json.dumps(ep, indent=1))
    print("EPISODE", json.dumps({k: ep[k] for k in ("status", "n_steps", "prompt_tokens", "output_tokens", "think_tokens",
                                                   "forced_steps", "format_errors", "episode_wall_s", "patch_bytes")}),
          flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "episode"):
        s = sub.add_parser(name)
        s.add_argument("--idx", required=True)
        s.add_argument("--inputs", required=True)
        s.add_argument("--sif-src", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--apptainer", default="apptainer")
        if name == "episode":
            s.add_argument("--ultron-core", required=True)
    a = ap.parse_args(argv)
    return {"smoke": cmd_smoke, "episode": cmd_episode}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
