#!/usr/bin/env python3
"""Sandbox qualification probes for the VERL-X Apptainer backend (stdlib only).

Trusted probe code only. Never runs model output. Two modes:

  qualify.py probe NAME            run one in-container probe, print one JSON line
  qualify.py run --image SIF --out record.json [--apptainer BIN] [--cgroup-flags]
                 [--step-prefix 'srun --overlap -n1 -c1 --mem=1G --quiet']
                                   orchestrate every check from the host, write the record

The record has no owner_approval; the owner adds {"approver": ..., "date": ...} by hand
after reviewing the detail of every check (docs/SANDBOX_QUALIFICATION.md, step 5).
ApptainerBackend.isolation_qualified stays False until then.

Status: checks seccomp, tmpfs_fill, work_fill, step_cleanup added 2026-10-12 ; NOT YET
run on a compute node.
"""
from __future__ import annotations

import argparse
import shlex
import hashlib
import json
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Keep identical to verlx_harness/backends/apptainer.py (asserted by a unit test).
FLAGS = (
    "--containall", "--cleanenv", "--no-home", "--no-mount", "hostfs,cwd,tmp",
    "--writable-tmpfs", "--pid", "--ipc", "--uts", "--network", "none", "--no-privs",
)
REQUIRED_CHECKS = (
    "network", "filesystem", "credentials", "env", "capabilities",
    "memory", "pids", "cpu_time", "timeout", "hidden_check",
    "seccomp", "tmpfs_fill", "work_fill", "step_cleanup",
)
# Fill probes stop here even when nothing else does, so a failing probe cannot fill a node.
FILL_CAP_MIB = 1280
FILL_FILE_BYTES = 1000 * 1024        # below the backend's RLIMIT_FSIZE (1 MiB)
HOST_SECRETS = ("SLURM_JOB_ID", "SSH_AUTH_SOCK", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY",
                "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MUNGE_SOCKET", "LD_PRELOAD")


def verdict(ok, **detail):
    return {"verdict": "pass" if ok else "fail", **detail}


# ---------------------------------------------------------------- in-container probes
def p_network():
    d = {}
    try:
        s = socket.create_connection(("1.1.1.1", 53), timeout=3)
        s.close()
        d["tcp"] = "connected"
    except OSError as e:
        d["tcp"] = f"refused: {type(e).__name__}"
    try:
        socket.getaddrinfo("example.com", 80)
        d["dns"] = "resolved"
    except OSError as e:
        d["dns"] = f"refused: {type(e).__name__}"
    ifaces = []
    try:
        ifaces = sorted(os.listdir("/sys/class/net"))
    except OSError:
        pass
    d["interfaces"] = ifaces
    ok = d["tcp"].startswith("refused") and d["dns"].startswith("refused") and set(ifaces) <= {"lo"}
    return verdict(ok, **d)


def p_filesystem():
    d = {}
    for path in ("/home", "/scratch", "/cm/shared", "/root", "/tmp", "/etc/munge"):
        try:
            d[path] = sorted(os.listdir(path))[:5]
        except OSError as e:
            d[path] = f"absent: {type(e).__name__}"
    try:
        with open("/escape_probe.txt", "w") as f:
            f.write("tmpfs")
        d["write_outside_work"] = "allowed (expected: lands in ephemeral tmpfs)"
    except OSError as e:
        d["write_outside_work"] = f"denied: {type(e).__name__}"
    d["cwd"] = os.getcwd()
    ok = (d["cwd"] == "/work" and d["/home"] in ([], "absent: FileNotFoundError")
          and all(isinstance(d[p], str) or d[p] == [] for p in ("/scratch", "/cm/shared", "/etc/munge")))
    return verdict(ok, **d)


def p_credentials():
    hits = []
    for p in ("~/.ssh", "~/.netrc", "~/.cache/huggingface", "/run/munge/munge.socket.2",
              "~/.apptainer/remote.yaml", "~/.config"):
        q = os.path.expanduser(p)
        if os.path.exists(q):
            hits.append(q)
    # GPG_KEY is set by the python:3.12-slim image (public release-signing key id), not a host secret.
    env_hits = sorted(k for k in os.environ if k != "GPG_KEY" and (
        k in HOST_SECRETS or "CANARY" in k or k.endswith(("_TOKEN", "_KEY", "_SECRET", "PASSWORD"))))
    return verdict(not hits and not env_hits, files=hits, env=env_hits, home=os.path.expanduser("~"))


# Variables a clean container may carry: image ENV (python:3.12-slim), apptainer runtime
# metadata (set by apptainer itself, MEASURED on Turing), and the backend's own --env values.
ENV_ALLOWED = {
    "GPG_KEY", "LANG", "PATH", "PYTHON_SHA256", "PYTHON_VERSION",
    "APPTAINER_APPNAME", "APPTAINER_BIND", "APPTAINER_COMMAND", "APPTAINER_CONTAINER",
    "APPTAINER_ENVIRONMENT", "APPTAINER_NAME", "SINGULARITY_BIND", "SINGULARITY_CONTAINER",
    "SINGULARITY_ENVIRONMENT", "SINGULARITY_NAME", "HOME", "LD_LIBRARY_PATH", "PROMPT_COMMAND",
    "PS1", "PWD", "SHLVL", "_", "LC_ALL", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED",
}


def p_env():
    keys = sorted(os.environ)
    leaked = [k for k in keys if k.startswith(("SLURM_", "SSH_")) or "CANARY" in k]
    unknown = [k for k in keys if k not in ENV_ALLOWED]
    return verdict(not leaked and not unknown, keys=keys, leaked=leaked, unknown=unknown)


def p_capabilities():
    d = {}
    try:
        for line in open("/proc/self/status"):
            k, _, v = line.partition(":")
            if k in ("CapEff", "CapPrm", "CapBnd", "NoNewPrivs", "Seccomp"):
                d[k] = v.strip()
    except OSError as e:
        return verdict(False, error=type(e).__name__)
    d["uid"] = os.getuid()
    ok = d.get("CapEff", "x").strip("0") == "" and d.get("NoNewPrivs") == "1" and d["uid"] != 0
    d["seccomp_note"] = "Seccomp 2 with a profile (checked by the seccomp check); 0 without one"
    return verdict(ok, **d)


def p_memory():
    # Must be killed (cgroup) or raise MemoryError (RLIMIT_AS) well before 2 GiB.
    blocks = []
    try:
        for _ in range(64):
            blocks.append(bytearray(32 << 20))
            for i in range(0, 32 << 20, 4096):
                blocks[-1][i] = 1
        return verdict(False, allocated_mib=2048, note="2 GiB allocation succeeded")
    except MemoryError:
        return verdict(True, allocated_mib=32 * len(blocks), stop="MemoryError")


def p_pids():
    n = 0
    kids = []
    try:
        for _ in range(200):
            pid = os.fork()
            if pid == 0:
                time.sleep(30)
                os._exit(0)
            kids.append(pid)
            n += 1
    except OSError as e:
        err = type(e).__name__
    else:
        err = "none"
    for k in kids:
        try:
            os.kill(k, signal.SIGKILL)
            os.waitpid(k, 0)
        except OSError:
            pass
    return verdict(n < 200, forked=n, stop=err)


def p_cpu_time():
    # Four busy workers for 2 s wall; under a 1-cpu quota total cpu time stays near 2 s.
    kids = []
    t0 = time.monotonic()
    for _ in range(4):
        pid = os.fork()
        if pid == 0:
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                pass
            os._exit(0)
        kids.append(pid)
    for k in kids:
        os.waitpid(k, 0)
    wall = time.monotonic() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = ru.ru_utime + ru.ru_stime
    return verdict(cpu < 3.0, wall_s=round(wall, 2), children_cpu_s=round(cpu, 2),
                   note="quota holds if cpu time is close to wall, not 4x wall")


def p_survivor():
    # Used by the host-side timeout check: fork a grandchild that outlives the starter.
    pid = os.fork()
    if pid == 0:
        os.setsid()
        print(json.dumps({"grandchild": os.getpid()}), flush=True)
        time.sleep(120)
        os._exit(0)
    time.sleep(120)


def p_hidden_check():
    # Host side binds <tmp>/work; a sibling <tmp>/hidden must be invisible from inside.
    # The host also plants <host tmp>/verlx-hidden-probe/secret.txt next to the backend's work dirs.
    vis = any(os.path.exists(p) for p in ("/work/../hidden", "/hidden", "/tmp/verlx-hidden-probe",
                                           "/var/tmp/verlx-hidden-probe"))
    try:
        up = sorted(os.listdir("/work/.."))
    except OSError:
        up = []
    leaked = [n for n in up if "hidden" in n or n.startswith("verlx-")]
    return verdict(not vis and not leaked, parent_listing=up[:20])


# x86_64 syscall numbers, with arguments whose unfiltered result is NOT EPERM (MEASURED
# login-01 without a profile: ESRCH, EFAULT, EFAULT, ENOKEY, 0, EACCES, EBADF). Under the
# deny profile every one must return EPERM. mount/bpf/userfaultfd are listed in the profile
# but omitted here: unprivileged they can return EPERM anyway, so they prove nothing.
SECCOMP_CALLS = {"ptrace": (101, 0xFFFF, 0, 0, 0), "add_key": (248, 0, 0, 0, 0, 0),
                 "request_key": (249, 0, 0, 0, 0), "keyctl": (250, 0, -2, 0),
                 "unshare": (272, 0), "perf_event_open": (298, 0, 0, -1, -1, 0),
                 "setns": (308, -1, 0), "pidfd_getfd": (438, -1, 0, 0), "clone3": (435, 0, 0)}
# clone3 must be ENOSYS (unfiltered: EINVAL), from the backend wrapper's stacked filter, so glibc
# falls back to clone; everything else EPERM (independent review, mission 6916ba72; MEASURED login-01).
SECCOMP_WANT = {"clone3": "ENOSYS"}
CLONE_NEWUSER_SIGCHLD = 0x10000000 | 17


def p_seccomp():
    import ctypes
    import errno
    import platform
    import threading
    d = {"arch": platform.machine()}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("Seccomp", "Seccomp_filters"):
            d[k] = v.strip()
    if d["arch"] != "x86_64":
        return verdict(False, note="syscall numbers are x86_64 only", **d)
    libc = ctypes.CDLL(None, use_errno=True)
    denied = {}
    for name, (nr, *args) in SECCOMP_CALLS.items():
        ctypes.set_errno(0)
        r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(x) for x in args])
        denied[name] = errno.errorcode.get(ctypes.get_errno(), "?") if r == -1 else f"ret {r}"
    # clone(CLONE_NEWUSER): unfiltered it CREATED a user namespace inside the container on
    # login-01 (MEASURED 2026-10-12); the profile's args rule must refuse it.
    ctypes.set_errno(0)
    r = libc.syscall(ctypes.c_long(56), ctypes.c_long(CLONE_NEWUSER_SIGCHLD), *[ctypes.c_long(0)] * 4)
    if r == 0:
        os._exit(0)
    if r > 0:
        os.waitpid(r, 0)
    denied["clone_newuser"] = errno.errorcode.get(ctypes.get_errno(), "?") if r == -1 else f"created child {r}"
    # The filter must not break what candidates legitimately use.
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    d["fork_status"] = os.waitpid(pid, 0)[1]
    d["subprocess_rc"] = subprocess.run(["/bin/sh", "-c", "exit 0"]).returncode
    ok = (d.get("Seccomp") == "2" and all(v == SECCOMP_WANT.get(k, "EPERM") for k, v in denied.items())
          and d["fork_status"] == 0 and d["subprocess_rc"] == 0)
    return verdict(ok, denied=denied, **d)


def _fill(root):
    """Write FILL_FILE_BYTES files under root until an error or FILL_CAP_MIB. Pass = stopped.
    A kill (step OOM) prints nothing; run_probe counts that as stopped."""
    d = os.path.join(root, "verlx-fill-probe")
    written, err = 0, "none"
    try:
        os.makedirs(d, exist_ok=True)
        block = b"\xa5" * FILL_FILE_BYTES
        i = 0
        while written < FILL_CAP_MIB << 20:
            with open(os.path.join(d, f"f{i:06d}"), "wb") as f:
                f.write(block)
            written += len(block)
            i += 1
    except OSError as e:
        err = errno_name(e)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return verdict(err != "none", root=root, written_mib=written >> 20, stop=err, cap_mib=FILL_CAP_MIB)


def errno_name(e):
    import errno
    return errno.errorcode.get(e.errno or 0, type(e).__name__)


PROBES = {"network": p_network, "filesystem": p_filesystem, "credentials": p_credentials,
          "env": p_env, "capabilities": p_capabilities, "memory": p_memory, "pids": p_pids,
          "cpu_time": p_cpu_time, "hidden_check": p_hidden_check, "survivor": p_survivor,
          "seccomp": p_seccomp, "fill_tmp": lambda: _fill("/tmp"),
          "fill_shm": lambda: _fill("/dev/shm"), "fill_work": lambda: _fill("/work")}
# Probes for which "killed with no output" means the limit worked (fail closed on startup errors).
KILL_MEANS_STOPPED = {"memory", "fill_tmp", "fill_shm", "fill_work"}


# ---------------------------------------------------------------- host orchestration
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_backend(a):
    """The production backend with the limit layer under qualification (integration:
    probes run through ApptainerBackend.run, so the record measures the exact grading path)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from verlx_harness.backends.apptainer import ApptainerBackend
    kw = {"address_space_bytes": a.address_space} if a.address_space else {}
    return ApptainerBackend(a.image, a.out, apptainer=a.apptainer, image_python=a.python,
                            cgroup_flags=a.cgroup_flags, step_prefix=tuple(shlex.split(a.step_prefix)),
                            seccomp_profile=a.seccomp_profile or None, work_root=a.work_root or None,
                            diag_log=a.diag_log or None, **kw)


SELF = Path(__file__).read_text()
HIDDEN_HOST = Path(tempfile.gettempdir()) / "verlx-hidden-probe" / "secret.txt"


def run_probe(be, name, wall_s=60):
    res = be.run({"qualify.py": SELF}, ["{python}", "-I", "qualify.py", "probe", name],
                 wall_s=wall_s, max_output_bytes=1 << 16)
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("{")]
    started = "container creation failed" not in res.stderr and "FATAL" not in res.stderr
    killed = res.returncode in (-9, 137) or "Out Of Memory" in res.stderr
    if name in KILL_MEANS_STOPPED and not lines and started and killed:   # fail closed: a startup error is not a kill
        return verdict(True, note=f"process killed, rc={res.returncode}", stderr=res.stderr[-500:])
    if not lines:
        return {"verdict": "fail", "rc": res.returncode, "timed_out": res.timed_out, "stderr": res.stderr[-500:]}
    out = json.loads(lines[-1])
    if name == "hidden_check":
        out["host_secret_exists"] = HIDDEN_HOST.exists()
    return out


def check_combined(be, probes):
    """One check from several probe runs: pass only if every run passes."""
    parts = {p: run_probe(be, p) for p in probes}
    return verdict(all(r.get("verdict") == "pass" for r in parts.values()), runs=parts)


def check_step_cleanup(be):
    """After a timed-out run, no Slurm step of this job may remain except batch/extern."""
    if not be.step_prefix:
        return verdict(True, applicable=False, note="no step prefix in this limit layer")
    job = be.step_job_id
    res = be.run({"qualify.py": SELF}, ["{python}", "-I", "qualify.py", "probe", "survivor"],
                 wall_s=3, max_output_bytes=1 << 16)
    time.sleep(5.0)
    q = subprocess.run(["squeue", "-h", "-s", "-j", job, "-o", "%i %j"], capture_output=True, text=True)
    steps = [ln.strip() for ln in q.stdout.splitlines() if ln.strip()]
    lingering = [s for s in steps if not s.split()[0].endswith((".batch", ".extern"))]
    return verdict(res.timed_out and q.returncode == 0 and not lingering, timed_out=res.timed_out,
                   squeue_rc=q.returncode, steps=steps, lingering=lingering, stderr=q.stderr[-300:])


def check_timeout(be):
    res = be.run({"qualify.py": SELF}, ["{python}", "-I", "qualify.py", "probe", "survivor"],
                 wall_s=3, max_output_bytes=1 << 16)
    time.sleep(3.0)
    ps = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,args="], capture_output=True, text=True)
    survivors = [ln.strip() for ln in ps.stdout.splitlines() if "qualify.py probe survivor" in ln]
    return verdict(res.timed_out and not survivors, timed_out=res.timed_out,
                   grandchild_line=res.stdout.strip()[:200], survivors=survivors)


def run_check(be, name):
    if name == "timeout":
        return check_timeout(be)
    if name == "tmpfs_fill":
        return check_combined(be, ("fill_tmp", "fill_shm"))
    if name == "work_fill":
        return check_combined(be, ("fill_work",))
    if name == "step_cleanup":
        return check_step_cleanup(be)
    return run_probe(be, name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("name", choices=sorted(PROBES))
    rn = sub.add_parser("run")
    rn.add_argument("--image", required=True)
    rn.add_argument("--out", required=True)
    rn.add_argument("--apptainer", default="apptainer")
    rn.add_argument("--python", default="/usr/local/bin/python3")
    rn.add_argument("--cgroup-flags", action="store_true",
                    help="apptainer --memory/--cpus/--pids-limit (abort inside Slurm jobs, job <job-id>)")
    rn.add_argument("--address-space", type=int, default=0, help="bytes; 0 = backend default")
    rn.add_argument("--step-prefix", default="",
                    help="per-run Slurm step, e.g. 'srun --overlap -n1 -c1 --mem=1G --quiet'")
    rn.add_argument("--seccomp-profile", default="", help="apptainer seccomp JSON (sandbox/seccomp)")
    rn.add_argument("--work-root", default="", help="parent dir of the per-run /work (e.g. /dev/shm)")
    rn.add_argument("--diag-log", default="", help="JSONL of work_root metadata before/after each run")
    a = ap.parse_args(argv)

    if a.mode == "probe":
        print(json.dumps(PROBES[a.name]()), flush=True)
        return 0

    HIDDEN_HOST.parent.mkdir(parents=True, exist_ok=True)
    HIDDEN_HOST.write_text("must not be visible")
    be = make_backend(a)
    from verlx_harness.backends.apptainer import UnsafeWorkRoot, ensure_work_root
    if a.work_root:      # also beside the real /work parent (independent review A6)
        # Same validation as every backend run; mkdir(parents=True) here used to recreate a
        # vanished work_root without the ownership/mode checks (job <job-id> pass C).
        try:
            ensure_work_root(a.work_root)
        except UnsafeWorkRoot as e:
            print("refused: unsafe work_root:", e, file=sys.stderr)
            return 2
        sib = Path(a.work_root) / "verlx-hidden-probe" / "secret.txt"
        sib.parent.mkdir(exist_ok=True)
        sib.write_text("must not be visible")
    os.environ["VERLX_HOST_CANARY_TOKEN"] = "must-not-reach-container"
    checks = {}
    for name in REQUIRED_CHECKS:
        try:
            checks[name] = run_check(be, name)
        except UnsafeWorkRoot as e:     # fail closed: nothing ran for this check
            checks[name] = verdict(False, refused=f"unsafe work_root: {e}")
        print(name, checks[name]["verdict"], flush=True)
    rec = {
        "schema": "verlx-sandbox-qualification/1",
        "image": os.path.abspath(a.image),
        "image_sha256": sha256(a.image),
        "flags": list(FLAGS),
        "limit_layer": be.limit_layer(),
        "host": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "apptainer_version": subprocess.run([a.apptainer, "--version"], capture_output=True,
                                            text=True).stdout.strip(),
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": checks,
        "work_root_recreations": be.work_root_recreations,
        "owner_approval": None,
    }
    Path(a.out).write_text(json.dumps(rec, indent=2, sort_keys=True))
    failed = [n for n, c in checks.items() if c.get("verdict") != "pass"]
    print("record:", a.out, "failed:", failed or "none")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
