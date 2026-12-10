"""Code fingerprints and execution-environment capture for run provenance (stdlib only)."""
import datetime
import os
import platform
import subprocess
import sys

from .common import sha256_hex

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(PKG_DIR)

# Code whose change could change what a model is asked or how its output is recorded.
GENERATION_CODE = ("common.py", "suite.py", "store.py", "runner.py", "backends")
# Code whose change could change a score. tasks.py binds tasks to scorers.
EVALUATOR_CODE = ("tasks.py", "scorers", "evaluate.py", "stats.py",
                  "tasks_b5c.py", "sandbox.py")      # B5C: task-scorer bindings, code execution


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def code_sha256(parts):
    """SHA-256 over (relative path, file hash) of the given package files/directories."""
    entries = []
    for part in parts:
        p = os.path.join(PKG_DIR, part)
        paths = [p] if os.path.isfile(p) else [
            os.path.join(r, f) for r, ds, fs in os.walk(p) for f in fs if f.endswith(".py")]
        for path in paths:
            if "__pycache__" in path:
                continue
            with open(path, "rb") as f:
                entries.append(os.path.relpath(path, PKG_DIR) + "\0" + sha256_hex(f.read()))
    return sha256_hex("\n".join(sorted(entries)))


def git_state():
    """Deployed commit (Turing git-archive deploys write DEPLOYED_COMMIT) or the local checkout."""
    deployed = os.path.join(REPO_DIR, "DEPLOYED_COMMIT")
    if os.path.exists(deployed):
        with open(deployed) as f:
            return {"commit": f.read().strip(), "dirty": None, "source": "DEPLOYED_COMMIT"}
    try:
        def git(*args):
            return subprocess.run(["git", "-C", REPO_DIR, *args], capture_output=True,
                                  text=True, timeout=10, check=True).stdout
        return {"commit": git("rev-parse", "HEAD").strip(),
                "dirty": bool(git("status", "--porcelain", "--", "ultron_eval", "configs").strip()),
                "source": "git"}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None, "source": "unavailable"}


def host_info():
    mem = None
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    slurm = {k: v for k, v in sorted(os.environ.items())
             if k in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
                      "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                      "CUDA_VISIBLE_DEVICES")}
    return {"hostname": platform.node(), "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(), "memory_bytes": mem,
            "python": platform.python_version(), "python_executable": sys.executable,
            "slurm": slurm,
            # runtime switches that change memory behaviour or offline/caching, never silently
            "env": {k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "HF_HUB_OFFLINE",
                                                   "OMP_NUM_THREADS", "ULTRON_MODEL_ROOT")}}
