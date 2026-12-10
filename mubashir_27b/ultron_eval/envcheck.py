"""Environment-drift guard: compare the running Python environment with a recorded lock file.

The lock (configs/env.lock.json, written by tools/env_snapshot.py) records every installed
distribution and a "critical" subset whose versions change model numerics or loading behaviour
(torch, transformers, bitsandbytes, ...). Policy:
  - a critical package whose version differs, or a Python major.minor that differs -> refuse;
  - any other difference -> allowed, but recorded in the session provenance;
  - a critical package recorded as absent (null) must still be absent: e.g. installing
    flash-linear-attention silently switches Qwen3.5's linear-attention kernels.
Only distribution metadata is read (importlib.metadata); nothing is imported.
"""
import hashlib
import importlib.metadata as md
import json
import platform


def _norm(name):
    return name.lower().replace("_", "-")


def installed_packages():
    out = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name:
            out[_norm(name)] = dist.version
    return dict(sorted(out.items()))


def check(lock_path, installed=None, python_version=None):
    """Returns a report dict; ``report["ok"]`` is False when the environment must be refused."""
    with open(lock_path) as f:
        lock = json.load(f)
    installed = installed_packages() if installed is None else {_norm(k): v for k, v in installed.items()}
    python_version = python_version or platform.python_version()
    locked = {_norm(k): v for k, v in lock["packages"].items()}
    critical = {_norm(k): v for k, v in lock["critical"].items()}
    problems = []
    want_py = lock["python"].split()[0]
    if want_py.split(".")[:2] != python_version.split(".")[:2]:
        problems.append(f"python {python_version} != locked {want_py}")
    for name, want in sorted(critical.items()):
        have = installed.get(name)
        if have != want:
            problems.append(f"{name}: installed {have or 'absent'} != locked {want or 'absent'}")
    other = {n: [locked.get(n), installed.get(n)] for n in sorted(set(locked) | set(installed))
             if n not in critical and locked.get(n) != installed.get(n)}
    return {"ok": not problems, "problems": problems, "non_critical_diffs": other,
            "python": python_version, "lock_python": want_py,
            "lock_packages_sha256": lock.get("packages_sha256"),
            # same serialization as tools/env_snapshot.py, so equal hashes = identical package set
            "installed_packages_sha256": hashlib.sha256(
                json.dumps(installed, sort_keys=True).encode()).hexdigest(),
            "critical": {n: installed.get(n) for n in sorted(critical)}}
