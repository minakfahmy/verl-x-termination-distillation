"""Record installed package versions of the running interpreter without importing them.

Reads dist-info metadata only (importlib.metadata); nothing is imported, built or written
inside the environment. Run with ``python -I -B`` so no bytecode is written.

    <venv>/bin/python -I -B env_snapshot.py OUT_JSON
"""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import sys
import time

# Packages the Phase D backend will depend on; each is compared field-by-field before a run.
CRITICAL = ["torch", "transformers", "bitsandbytes", "accelerate", "safetensors",
            "tokenizers", "huggingface-hub", "numpy", "jinja2", "flash-linear-attention",
            "causal-conv1d", "vllm", "lm-eval", "pytest", "jsonschema"]


def main(out):
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite existing {out}")
    dists = {}
    for d in md.distributions():
        name = (d.metadata["Name"] or "").lower().replace("_", "-")
        if name:
            dists[name] = d.version
    packages = dict(sorted(dists.items()))
    snap = {
        "captured_unix": int(time.time()),
        "host": platform.node(),
        "sys_executable": sys.executable,
        "sys_prefix": sys.prefix,
        "python": sys.version,
        "platform": platform.platform(),
        "critical": {k: packages.get(k) for k in CRITICAL},
        "n_packages": len(packages),
        "packages": packages,
    }
    snap["packages_sha256"] = hashlib.sha256(json.dumps(packages, sort_keys=True).encode()).hexdigest()
    with open(out, "x") as f:
        json.dump(snap, f, indent=2)
    print(json.dumps({k: snap[k] for k in ("python", "sys_prefix", "critical", "n_packages", "packages_sha256")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
