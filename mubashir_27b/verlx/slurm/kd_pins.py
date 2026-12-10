"""Refuse unless the running interpreter has exactly the pinned versions (slurm/kd_pins.json). stdlib only.

    python kd_pins.py kd_pins.json      exit 0 and print the versions, or exit 1 naming every mismatch
"""
import importlib.metadata as md
import json
import sys


def mismatches(pins: dict, python: str, installed) -> list:
    bad = [] if python == pins["python"] else [f"python {python} != {pins['python']}"]
    for name, want in sorted(pins["packages"].items()):
        have = installed(name)
        if have != want:
            bad.append(f"{name} {have or 'MISSING'} != {want}")
    return bad


def _installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def main(argv):
    pins = json.load(open(argv[1]))
    py = ".".join(map(str, sys.version_info[:3]))
    bad = mismatches(pins, py, _installed)
    for name in sorted(pins["packages"]):
        print(f"{name} {_installed(name)}")
    print(f"python {py}")
    if bad:
        print("PIN MISMATCH: " + "; ".join(bad), file=sys.stderr)
        return 1
    print("pins OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
