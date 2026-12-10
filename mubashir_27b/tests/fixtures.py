"""Shared fixtures for the B2 pipeline tests: a mini suite built once per process, writable
copies of it for tamper tests, and run helpers."""
import atexit
import copy
import json
import os
import shutil
import stat
import tempfile

from ultron_eval.build import build
from ultron_eval.common import canonical_json, read_jsonl, sha256_hex

from .test_suite import MINI

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(REPO, "configs")
_ROOT = tempfile.mkdtemp(prefix="ultron-b2-")
_SUITES = {}


def _cleanup():
    for root, dirs, files in os.walk(_ROOT):
        for name in dirs + files:
            os.chmod(os.path.join(root, name), stat.S_IRWXU)
    shutil.rmtree(_ROOT, ignore_errors=True)


atexit.register(_cleanup)


def tmpdir():
    return tempfile.mkdtemp(dir=_ROOT)


def mini_suite(global_seed=1):
    """Path of a read-only mini suite (built once per seed per process)."""
    if global_seed not in _SUITES:
        cfg = dict(copy.deepcopy(MINI), global_seed=global_seed)
        path = os.path.join(_ROOT, f"suite-{global_seed}")
        build(cfg, path, log=lambda *_: None)
        _SUITES[global_seed] = path
    return _SUITES[global_seed]


def writable_copy(suite_dir):
    dst = os.path.join(tmpdir(), "suite")
    shutil.copytree(suite_dir, dst)
    for root, dirs, files in os.walk(dst):
        for f in files:
            os.chmod(os.path.join(root, f), stat.S_IRUSR | stat.S_IWUSR)
    return dst


def rewrite_jsonl(path, fn):
    """Apply fn(records) -> records to a JSONL file (canonical serialization)."""
    recs = fn(read_jsonl(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(canonical_json(r) + "\n" for r in recs))


def reseal(suite_dir, manifest_fn=None):
    """Recompute file hashes, counts and suite_sha256, so a test reaches the deeper checks."""
    mpath = os.path.join(suite_dir, "manifest.json")
    with open(mpath) as f:
        m = json.load(f)
    for e in m["files"]:
        with open(os.path.join(suite_dir, e["path"]), "rb") as f:
            data = f.read()
        e["sha256"], e["n"] = sha256_hex(data), len([l for l in data.splitlines() if l.strip()])
    if manifest_fn:
        manifest_fn(m)
    m["suite_sha256"] = sha256_hex(canonical_json({k: m[k] for k in ("suite", "config", "files")}))
    with open(mpath, "w") as f:
        json.dump(m, f, indent=2, sort_keys=True)
    return m["suite_sha256"]


def load_cfg(kind, name):
    with open(os.path.join(CONFIGS, kind, f"{name}.json")) as f:
        return json.load(f)


ALL_OUTCOMES_MODEL = {
    "name": "fake-all", "backend": "fake", "model_id": "ultron/fake-all", "revision": "t1",
    "chat_format": "fake-plain-1",
    "fake": {"seed": 3, "mix": {o: 1 for o in (
        "correct", "incorrect", "malformed", "no_marker", "truncated", "thinking_unclosed",
        "empty", "timeout", "error_transient", "error_persistent")}},
}


def outcome_view(records):
    """Records minus fields that legitimately differ between executions of one config (session,
    timestamps, checksums, batch placement), sorted by (item_id, attempt)."""
    keep = ("item_id", "item_sha256", "task", "attempt", "status", "finish_reason", "response",
            "error", "n_prompt_tokens", "n_output_tokens", "seed")
    return sorted(([r[k] for k in keep] for r in records), key=lambda r: (r[0], r[3]))
