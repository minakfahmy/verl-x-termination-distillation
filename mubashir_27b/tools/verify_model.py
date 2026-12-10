"""Read-only integrity check of a local HF model directory against an upstream file tree.

The upstream tree is the JSON returned by
``https://huggingface.co/api/models/<repo>/tree/<revision>?recursive=true``
(fetched on a machine with internet and committed under ``data/upstream/``).

For LFS files the upstream ``lfs.oid`` is the SHA-256 of the content.
For regular git files the upstream ``oid`` is the git blob SHA-1
(``sha1(b"blob <size>\\0" + content)``), so both are recomputed locally.
SHA-256 is recorded for every file regardless.

Files are only opened for reading. Usage::

    python3 -I -B verify_model.py MODEL_DIR TREE_JSON OUT_JSON [--workers N]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

CHUNK = 16 * 1024 * 1024


def hash_file(path):
    size = os.path.getsize(path)
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob %d\0" % size)
    t0 = time.time()
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            sha256.update(buf)
            blob.update(buf)
    return {"size": size, "sha256": sha256.hexdigest(),
            "git_blob_sha1": blob.hexdigest(), "seconds": round(time.time() - t0, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("tree_json")
    ap.add_argument("out_json")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    if os.path.exists(args.out_json):
        sys.exit(f"refusing to overwrite existing {args.out_json}")

    with open(args.tree_json, "rb") as f:
        tree_bytes = f.read()
    upstream = {e["path"]: e for e in json.loads(tree_bytes) if e["type"] == "file"}

    local = sorted(
        os.path.relpath(os.path.join(root, name), args.model_dir)
        for root, dirs, files in os.walk(args.model_dir)
        for name in files
        if not os.path.relpath(root, args.model_dir).startswith(".cache")
    )
    to_hash = sorted(set(local) & set(upstream))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        hashes = dict(zip(to_hash, ex.map(hash_file, [os.path.join(args.model_dir, p) for p in to_hash])))

    files = []
    for path in to_hash:
        up, h = upstream[path], hashes[path]
        if up.get("lfs"):
            expected, kind, got = up["lfs"]["oid"], "lfs_sha256", h["sha256"]
        else:
            expected, kind, got = up["oid"], "git_blob_sha1", h["git_blob_sha1"]
        files.append({"path": path, **h, "upstream_size": up["size"], "compare": kind,
                      "expected": expected, "match": got == expected and h["size"] == up["size"]})

    result = {
        "model_dir": os.path.abspath(args.model_dir),
        "upstream_tree_sha256": hashlib.sha256(tree_bytes).hexdigest(),
        "host": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started_unix": int(t0),
        "wall_seconds": round(time.time() - t0, 1),
        "n_upstream": len(upstream),
        "n_local": len(local),
        "missing_locally": sorted(set(upstream) - set(local)),
        "extra_locally": sorted(set(local) - set(upstream)),
        "n_match": sum(f["match"] for f in files),
        "files": files,
    }
    result["verified"] = (result["n_match"] == len(upstream) and not result["missing_locally"]
                          and not result["extra_locally"])
    with open(args.out_json, "x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
