"""Download pinned public dataset files from the Hugging Face Hub and verify them.

    python3 -I -B tools/fetch_datasets.py configs/datasets/b1.json OUT_DIR

For every dataset in the spec:
  1. fetch the upstream file tree at the pinned revision (provenance + expected hashes);
  2. check every requested file exists upstream with exactly the size in the spec;
  3. download from /resolve/<revision>/ and verify size and hash (LFS -> SHA-256 of content,
     otherwise git blob SHA-1), recording SHA-256 for all files;
  4. convert parquet files to canonical JSONL under OUT_DIR/derived (pyarrow, Mac side only),
     so Turing never needs pyarrow.
Writes OUT_DIR/datasets-manifest.json. OUT_DIR must not exist. Nothing is executed from the
downloaded content; it is only hashed and parsed as data.
"""
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

HF = "https://huggingface.co"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "ultron-fetch/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def to_jsonl(parquet_path, out_path):
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet_path).to_pylist()
    data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str) + "\n" for r in rows)
    data = data.encode("utf-8")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "xb") as f:
        f.write(data)
    return len(rows), hashlib.sha256(data).hexdigest()


def main(spec_path, out_dir):
    if os.path.exists(out_dir):
        sys.exit(f"refusing to overwrite {out_dir}")
    with open(spec_path, "rb") as f:
        spec_bytes = f.read()
    spec = json.loads(spec_bytes)
    manifest = {"spec": spec_path, "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
                "fetched_unix": int(time.time()), "datasets": []}
    for ds in spec["datasets"]:
        repo, rev = ds["repo"], ds["revision"]
        tree_raw = get(f"{HF}/api/datasets/{repo}/tree/{rev}?recursive=true")
        tree = {e["path"]: e for e in json.loads(tree_raw) if e["type"] == "file"}
        entry = {k: ds[k] for k in ds if k != "files"}
        entry.update({"tree_sha256": hashlib.sha256(tree_raw).hexdigest(), "files": []})
        for path, expected_size in sorted(ds["files"].items()):
            up = tree.get(path)
            if up is None or up["size"] != expected_size:
                sys.exit(f"{repo}:{path} upstream size {up and up['size']} != expected {expected_size}")
            url = f"{HF}/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
            data = get(url)
            sha256 = hashlib.sha256(data).hexdigest()
            if up.get("lfs"):
                kind, expected, got = "lfs_sha256", up["lfs"]["oid"], sha256
            else:
                kind, expected = "git_blob_sha1", up["oid"]
                got = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            if len(data) != expected_size or got != expected:
                sys.exit(f"{repo}:{path} verification failed ({kind}: {got} != {expected})")
            local = os.path.join(out_dir, "raw", repo, rev[:12], path)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            with open(local, "xb") as f:
                f.write(data)
            rec = {"path": os.path.relpath(local, out_dir), "size": len(data), "sha256": sha256,
                   "verified_by": kind, "upstream_oid": expected, "url": url}
            if path.endswith(".parquet"):
                derived = os.path.join(out_dir, "derived", repo, rev[:12],
                                       path[: -len(".parquet")] + ".jsonl")
                n, dsha = to_jsonl(local, derived)
                rec["derived_jsonl"] = {"path": os.path.relpath(derived, out_dir), "rows": n, "sha256": dsha}
            entry["files"].append(rec)
            print(f"ok {repo}@{rev[:8]} {path} {len(data)} B {kind}")
        manifest["datasets"].append(entry)
    with open(os.path.join(out_dir, "datasets-manifest.json"), "x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
