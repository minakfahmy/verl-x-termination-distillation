#!/usr/bin/env python3
"""Merge the shard outputs of one hf_continue condition into one generations directory (opus, 2026-10-16).

  p3inf_merge_shards.py --prompts p3cal/prompts.jsonl --out MERGED_DIR SHARD_DIR [SHARD_DIR ...]

Refuses (exit 3, nothing written) unless:
  * every shard run.json names the same condition, manifest digest, prompts digest, policy and source job;
  * the shard indices are exactly 0..n-1 for one n, and each shard ran on a different physical GPU
    (gpu_uuid) when the uuids are known;
  * no shard stopped on memory (memory_stop) and every shard finished (finished_at);
  * every (item, repeat) of the policy appears exactly once across the shards, and in the shard that
    owns it (run.json shard_attempts).
Writes generations-r<rep>.jsonl in prompt order (rows byte-identical to the shard lines), run.json
(shards, sessions, totals) and MERGE.json (sha256 of every input and output file). Never edits a shard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


class MergeError(Exception):
    pass


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def merge(prompts: Path, shard_dirs: list, out: Path) -> dict:
    recs = [json.loads(x) for x in prompts.read_text().splitlines() if x.strip()]
    order = [r["item_id"] for r in recs]
    runs = []
    for d in shard_dirs:
        p = Path(d) / "run.json"
        if not p.exists():
            raise MergeError(f"{d}: no run.json")
        runs.append((Path(d), json.loads(p.read_text())))
    keys = ("condition", "manifest_sha256", "prompts_sha256", "policy")
    first = runs[0][1]
    for d, r in runs:
        for k in keys:
            if r.get(k) != first.get(k):
                raise MergeError(f"{d}: {k} differs from {runs[0][0]}")
        if (r.get("source") or {}).get("job") != (first.get("source") or {}).get("job"):
            raise MergeError(f"{d}: source job differs")
        if r.get("memory_stop"):
            raise MergeError(f"{d}: stopped on memory ({r['memory_stop'].get('error')}); resume it first")
        if not r.get("finished_at"):
            raise MergeError(f"{d}: did not finish")
    shards = [tuple(r.get("shard") or (0, 1)) for _, r in runs]
    n = shards[0][1]
    if sorted(i for i, _ in shards) != list(range(n)) or any(m != n for _, m in shards):
        raise MergeError(f"shard indices {shards} are not exactly 0..{n - 1} of {n}")
    uuids = [r.get("gpu_uuid") for _, r in runs]
    if all(uuids) and len(set(uuids)) != len(uuids):
        raise MergeError(f"two shards ran on the same GPU: {uuids}")
    reps = first["policy"]["repeats"]
    want = {f"{i}:r{rep}" for rep in reps for i in order}
    got, owner, lines_in = {}, {}, {}
    for d, r in runs:
        mine = set(r.get("shard_attempts") or [])
        for rep in reps:
            f = d / f"generations-r{rep}.jsonl"
            if not f.exists():
                continue
            lines_in[str(f)] = sha(f.read_bytes())
            for ln in f.read_text().splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                key = f"{row['item_id']}:r{rep}"
                if row.get("repeat") != rep or key not in want:
                    raise MergeError(f"{f}: foreign row {key}")
                if key in got:
                    raise MergeError(f"duplicate attempt {key} in {owner[key]} and {d}")
                if mine and key not in mine:
                    raise MergeError(f"{d}: attempt {key} is not in its shard_attempts")
                got[key], owner[key] = ln, str(d)
    missing = sorted(want - set(got))
    if missing:
        raise MergeError(f"{len(missing)} attempts missing, e.g. {missing[:5]}")
    out.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for rep in reps:
        body = "".join(got[f"{i}:r{rep}"] + "\n" for i in order)
        name = f"generations-r{rep}.jsonl"
        (out / name).write_text(body)
        outputs[name] = sha(body.encode())
    actions = {}
    for ln in got.values():
        a = json.loads(ln)["meta"]["continuation"]["action"]
        actions[a] = actions.get(a, 0) + 1
    run = {k: first.get(k) for k in ("stage", "condition", "arm", "prompts_sha256", "manifest_sha256", "policy",
                                     "inference", "source", "generation", "cue_ids", "verlx_commit",
                                     "max_context_tokens", "backend", "hardware")}
    run.update(job=first.get("job"), merged_from=[
        {"dir": str(d), "shard": r.get("shard"), "job": r.get("job"), "host": r.get("host"),
         "gpu_uuid": r.get("gpu_uuid"), "cuda_visible_devices": r.get("cuda_visible_devices"),
         "sessions": r.get("sessions"), "load_s": r.get("load_s"), "wall_s": r.get("wall_s"),
         "continuation_wall_s": r.get("continuation_wall_s"), "actions": r.get("actions"),
         "memory_cap": r.get("memory_cap")} for d, r in runs], actions=actions,
        continuation_wall_s=round(sum(r.get("continuation_wall_s") or 0 for _, r in runs), 1))
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))
    rep_ = {"attempts": len(got), "actions": actions, "shards": n, "inputs_sha256": lines_in,
            "outputs_sha256": outputs, "run_json_sha256": sha((out / "run.json").read_bytes())}
    (out / "MERGE.json").write_text(json.dumps(rep_, indent=1))
    return rep_


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args(argv)
    try:
        r = merge(Path(a.prompts), a.shards, Path(a.out))
    except (MergeError, FileExistsError) as e:
        print(f"MERGE REFUSED: {e}", file=sys.stderr)
        return 3
    print(json.dumps({k: r[k] for k in ("attempts", "actions", "shards")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
