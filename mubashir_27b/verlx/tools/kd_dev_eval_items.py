#!/usr/bin/env python3
"""Development-evaluation items for the first adapter smoke (Phase 5.8). CPU only, deterministic. Reads public
statements from the CodeContests train shard 0 DESCRIPTION column only (test columns never loaded), and ids /
hashes / contest ids of the held-out candidate pool. Never reads hidden tests, sealed items or held-out content.

    kd_dev_eval_items.py --shard train-00000-of-00039-*.parquet --shard-sha256 HEX --pool T1.jsonl --pool-sha256 HEX
        --screen-dir S --plan SG2_PLAN.json [--plan EXT/SG2_PLAN.json ...] --heldout-procedure H --heldout-digest HEX
        --source-manifest M --source-manifest-digest HEX --exclusion-manifest EXCLUSION_SUPERSET_MANIFEST.json
        --exclusion-sha256 HEX [--primary 2] [--spare 10] --out DIR

Item rule (every exclusion is recorded per problem in selection.json):
  * a pinned T1 pool problem whose row is in train shard 0 (so its hidden tests are in the same screen-inputs
    problems.jsonl the SG-1 / SG-2 graders use: a later grading needs no new hidden-test source);
  * NOT a screen-accepted problem (accepted.jsonl): that excludes SG-1, every SG-2 set (fit, dev, sentinel) and every
    problem a plan extension could still add, so the items stay disjoint from any training or validation row;
  * NOT in any given plan (SG-1 attempted + all sets) - checked again explicitly;
  * contest NOT a contest of any accepted problem (family = cf-contest:<id>, as kd_traces.py) and NOT a held-out
    candidate contest; no held-out problem id / canon key (data_manifest.heldout_overlap, the screening rule);
  * no statement / content / canon / Codeforces id / alias key shared with an accepted problem, a held-out candidate
    or another item; a non-empty public statement whose sha256 equals the pool's statement_sha256.
Order: sha256(SALT + problem_id) ascending; the first --primary are primary, the next --spare are spares.

Writes (read-only): items.primary.jsonl, items.spare.jsonl (rows {item_id, statement}: exactly the public-item format
tools/kd_drive.py eval --items reads; drivers.eval_prompts refuses hidden fields), template.txt (the frozen LCB stdin
template, kd_traces.TEMPLATE, the one SG-1 / SG-2 prompts use), split/dev.jsonl (the kd_traces.py inputs --split
rows, to build the grader file later where the hidden tests are held), families.json, isolation.json (PROVISIONAL
attestation against the exclusion superset), selection.json (self-digested), SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

SALT = "kd-dev-eval-items-20261031|"


def rj(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def keyset(p: dict) -> set:
    ks = {(k, p[k]) for k in ("statement_sha256", "content_sha256", "canon_key") if p.get(k)}
    if p.get("cf_id"):
        ks |= {("cf", p["cf_id"])}
    for k in p.get("alias_keys") or []:
        ks.add(("cf", k[3:] if k.startswith("cf:") else k))
    return ks


def main(argv=None):
    import pyarrow.parquet as pq
    import kd_traces
    from verlx_harness.kd import data_manifest as DM, dataset as D, isolation as ISO, screening as SC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--shard", "--shard-sha256", "--pool", "--pool-sha256", "--screen-dir", "--heldout-procedure",
              "--heldout-digest", "--source-manifest", "--source-manifest-digest", "--exclusion-manifest",
              "--exclusion-sha256", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--plan", action="append", required=True)
    ap.add_argument("--primary", type=int, default=2)
    ap.add_argument("--spare", type=int, default=10)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty")
    if not Path(a.shard).name.startswith("train-00000-") or sha_file(a.shard) != a.shard_sha256:
        raise SystemExit("refusing: not the pinned CodeContests train shard 0")
    if sha_file(a.pool) != a.pool_sha256:
        raise SystemExit("refusing: T1 pool digest differs from the pin")
    if sha_file(a.exclusion_manifest) != a.exclusion_sha256:
        raise SystemExit("refusing: exclusion superset manifest digest differs from the pin")
    sd = Path(a.screen_dir)
    rep = json.loads((sd / "screen_report.json").read_text())
    if sha_file(sd / "accepted.jsonl") != rep["accepted_sha256"]:
        raise SystemExit("refusing: accepted.jsonl does not match the screen report")
    try:
        prov = SC.load_source_manifest(a.source_manifest, a.source_manifest_digest, "T1")
        held = SC.load_heldout(a.heldout_procedure, a.heldout_digest)
    except SC.ScreenError as e:
        raise SystemExit(f"refusing: {e}") from None
    pool = {r["item_id"]: r for r in rj(a.pool)}
    accepted = {r["problem_id"] for r in rj(sd / "accepted.jsonl")}
    planned, plans = set(), []
    for pf in a.plan:
        p = json.loads(Path(pf).read_text())
        body = {k: v for k, v in p.items() if k != "self_digest"}
        if p.get("kind") != "kd-sg2-plan-v1" or sha(json.dumps(body, sort_keys=True, separators=(",", ":"))) != p["self_digest"]:
            raise SystemExit(f"refusing: {pf} is not an intact SG-2 plan")
        planned |= set(p["sg1"]["attempted"]) | {x for s in ("fit", "dev", "sentinel") for x in p["sets"][s]["problem_ids"]}
        plans.append({"path": str(pf), "self_digest": p["self_digest"]})
    proc = json.loads(Path(a.heldout_procedure).read_text())
    hitems = proc["candidate_pool"]["items"]
    man = json.loads(Path(a.exclusion_manifest).read_text())
    if {i["item_id"] for i in man["items"]} != {i["item_id"] for i in hitems}:
        raise SystemExit("refusing: the exclusion superset does not list exactly the held-out candidate pool")
    held_contests = {str(i["contest_id"]) for i in hitems}
    held_keys = {("canon_key", i["canon_key"]) for i in hitems if i.get("canon_key")} | \
                {("content_sha256", i["content_sha256"]) for i in hitems if i.get("content_sha256")}
    train_contests = {str(pool[p]["contest_id"]) for p in accepted | planned}
    train_keys = set().union(*(keyset(pool[p]) for p in accepted | planned))
    t = pq.read_table(a.shard, columns=["description", "cf_contest_id", "cf_index"])
    nrows = t.num_rows
    cand = sorted(p for p in pool if p.startswith("code_contests:train:") and int(p.split(":")[2]) < nrows)
    order = sorted(cand, key=lambda p: (sha(SALT + p), p))
    ov = DM.heldout_overlap(cand, prov, held)
    reasons, chosen, keys_used, eligible_unused = {}, [], set(), []
    for pid in order:
        p = pool[pid]
        why = []
        if pid in accepted:
            why.append("screen_accepted (possible training / validation row)")
        if pid in planned:
            why.append("in an SG-1 / SG-2 plan")
        if p.get("contest_id") in (None, ""):
            why.append("no_contest")
        elif str(p["contest_id"]) in train_contests:
            why.append("contest shared with a training-side problem")
        if p.get("contest_id") not in (None, "") and str(p["contest_id"]) in held_contests:
            why.append("held-out candidate contest")
        if ov.get(pid) is None:
            why.append("no source provenance")
        elif ov[pid]:
            why.append("held-out overlap: " + ",".join(ov[pid]))
        ks = keyset(p)
        if ks & train_keys:
            why.append("key shared with a training-side problem")
        if ks & held_keys:
            why.append("key shared with a held-out candidate")
        if ks & keys_used:
            why.append("key shared with another item")
        if not why:
            row = int(pid.split(":")[2])
            r = {c: t.column(c)[row].as_py() for c in ("description", "cf_contest_id", "cf_index")}
            k = f"{r['cf_contest_id']}/{r['cf_index']}"
            if k != p["cf_id"] and f"cf:{k}" not in (p.get("alias_keys") or []):
                why.append("shard row key differs from the pool")
            elif not (r["description"] or "").strip():
                why.append("empty statement")
            elif p.get("statement_sha256") and sha(r["description"]) != p["statement_sha256"]:
                why.append("statement digest differs from the pool")
        if why:
            reasons[pid] = why
            continue
        if len(chosen) < a.primary + a.spare:       # keep scanning so every problem's exclusion is recorded
            chosen.append((pid, r["description"]))
            keys_used |= ks
        else:
            eligible_unused.append(pid)
    if len(chosen) < a.primary + a.spare:
        raise SystemExit(f"BLOCKED: only {len(chosen)} items satisfy the rule (need {a.primary + a.spare})")
    out.mkdir(parents=True)
    items = [{"item_id": pid, "statement": st} for pid, st in chosen]
    wj(out / "items.primary.jsonl", items[:a.primary])
    wj(out / "items.spare.jsonl", items[a.primary:])
    (out / "template.txt").write_text(kd_traces.TEMPLATE)
    (out / "split").mkdir()
    wj(out / "split" / "dev.jsonl", [{"problem_id": pid, "role": "val", "contest_id": str(pool[pid]["contest_id"]),
                                      "rank": sha(SALT + pid)} for pid, _ in chosen])
    ids = [pid for pid, _ in chosen]
    fam = {pid: f"cf-contest:{pool[pid]['contest_id']}" for pid in ids}
    fam.update({i["item_id"]: f"cf-contest:{i['contest_id']}" for i in hitems})
    (out / "families.json").write_text(json.dumps(fam, indent=1, sort_keys=True))
    try:
        att = ISO.attest(ids, a.exclusion_manifest, a.exclusion_sha256, fam, out / "isolation.json")
    except ISO.IsolationError as e:
        raise SystemExit(f"refusing: {e}") from None
    # what kd_drive eval will compute for each item (drivers.eval_prompts): prompt and canonical content digests
    tmpl = kd_traces.TEMPLATE
    per = [{"item_id": it["item_id"], "tier": "primary" if n < a.primary else "spare", "rank": sha(SALT + it["item_id"]),
            "contest_id": str(pool[it["item_id"]]["contest_id"]), "cf_id": pool[it["item_id"]]["cf_id"],
            "rating": pool[it["item_id"]].get("rating"), "statement_sha256": sha(it["statement"]),
            "prompt_sha256": sha(tmpl.format(statement=it["statement"], starter_code="")),
            "content_sha256": D.sha256_bytes(D.canon(it))} for n, it in enumerate(items)]
    sel = {"kind": "kd-dev-eval-items-v1", "status": "DEVELOPMENT ONLY (engineering smoke; never a result; isolation "
           "provisional against the exclusion superset)", "salt": SALT,
           "inputs": {"shard": Path(a.shard).name, "shard_sha256": a.shard_sha256, "shard_rows": nrows,
                      "pool_sha256": a.pool_sha256, "accepted_sha256": rep["accepted_sha256"], "plans": plans,
                      "heldout_procedure_self_digest": held["self_digest"],
                      "source_manifest_self_digest": prov["self_digest"], "exclusion_sha256": a.exclusion_sha256,
                      "template_id": kd_traces.TEMPLATE_ID, "template_sha256": sha(tmpl)},
           "considered": len(order), "items": per, "eligible_not_used": eligible_unused, "excluded": dict(sorted(reasons.items())),
           "excluded_counts": {}, "isolation_self_digest": att["self_digest"],
           "disjoint": {"from_accepted_problems": not set(ids) & accepted, "from_plans": not set(ids) & planned,
                        "contests_from_training_side": not {p["contest_id"] for p in per} & train_contests,
                        "contests_from_heldout": not {p["contest_id"] for p in per} & held_contests,
                        "keys_from_training_side": not set().union(*(keyset(pool[i]) for i in ids)) & train_keys,
                        "keys_from_heldout": not set().union(*(keyset(pool[i]) for i in ids)) & held_keys}}
    for w in reasons.values():
        for x in w:
            x = x.split(":")[0]
            sel["excluded_counts"][x] = sel["excluded_counts"].get(x, 0) + 1
    if not all(sel["disjoint"].values()):
        raise SystemExit(f"internal error: {sel['disjoint']}")
    sel["self_digest"] = sha(json.dumps(sel, sort_keys=True, separators=(",", ":")))
    (out / "selection.json").write_text(json.dumps(sel, indent=1, sort_keys=True))
    files = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha_file(out / f)}  ./{f}\n" for f in files))
    for f in out.rglob("*"):
        os.chmod(f, 0o555 if f.is_dir() else 0o444)
    os.chmod(out, 0o555)
    print(json.dumps({"primary": ids[:a.primary], "spare": ids[a.primary:], "considered": len(order),
                      "excluded_counts": sel["excluded_counts"], "selection_self_digest": sel["self_digest"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
