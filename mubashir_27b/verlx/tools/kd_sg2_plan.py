#!/usr/bin/env python3
"""SG-2 student-trace generation plan (Phase 5.6, backlog B-4). CPU only; never generates, scores or reads hidden
tests. Completes the calibration-pilot split (tools/kd_pilot_split.py sizes) on top of SG-1.

    kd_sg2_plan.py plan --screen-dir S --pool T1.jsonl --pool-sha256 HEX --sg1-inputs I --sg1-manifest DATA_MANIFEST.json
        --heldout-procedure H --heldout-digest HEX --source-manifest M --source-manifest-digest HEX --out DIR
        [--fit 24 --dev 12 --sentinel 8 --eligibility 0.75]
      Problems come only from the strict keep-policy screen's ACCEPTED rows (kd_pilot.py screen-pool), with
      kd_pilot_split's problem rules (pinned T1 provenance with a contest id, cleared by the screen's clearance, role
      train / val, no statement / content / Codeforces-key duplicate across problems) and its rank
      (sha256(SALT + example_id)). SG-1's attempted problems are excluded and SG-1's contests count as fit contests.
      Order: dev (val-role) first, then fit (train-role, contest outside dev), then sentinel (train-role, contest
      outside fit, SG-1 and dev): fit / dev / sentinel are problem- and contest-disjoint. Problems per set =
      ceil(rows still needed / eligibility). If a set cannot be filled the tool stops (no rule relaxed).
      Writes fit.jsonl, dev.jsonl, sentinel.jsonl ({problem_id, role, contest_id, rank}; the kd_traces.py inputs
      --split format) and SG2_PLAN.json (self-digested).
    kd_sg2_plan.py statements --shard train-00000-of-00039-*.parquet --shard-sha256 HEX --pool T1.jsonl --split DIR --out F
      Public statements ({problem_id, statement}) of the planned problems, from the shard's description column ONLY
      (the test columns are never loaded), each row bound to its pool entry by Codeforces key, as kd_screen_inputs.
      Feed to `kd_traces.py inputs --statements F` for the public-only preview of the trace inputs.
    kd_sg2_plan.py extend --base DIR --add fit=3,dev=3,sentinel=2 --screen-dir S --pool T1.jsonl --pool-sha256 HEX
        --heldout-procedure H --heldout-digest HEX --source-manifest M --source-manifest-digest HEX --out DIR
      Phase 5.8 (S3 option): grow an existing plan WITHOUT changing it, so rollouts already generated from the base
      stay valid. Every base set is kept as is; the added problems are the next ones in rank order under the same
      rules (not SG-1, not in the base; dev = val role, contest outside SG-1 / fit / sentinel; fit = train role,
      contest outside dev / sentinel; sentinel = train role, contest outside SG-1 / fit / dev; new dev before new fit
      before new sentinel), plus no shared statement / content / canon key / Codeforces id / alias key with any SG-1,
      base or added problem. Writes the full sets + SG2_PLAN.json (kind kd-sg2-plan-v1, `extends` = the base
      self_digest, accepted by kd_pilot_split --pin-roles) and delta/{fit,dev,sentinel}.jsonl (the added problems
      only: the --split of a separate kd_traces.py inputs work dir). Stops if a set cannot be grown (no rule relaxed).
    kd_sg2_plan.py compare --preview W --full W2
      After the full inputs are built where the hidden tests are held (slurm/kd_traces_inputs.sbatch), every public
      file of the preview must be byte-identical in the full inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

SETS = ("fit", "dev", "sentinel")
PUBLIC_FILES = ("public.jsonl", "prompts.jsonl", "train_ids.txt", "isolation.json", "families.json",
                "EXCLUSION_SUPERSET_MANIFEST.json", "EXCLUSION_SUPERSET_MANIFEST.json.sha256",
                "EXCLUSION_SUPERSET_MANIFEST.sha256")


def rj(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(obj) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in obj.items() if k != "self_digest"}, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def eligible_problems(rows, pool: dict, covers) -> tuple:
    """kd_pilot_split's problem-level rules -> ({problem_id: row}, {example_id: reason})."""
    import kd_pilot_split as KS
    reasons, ok = {}, {}
    for r in rows:
        p = pool.get(r["problem_id"])
        why = None
        if p is None:
            why = "no_provenance"
        elif p.get("contest_id") in (None, ""):
            why = "no_contest"
        elif not covers(r["problem_id"], r["ids"]):
            why = "not_cleared"
        elif r.get("role") not in ("train", "val"):
            why = "role"
        elif r["problem_id"] in ok:
            why = "second_row_of_problem"
        if why:
            reasons[r["example_id"]] = why
            continue
        ok[r["problem_id"]] = dict(r, contest_id=str(p["contest_id"]), rank=KS.rank(r["example_id"]))
    keys = {}
    for pid in ok:
        for k in ("statement_sha256", "content_sha256", "canon_key"):
            if pool[pid].get(k):
                keys.setdefault((k, pool[pid][k]), set()).add(pid)
    dup = {pid for ps in keys.values() if len(ps) > 1 for pid in ps}
    for pid in sorted(dup):
        reasons[ok.pop(pid)["example_id"]] = "duplicate_statement"
    return ok, reasons


def plan(ok: dict, attempted: set, sg1_contests: set, sizes: dict) -> tuple:
    """(picked {set: [rows]}, shortfalls {set: missing}). Greedy in rank order, contest-disjoint as module doc."""
    order = sorted((r for r in ok.values() if r["problem_id"] not in attempted), key=lambda r: (r["rank"], r["problem_id"]))
    pick, used, short = {s: [] for s in SETS}, set(), {}

    def take(name, role, banned):
        for r in order:
            if len(pick[name]) == sizes[name]:
                break
            if r["role"] == role and r["problem_id"] not in used and r["contest_id"] not in banned:
                pick[name].append(r)
                used.add(r["problem_id"])
        if len(pick[name]) < sizes[name]:
            short[name] = sizes[name] - len(pick[name])
        return {r["contest_id"] for r in pick[name]}

    dev_c = take("dev", "val", set(sg1_contests))
    fit_c = take("fit", "train", dev_c)
    take("sentinel", "train", dev_c | fit_c | set(sg1_contests))
    return pick, short


def cmd_plan(a):
    from verlx_harness.kd import data_manifest as DM, screening as SC
    from verlx_harness.kd.clearance import Clearance
    sd, out = Path(a.screen_dir), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty")
    rep = json.loads((sd / "screen_report.json").read_text())
    if sha_file(sd / "accepted.jsonl") != rep["accepted_sha256"] or sha_file(sd / "clearance.json") != rep["clearance_sha256"]:
        raise SystemExit("refusing: accepted.jsonl / clearance.json do not match the screen report")
    clr = Clearance.load(sd / "clearance.json")
    if not clr.ok or clr.policy != "keep" or rep.get("policy") != "keep":
        raise SystemExit("refusing: not a valid strict keep-policy screen")
    if sha_file(a.pool) != a.pool_sha256:
        raise SystemExit("refusing: T1 pool digest differs from the pinned value")
    pool = {r["item_id"]: r for r in rj(a.pool)}
    I = Path(a.sg1_inputs)
    meta = json.loads((I / "TRACE_INPUTS.json").read_text())
    if sha_file(I / "train_ids.txt") != meta["files"]["train_ids.txt"]:
        raise SystemExit("refusing: SG-1 train_ids.txt changed")
    attempted = {l.strip() for l in (I / "train_ids.txt").read_text().splitlines() if l.strip()}
    m = json.loads(Path(a.sg1_manifest).read_text())
    try:
        DM.verify(m)
    except DM.ManifestError as e:
        raise SystemExit(f"refusing: {e}") from None
    have = {"fit": sum(r["role"] == "train" for r in m["rows"]), "dev": sum(r["role"] == "dev" for r in m["rows"]),
            "sentinel": 0}
    sg1_contests = {str(pool[p]["contest_id"]) for p in attempted}
    need = {"fit": max(0, a.fit - have["fit"]), "dev": max(0, a.dev - have["dev"]), "sentinel": a.sentinel}
    sizes = {s: math.ceil(need[s] / a.eligibility) for s in SETS}
    ok, reasons = eligible_problems(rj(sd / "accepted.jsonl"), pool, clr.covers)
    pick, short = plan(ok, attempted, sg1_contests, sizes)
    if short:
        raise SystemExit(f"BLOCKED: sets cannot be filled under the rules (no rule relaxed): {short}")
    try:
        prov = SC.load_source_manifest(a.source_manifest, a.source_manifest_digest, "T1")
        held = SC.load_heldout(a.heldout_procedure, a.heldout_digest)
    except SC.ScreenError as e:
        raise SystemExit(f"refusing: {e}") from None
    ov = DM.heldout_overlap([r["problem_id"] for v in pick.values() for r in v], prov, held)
    bad = {p: w for p, w in ov.items() if w is None or w}
    if bad:
        raise SystemExit(f"refusing: planned problems overlap the held-out pool or lack provenance: {bad}")
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for s in SETS:
        rows = [{"problem_id": r["problem_id"], "role": r["role"], "contest_id": r["contest_id"], "rank": r["rank"]}
                for r in pick[s]]
        f = out / f"{s}.jsonl"
        f.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))
        sets[s] = {"file_sha256": sha_file(f), "problems": len(rows), "contests": sorted({x["contest_id"] for x in rows}),
                   "problem_ids": [x["problem_id"] for x in rows]}
    c = {s: set(sets[s]["contests"]) for s in SETS}
    disjoint = {"fit|dev": not c["fit"] & c["dev"], "fit|sentinel": not c["fit"] & c["sentinel"],
                "dev|sentinel": not c["dev"] & c["sentinel"], "sg1|dev": not sg1_contests & c["dev"],
                "sg1|sentinel": not sg1_contests & c["sentinel"]}
    if not all(disjoint.values()):
        raise SystemExit(f"internal error: contests overlap {disjoint}")
    n = sum(v["problems"] for v in sets.values())
    p = {"kind": "kd-sg2-plan-v1", "status": "PLAN (CPU); no rollout generated; isolation provisional",
         "rules": {"source": "strict keep-policy screen ACCEPTED rows; kd_pilot_split problem rules and rank",
                   "salt": __import__("kd_pilot_split").SALT, "order": "dev (val) -> fit (train, contest not dev) -> "
                   "sentinel (train, contest not fit / SG-1 / dev)", "sg1_attempted_excluded": True,
                   "sg1_contests_are_fit_contests": True, "eligibility_assumed": a.eligibility,
                   "eligibility_basis": "SG-1: 9 eligible of 12 rollouts (one rollout per problem)"},
         "pilot_need": {"fit": a.fit, "dev": a.dev, "sentinel": a.sentinel}, "sg1_eligible": have,
         "still_needed_rows": need, "planned_problems": {s: sets[s]["problems"] for s in SETS},
         "rollouts": n, "repeats_per_problem": 1, "sets": sets, "disjoint": disjoint,
         "sg1": {"attempted": sorted(attempted), "contests": sorted(sg1_contests),
                 "manifest_self_digest": m["self_digest"]},
         "inputs": {"accepted_sha256": rep["accepted_sha256"], "clearance_sha256": rep["clearance_sha256"],
                    "pool_sha256": a.pool_sha256, "heldout_procedure_self_digest": held["self_digest"],
                    "source_manifest_self_digest": prov["self_digest"]},
         "screen_problems": {"accepted_rows": len(rj(sd / "accepted.jsonl")), "eligible_problems": len(ok),
                             "excluded": {k: sum(v == k for v in reasons.values()) for k in sorted(set(reasons.values()))}},
         "expected_eligible_rows": {s: round(sets[s]["problems"] * a.eligibility, 1) for s in SETS}}
    p["self_digest"] = digest(p)
    (out / "SG2_PLAN.json").write_text(json.dumps(p, indent=1, sort_keys=True))
    print(json.dumps({k: p[k] for k in ("still_needed_rows", "planned_problems", "rollouts", "self_digest")}))
    return 0


def extend(ok: dict, pool: dict, base: dict, sg1: set, add: dict) -> tuple:
    """(added {set: [rows]}, shortfalls). base: {set: [problem ids]}. Same bans as the module doc (extend)."""
    used = set(sg1) | {p for v in base.values() for p in v}
    con = {s: {str(pool[p]["contest_id"]) for p in base[s]} for s in SETS}
    sg1c = {str(pool[p]["contest_id"]) for p in sg1}
    keys = set()

    def keyset(pid):
        p = pool[pid]
        ks = {(k, p[k]) for k in ("statement_sha256", "content_sha256", "canon_key", "cf_id") if p.get(k)}
        return ks | {("alias", k) for k in p.get("alias_keys") or []} | (
            {("alias", "cf:" + p["cf_id"])} if p.get("cf_id") else set())
    for pid in used:
        keys |= keyset(pid)
    order = sorted((r for r in ok.values() if r["problem_id"] not in used), key=lambda r: (r["rank"], r["problem_id"]))
    picked, short = {s: [] for s in SETS}, {}
    ban = {"dev": lambda: sg1c | con["fit"] | con["sentinel"], "fit": lambda: con["dev"] | con["sentinel"],
           "sentinel": lambda: sg1c | con["fit"] | con["dev"]}
    for name, role in (("dev", "val"), ("fit", "train"), ("sentinel", "train")):
        for r in order:
            if len(picked[name]) == add.get(name, 0):
                break
            pid = r["problem_id"]
            if r["role"] != role or pid in used or r["contest_id"] in ban[name]() or keyset(pid) & keys:
                continue
            picked[name].append(r)
            used.add(pid)
            keys |= keyset(pid)
            con[name].add(r["contest_id"])
        if len(picked[name]) < add.get(name, 0):
            short[name] = add[name] - len(picked[name])
    return picked, short


def cmd_extend(a):
    from verlx_harness.kd import data_manifest as DM, screening as SC
    from verlx_harness.kd.clearance import Clearance
    B, sd, out = Path(a.base), Path(a.screen_dir), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty")
    bp = json.loads((B / "SG2_PLAN.json").read_text())
    if bp.get("kind") != "kd-sg2-plan-v1" or digest(bp) != bp.get("self_digest"):
        raise SystemExit("refusing: the base plan is not an intact SG-2 plan")
    for s in SETS:
        if sha_file(B / f"{s}.jsonl") != bp["sets"][s]["file_sha256"]:
            raise SystemExit(f"refusing: base {s}.jsonl differs from its plan")
    rep = json.loads((sd / "screen_report.json").read_text())
    if sha_file(sd / "accepted.jsonl") != rep["accepted_sha256"] or sha_file(sd / "clearance.json") != rep["clearance_sha256"]:
        raise SystemExit("refusing: accepted.jsonl / clearance.json do not match the screen report")
    if sha_file(sd / "accepted.jsonl") != bp["inputs"]["accepted_sha256"] or \
            sha_file(sd / "clearance.json") != bp["inputs"]["clearance_sha256"]:
        raise SystemExit("refusing: the screen differs from the one the base plan was made from")
    clr = Clearance.load(sd / "clearance.json")
    if not clr.ok or clr.policy != "keep" or rep.get("policy") != "keep":
        raise SystemExit("refusing: not a valid strict keep-policy screen")
    if sha_file(a.pool) != a.pool_sha256 or a.pool_sha256 != bp["inputs"]["pool_sha256"]:
        raise SystemExit("refusing: T1 pool digest differs from the pin / the base plan")
    add = {}
    for kv in a.add.split(","):
        k, v = kv.split("=")
        if k not in SETS or int(v) < 0:
            raise SystemExit(f"bad --add entry {kv}")
        add[k] = int(v)
    pool = {r["item_id"]: r for r in rj(a.pool)}
    ok, _ = eligible_problems(rj(sd / "accepted.jsonl"), pool, clr.covers)
    base = {s: bp["sets"][s]["problem_ids"] for s in SETS}
    sg1 = set(bp["sg1"]["attempted"])
    picked, short = extend(ok, pool, base, sg1, add)
    if short:
        raise SystemExit(f"BLOCKED: sets cannot be grown under the rules (no rule relaxed): {short}")
    try:
        prov = SC.load_source_manifest(a.source_manifest, a.source_manifest_digest, "T1")
        held = SC.load_heldout(a.heldout_procedure, a.heldout_digest)
    except SC.ScreenError as e:
        raise SystemExit(f"refusing: {e}") from None
    newp = [r["problem_id"] for v in picked.values() for r in v]
    bad = {p: w for p, w in DM.heldout_overlap(newp, prov, held).items() if w is None or w}
    if bad:
        raise SystemExit(f"refusing: added problems overlap the held-out pool or lack provenance: {bad}")
    (out / "delta").mkdir(parents=True)
    sets, delta = {}, {}
    for s in SETS:
        new = [{"problem_id": r["problem_id"], "role": r["role"], "contest_id": r["contest_id"], "rank": r["rank"]}
               for r in picked[s]]
        rows = rj(B / f"{s}.jsonl") + new
        f = out / f"{s}.jsonl"
        f.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))
        g = out / "delta" / f"{s}.jsonl"
        g.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in new))
        sets[s] = {"file_sha256": sha_file(f), "problems": len(rows), "contests": sorted({x["contest_id"] for x in rows}),
                   "problem_ids": [x["problem_id"] for x in rows]}
        delta[s] = {"file_sha256": sha_file(g), "problems": len(new), "problem_ids": [x["problem_id"] for x in new]}
    c = {s: set(sets[s]["contests"]) for s in SETS}
    sg1c = set(bp["sg1"]["contests"])
    disjoint = {"fit|dev": not c["fit"] & c["dev"], "fit|sentinel": not c["fit"] & c["sentinel"],
                "dev|sentinel": not c["dev"] & c["sentinel"], "sg1|dev": not sg1c & c["dev"],
                "sg1|sentinel": not sg1c & c["sentinel"]}
    allp = [p for s in SETS for p in sets[s]["problem_ids"]]
    if not all(disjoint.values()) or len(set(allp)) != len(allp) or set(allp) & sg1:
        raise SystemExit(f"internal error: sets overlap {disjoint}")
    p = dict({k: v for k, v in bp.items() if k != "self_digest"},
             status="PLAN EXTENSION (CPU); no rollout generated; isolation provisional",
             extends={"self_digest": bp["self_digest"], "added": add, "rule": "base sets unchanged; added problems "
                      "next in rank order; contest bans against SG-1 and every base and added set; no shared "
                      "statement / content / canon / cf_id / alias key"},
             delta=delta, sets=sets, disjoint=disjoint, rollouts=len(allp),
             planned_problems={s: sets[s]["problems"] for s in SETS},
             expected_eligible_rows={s: round(sets[s]["problems"] * bp["rules"]["eligibility_assumed"], 1) for s in SETS})
    p["self_digest"] = digest(p)
    (out / "SG2_PLAN.json").write_text(json.dumps(p, indent=1, sort_keys=True))
    print(json.dumps({"planned_problems": p["planned_problems"], "added": {s: delta[s]["problems"] for s in SETS},
                      "rollouts": p["rollouts"], "self_digest": p["self_digest"]}))
    return 0


def cmd_statements(a):
    import pyarrow.parquet as pq
    if sha_file(a.shard) != a.shard_sha256:
        raise SystemExit("refusing: shard sha256 differs from the pin")
    if not Path(a.shard).name.startswith("train-00000-"):
        raise SystemExit("only train shard 0 is supported (row ids are shard-0 row numbers)")
    pool = {r["item_id"]: r for r in rj(a.pool)}
    want = sorted({r["problem_id"] for s in SETS if (Path(a.split) / f"{s}.jsonl").exists()
                   for r in rj(Path(a.split) / f"{s}.jsonl")})
    # description + Codeforces key columns only: the test columns are never read
    t = pq.read_table(a.shard, columns=["description", "cf_contest_id", "cf_index"])
    out = []
    for pid in want:
        _, split, row = pid.split(":")
        if split != "train":
            raise SystemExit(f"{pid}: not a train-split problem")
        r = {c: t.column(c)[int(row)].as_py() for c in ("description", "cf_contest_id", "cf_index")}
        p = pool[pid]
        key = f"{r['cf_contest_id']}/{r['cf_index']}"
        if key != p["cf_id"] and f"cf:{key}" not in p.get("alias_keys", []):
            raise SystemExit(f"{pid}: shard row {key} matches neither cf_id {p['cf_id']} nor its aliases")
        if p.get("statement_sha256") and hashlib.sha256(r["description"].encode()).hexdigest() != p["statement_sha256"]:
            raise SystemExit(f"{pid}: statement digest differs from the pinned pool")
        out.append({"problem_id": pid, "statement": r["description"]})
    Path(a.out).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in out))
    print(json.dumps({"statements": len(out), "sha256": sha_file(a.out)}))
    return 0


def cmd_compare(a):
    P, W = Path(a.preview), Path(a.full)
    meta = json.loads((W / "TRACE_INPUTS.json").read_text())
    files = list(PUBLIC_FILES) + [f"prompts-{i}.jsonl" for i in range(meta["slices"])]
    diff = [f for f in files if not (P / f).exists() or not (W / f).exists() or sha_file(P / f) != sha_file(W / f)]
    rep = {"compared": files, "differ": diff, "ok": not diff, "full_has_grader": (W / "lcb_problems.jsonl").exists()}
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] and rep["full_has_grader"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    for f in ("--screen-dir", "--pool", "--pool-sha256", "--sg1-inputs", "--sg1-manifest", "--heldout-procedure",
              "--heldout-digest", "--source-manifest", "--source-manifest-digest", "--out"):
        s.add_argument(f, required=True)
    s.add_argument("--fit", type=int, default=24)
    s.add_argument("--dev", type=int, default=12)
    s.add_argument("--sentinel", type=int, default=8)
    s.add_argument("--eligibility", type=float, default=0.75)
    s = sub.add_parser("extend")
    for f in ("--base", "--add", "--screen-dir", "--pool", "--pool-sha256", "--heldout-procedure", "--heldout-digest",
              "--source-manifest", "--source-manifest-digest", "--out"):
        s.add_argument(f, required=True)
    s = sub.add_parser("statements")
    for f in ("--shard", "--shard-sha256", "--pool", "--split", "--out"):
        s.add_argument(f, required=True)
    s = sub.add_parser("compare")
    s.add_argument("--preview", required=True)
    s.add_argument("--full", required=True)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "extend": cmd_extend, "statements": cmd_statements, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
