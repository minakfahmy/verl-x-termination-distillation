#!/usr/bin/env python3
"""Candidate fit / dev / sentinel split for the real-teacher calibration pilot (Phase 5.2), from the rows a strict
keep-policy screen ACCEPTED (tools/kd_pilot.py screen-pool). Deterministic, CPU only, reads token ids and metadata
(never prints text).

    kd_pilot_split.py --screen-dir OUT --pool pool.train.T1.jsonl --pool-sha256 SHA --out DIR [--sentinel 8]

--sentinel (default 6, the Phase 5.2 candidate) sets the sentinel-set size; the fit and dev sets do not depend on it
and a larger sentinel set extends the smaller one in rank order. --close-id / --vocab default to the Qwen3.8 student
(the CPU dry run passes the tiny fixture's). Stop metadata a row carries (prompt_len, think_start, verified_stop,
stop_kind, close_pos, answer_ids) is kept, so D2 construction can run on the split output; the screened supplied-
solution rows carry none (Phase 5.3 finding: D2 for them needs an owner decision, O-15).

Rules (CALIBRATION_RULES["fit"] plus Astra 92b6abc9 M3 / S1):
  * only accepted rows; the accepted file and clearance must match the screen report's digests;
  * the screen must be a strict keep-policy screen: the clearance loads as valid with policy "keep", the report says
    "keep", and every selected row is covered by the clearance (Fable 527d0882 F3-1, F3-3);
  * every row's problem must be in the pinned T1 pool (provenance: contest id, Codeforces key, licence source) with a
    contest id (F3-4);
  * mirror guard (F3-2, partial): two eligible rows of different problems sharing a statement or content hash or a
    Codeforces key are BOTH excluded (duplicate_statement); a same-text mirror is thereby caught, a reworded one is not;
  * eligibility: total length <= MAX_TOKENS (the length the student memory path is qualified for), at least
    MIN_RESPONSE scored tokens, every id < VOCAB (student tokenizer), exactly one </think> in the response;
  * rank = sha256(SALT + example_id), ascending; dev = first DEV val-role rows; fit = first FIT train-role rows whose
    contest is not a dev contest; sentinel = first SENTINEL remaining train-role rows whose contest is neither a fit nor
    a dev contest. So the three sets are problem- and contest-disjoint (contest = the family unit available here;
    mirror-contest aliases are NOT resolved, Fable 61aca2e6 item 4);
  * every accepted row not selected gets a reason; if a set cannot be filled the tool stops (no rule is relaxed).
  * --pin-roles SG2_PLAN.json (Phase 5.6): each row may only fill the set its problem has in the self-digest-verified
    SG-2 plan (rows of unplanned problems, i.e. SG-1's, may only fill fit; a planned set must match the row's role).
    Rank order, contest bans, sizes and the BLOCKED stop are unchanged; the plan digest is bound into the manifest.
The output is a CANDIDATE: it is not final until the custodian publishes the sealed held-out digest, isolation is
attested against it, and the owner freezes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SALT = "kd-pilot-split-20261029|"
FIT, DEV, SENTINEL = 24, 12, 6
STOP_FIELDS = ("prompt_len", "think_start", "verified_stop", "stop_kind", "close_pos", "answer_ids")
# Option B (Phase 5.4) student rows: kept when present, so the split never strips their provenance
TRACE_FIELDS = ("row_provenance", "trace_id", "label_source", "observed_termination", "budget_closure",
                "stop_label_source")
MAX_TOKENS = 12288                # J-S2c / H4: split2h 12k fwd+bwd qualified; longer rows are never selected
MIN_RESPONSE = 16
VOCAB = 248320
CLOSE_ID = 248069


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rj(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def rank(eid: str) -> str:
    return hashlib.sha256((SALT + eid).encode()).hexdigest()


def stats(xs):
    xs = sorted(xs)
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "max": xs[-1], "sum": sum(xs)} if xs else {}


def load_pins(path) -> tuple:
    """({problem_id: set}, binding record) from a self-digest-verified SG-2 plan (tools/kd_sg2_plan.py)."""
    plan = json.loads(Path(path).read_text())
    body = {k: v for k, v in plan.items() if k != "self_digest"}
    got = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if plan.get("kind") != "kd-sg2-plan-v1" or plan.get("self_digest") != got:
        sys.exit(f"refusing: {path} is not an intact SG-2 plan (self_digest does not verify)")
    pin = {}
    for name in ("fit", "dev", "sentinel"):
        for pid in plan["sets"][name]["problem_ids"]:
            if pin.setdefault(pid, name) != name:
                sys.exit(f"refusing: {pid} is pinned to two sets in the plan")
    return pin, {"plan_self_digest": plan["self_digest"], "plan_sha256": sha_file(path),
                 "rule": "row set = its problem's plan set; unplanned problems -> fit; contest / problem "
                         "disjointness and set sizes still enforced (no rule relaxed)",
                 "pinned": {n: sum(v == n for v in pin.values()) for n in ("fit", "dev", "sentinel")}}


def main(argv=None):
    from verlx_harness.kd.dataset import examples_sha256
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen-dir", required=True, help="screen-pool --out-dir (accepted.jsonl, clearance.json, report)")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentinel", type=int, default=SENTINEL, help="sentinel-set size (default 6)")
    ap.add_argument("--close-id", type=int, default=CLOSE_ID)
    ap.add_argument("--vocab", type=int, default=VOCAB)
    ap.add_argument("--trace-ledger", help="Option B: trace_ledger.jsonl the student rows came from (required for them)")
    ap.add_argument("--trace-summary", help="Option B: the sealed trace_summary.json of that ledger")
    ap.add_argument("--pin-roles", help="SG2_PLAN.json (tools/kd_sg2_plan.py, self-digest verified): every row takes "
                    "the set its problem has in the plan; rows of unplanned problems (SG-1's) stay fit")
    a = ap.parse_args(argv)
    pin, pin_rec = load_pins(a.pin_roles) if a.pin_roles else (None, None)
    n_sent, close_id, vocab = a.sentinel, a.close_id, a.vocab
    sd, out = Path(a.screen_dir), Path(a.out)
    rep = json.loads((sd / "screen_report.json").read_text())
    if sha_file(sd / "accepted.jsonl") != rep["accepted_sha256"]:
        sys.exit("refusing: accepted.jsonl does not match the screen report")
    if sha_file(sd / "clearance.json") != rep["clearance_sha256"]:
        sys.exit("refusing: clearance.json does not match the screen report")
    if sha_file(a.pool) != a.pool_sha256:
        sys.exit("refusing: T1 pool digest differs from the pinned value")
    from verlx_harness.kd.clearance import Clearance
    clr = Clearance.load(sd / "clearance.json")
    if not clr.ok or clr.policy != "keep" or rep.get("policy") != "keep":
        sys.exit(f"refusing: not a valid strict keep-policy screen (clearance ok={clr.ok} policy={clr.policy}, "
                 f"report policy={rep.get('policy')})")
    pool = {r["item_id"]: r for r in rj(a.pool)}
    rows = rj(sd / "accepted.jsonl")
    reasons, elig = {}, []
    for r in rows:
        p = pool.get(r["problem_id"])
        n, s = len(r["ids"]), int(r["score_from"])
        resp = r["ids"][s:]
        why = None
        if p is None:
            why = "no_provenance"
        elif p.get("contest_id") in (None, ""):
            why = "no_contest"
        elif not clr.covers(r["problem_id"], r["ids"]):
            why = "not_cleared"
        elif r.get("role") not in ("train", "val"):
            why = "role"
        elif n > MAX_TOKENS:
            why = f"length>{MAX_TOKENS}"
        elif n - s < MIN_RESPONSE:
            why = f"response<{MIN_RESPONSE}"
        elif max(r["ids"]) >= vocab or min(r["ids"]) < 0:
            why = "token_id_outside_student_vocab"
        elif resp.count(close_id) != 1:
            why = "close_token_count!=1"
        if why:
            reasons[r["example_id"]] = why
            continue
        elig.append(dict(r, contest_id=str(p["contest_id"]), canon_key=p["canon_key"], rating_band=p.get("rating_band")))
    keys = {}
    for r in elig:
        p = pool[r["problem_id"]]
        for k in ("statement_sha256", "content_sha256", "canon_key"):
            if p.get(k):
                keys.setdefault((k, p[k]), set()).add(r["problem_id"])
    dup = {pid for ps in keys.values() if len(ps) > 1 for pid in ps}
    for r in elig:
        if r["problem_id"] in dup:
            reasons[r["example_id"]] = "duplicate_statement"
    elig = [r for r in elig if r["problem_id"] not in dup]
    elig.sort(key=lambda r: rank(r["example_id"]))
    pick = {"dev": [], "fit": [], "sentinel": []}
    used_c, used_p = {"dev": set(), "fit": set()}, set()

    if pin is not None:                       # a pinned set must match the row's screen role (dev <-> val)
        want = {"dev": "val", "fit": "train", "sentinel": "train"}
        bad = sorted(r["problem_id"] for r in elig if r["problem_id"] in pin and r["role"] != want[pin[r["problem_id"]]])
        if bad:
            sys.exit(f"refusing: pinned set disagrees with the row role for {bad[:3]}")

    def take(name, role, k, banned):
        for r in elig:
            if len(pick[name]) == k:
                break
            if r["role"] != role or r["example_id"] in reasons or r["problem_id"] in used_p:
                continue
            if pin is not None and pin.get(r["problem_id"], "fit") != name:
                continue
            if r["contest_id"] in banned:
                continue
            pick[name].append(r)
            used_p.add(r["problem_id"])
        if len(pick[name]) < k:
            sys.exit(f"BLOCKED: only {len(pick[name])} of {k} {name} rows satisfy every rule (no rule relaxed)")
        return {r["contest_id"] for r in pick[name]}

    used_c["dev"] = take("dev", "val", DEV, set())
    used_c["fit"] = take("fit", "train", FIT, used_c["dev"])
    take("sentinel", "train", n_sent, used_c["dev"] | used_c["fit"])
    chosen = {r["example_id"] for v in pick.values() for r in v}
    for r in elig:
        if r["example_id"] not in chosen:
            c = r["contest_id"]
            reasons[r["example_id"]] = ("contest_conflict" if (r["role"] == "train" and c in used_c["dev"])
                                        else "not_selected_rank")
            if pin is not None and r["example_id"] in reasons and reasons[r["example_id"]] == "not_selected_rank":
                reasons[r["example_id"]] = f"not_selected_rank (pinned {pin.get(r['problem_id'], 'fit')})"
    for v in pick.values():                   # training order of the fit set = rank order; the trainer reshuffles
        v.sort(key=lambda r: rank(r["example_id"]))
    provs = {r.get("row_provenance") for v in pick.values() for r in v}
    trace = None
    if provs == {"student_rollout"}:
        # Fable f78b73a1 T5: Option B rows are verified against their sealed trace ledger before anything is written
        from verlx_harness.kd import student_traces as ST
        from verlx_harness.kd.student_traces import ROW_PROVENANCE as row_provenance
        if not (a.trace_ledger and a.trace_summary):
            sys.exit("refusing: student-rollout rows need --trace-ledger and --trace-summary")
        led = [json.loads(l) for l in Path(a.trace_ledger).read_text().splitlines() if l.strip()]
        summ = json.loads(Path(a.trace_summary).read_text())
        try:
            ST.verify_summary(summ, led)
        except ST.TraceError as e:
            sys.exit(f"refusing: {e}")
        bad = ST.check_student_rows([r for v in pick.values() for r in v], led)
        if bad:
            sys.exit(f"refusing: {len(bad)} picked row(s) disagree with the trace ledger, e.g. {bad[:2]}")
        trace = {"ledger_sha256": summ["ledger_sha256"], "summary_self_digest": summ["self_digest"],
                 "candidates_sha256": summ.get("candidates_sha256")}
    elif provs == {None}:
        row_provenance = ("screen natural candidates (tools/kd_screen_inputs.py -> kd_h4.encode_example): "
                          "problem statement as the user turn, a FIXED short think block, then the first "
                          "distinct stdlib-only Python 3 public solution; NOT student rollouts and NOT "
                          "verified student traces (Astra 47bb1a5d F1)")
    else:
        sys.exit(f"refusing: row provenance must be uniform (all student_rollout or all supplied), got "
                 f"{sorted(map(str, provs))}")
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, v in pick.items():
        keep = [{k: r[k] for k in ("example_id", "problem_id", "role", "split", "ids", "score_from") + STOP_FIELDS
                 + TRACE_FIELDS if k in r or k not in STOP_FIELDS + TRACE_FIELDS} for r in v]
        f = out / f"{name}.jsonl"
        f.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in keep))
        sets[name] = {"file": f.name, "file_sha256": sha_file(f), "examples_sha256": examples_sha256(keep),
                      "example_ids": [r["example_id"] for r in v], "problem_ids": [r["problem_id"] for r in v],
                      "contests": sorted({r["contest_id"] for r in v}),
                      "rating_bands": {b: sum(str(r["rating_band"]) == b for r in v) for b in sorted({str(r["rating_band"]) for r in v})},
                      "total_tokens": stats([len(r["ids"]) for r in v]),
                      "response_tokens": stats([len(r["ids"]) - int(r["score_from"]) for r in v])}
    pairs = [("fit", "dev"), ("fit", "sentinel"), ("dev", "sentinel")]
    disjoint = {f"{x}|{y}": {"problems": not set(sets[x]["problem_ids"]) & set(sets[y]["problem_ids"]),
                             "contests": not set(sets[x]["contests"]) & set(sets[y]["contests"])} for x, y in pairs}
    if not all(v for d in disjoint.values() for v in d.values()):
        sys.exit(f"internal error: sets overlap {disjoint}")
    man = {"status": "CANDIDATE (Phase 5.2, 2026-10-29): not final; needs the custodian's published held-out digest, "
                     "isolation attested against it, and owner freeze",
           "rules": {"salt": SALT, "fit": FIT, "dev": DEV, "sentinel": n_sent, "max_tokens": MAX_TOKENS,
                     "min_response": MIN_RESPONSE, "vocab": vocab, "close_id": close_id,
                     "family_unit": "contest_id; same statement/content hash or Codeforces key across problems excluded; "
                                    "reworded mirror aliases unresolved",
                     "row_provenance": row_provenance,
                     "public_example_policy": clr.policy, "within_set_contest_repeats": "allowed (stratification is "
                                                                                       "per problem)"},
           "inputs": {"accepted_sha256": rep["accepted_sha256"], "clearance_sha256": rep["clearance_sha256"],
                      "screen_counts": rep["counts"], "pool_sha256": a.pool_sha256},
           "sets": sets, "disjoint": disjoint, **({"trace_ledger": trace} if trace else {}),
           **({"pinned_roles": pin_rec} if pin_rec else {}),
           "excluded": {"counts": {k: sum(v == k for v in reasons.values()) for k in sorted(set(reasons.values()))},
                        "by_example": dict(sorted(reasons.items()))},
           "eligible": len(elig), "accepted": len(rows)}
    man["self_digest"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    (out / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print(json.dumps({k: {"n": len(v["example_ids"]), "contests": len(v["contests"]), "tokens": v["total_tokens"]}
                      for k, v in sets.items()} | {"excluded": man["excluded"]["counts"], "self_digest": man["self_digest"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
