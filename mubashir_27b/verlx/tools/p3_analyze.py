#!/usr/bin/env python3
"""P3 analysis over graded results (owner: opus, 2026-10-13; revised after mission ab58b919).

  p3_analyze.py --items ITEMS.jsonl --results ARM=RESULTS.jsonl [ARM=...] --subject ARM
                [--primary ARM] [--k 5] --out REPORT.json

ITEMS.jsonl: one row per item {"item_id", "category", "tier", "format", "parent_group"} plus, for
overlays, "role": "base" (default) | "twin" and "twin_of": base item id.
RESULTS.jsonl: graded rows {"item_id", "repeat", "terminal", "flags", "finish_reason", ...}; optional
"attempt" (1 original, 2 infra retry of the same logical attempt) and "round" (1 primary, 2 feedback).

Attempt ledger (docs/P3_PREREGISTRATION.md section 5.1, astra A2):
* the schedule is repeats 1..k for every base item, in every arm;
* each logical attempt (item, repeat) resolves to exactly one outcome: a duplicate row or two rows
  that both count is refused (exit 2); an infra/provider row followed by a counted retry resolves to
  the retry;
* a logical attempt with no counted row (absent, unresolved infra, provider failure, missing
  response) is missing; one missing attempt makes the whole (arm, item) pair missing, so it is
  excluded from that arm's rates and from every paired contrast, and is reported by reason;
* rows for unknown items, repeats outside 1..k and unknown rounds are refused.
Multiplicity: one Holm family per comparator over the categories (prereg 5.2). The --primary
comparator's family is labelled primary, the others secondary-descriptive.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verlx_harness import p3failure, p3stats  # noqa: E402


def load_jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _refuse(msg: str):
    raise SystemExit(f"refusing: {msg}")


PLANNED_FAMILY_SIZE = 4            # prereg 5.2: four category hypotheses per comparator


def _int_id(v, what: str, iid: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        _refuse(f"{iid}: {what} must be an integer, got {v!r}")
    return v


def build_rates(rows: list, items: dict, k: int | None = None, rounds=(1,)) -> tuple:
    """Resolve rows into per-item (n_attempts, n_success) under the attempt ledger.

    Returns (rates, missing, outcomes): missing[item] = number of unresolved logical attempts
    (absent ones included); outcomes = one outcome() dict per row with item_id/repeat/attempt/round.
    The ledger rules are checked for every round, not only the analysed ones (verify N3): per
    (item, repeat, round) attempt 1 is required, attempt 2 is the only retry and may follow only an
    attempt 1 that did not count, and ids are integers (verify N2). k defaults to the largest repeat
    seen (at least 1); the CLI always passes the scheduled k."""
    unknown = sorted({r["item_id"] for r in rows} - set(items))
    if unknown:
        _refuse(f"results reference unknown items {unknown[:5]}")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        _refuse(f"schedule k must be a positive integer, got {k!r}")
    parsed = []
    for r in rows:
        iid = r["item_id"]
        rep = _int_id(r.get("repeat", 1), "repeat", iid)
        att = _int_id(r.get("attempt", 1), "attempt", iid)
        rnd = _int_id(r.get("round", 1), "round", iid)
        parsed.append((r, iid, rep, att, rnd))
    if k is None:
        k = max([rep for _, _, rep, _, _ in parsed] + [1])
    seen, logical, outcomes = set(), defaultdict(list), []
    for r, iid, rep, att, rnd in parsed:
        if rnd not in (1, 2):
            _refuse(f"{iid}: unknown round {rnd}")
        if not 1 <= rep <= k:
            _refuse(f"{iid}: repeat {rep} outside the scheduled 1..{k}")
        if att not in (1, 2):
            _refuse(f"{iid}: attempt {att} (only 1 and one infra retry 2 exist)")
        key = (iid, rep, att, rnd)
        if key in seen:
            _refuse(f"duplicate row for {iid} repeat {rep} attempt {att} round {rnd}")
        seen.add(key)
        o = p3failure.outcome(r, items[iid].get("format", "M-files"))
        o.update(item_id=iid, repeat=rep, attempt=att, round=rnd)
        outcomes.append(o)
        logical[(iid, rep, rnd)].append(o)
    for (iid, rep, rnd), got in logical.items():
        by_att = {o["attempt"]: o for o in got}
        if 2 in by_att and 1 not in by_att:
            _refuse(f"{iid} repeat {rep} round {rnd}: retry without its original attempt")
        if 2 in by_att and by_att[1]["counts_as_attempt"]:
            _refuse(f"{iid} repeat {rep} round {rnd}: a retry after a counted attempt "
                    f"(retries follow missing rows only)")
    rates, missing = {}, Counter()
    for iid, meta in items.items():
        if meta.get("role", "base") != "base" and not any(i == iid for i, _, _ in logical):
            continue                              # an unscheduled overlay item: not part of this ledger
        n = s = 0
        for rep in range(1, k + 1):
            got = [o for rnd in rounds for o in logical.get((iid, rep, rnd), [])]
            counted = [o for o in got if o["counts_as_attempt"]]
            if len(counted) > 1:
                _refuse(f"{iid} repeat {rep}: {len(counted)} counted rows for one logical attempt")
            if not counted:
                missing[iid] += 1
                continue
            n += 1
            s += counted[0]["status"] == "SUCCESS"
        if missing[iid] == 0 and n:
            rates[iid] = (n, s)
    return rates, missing, outcomes


def missing_by_reason(outcomes: list, missing: dict, k: int, rounds=(1,)) -> dict:
    """Per item: absent logical attempts plus the status of every uncounted row, in the analysed
    rounds only (verify N3)."""
    out = {}
    for iid, cnt in missing.items():
        mine = [o for o in outcomes if o["item_id"] == iid and o["round"] in rounds]
        reasons = Counter(o["status"] for o in mine if not o["counts_as_attempt"])
        present = {o["repeat"] for o in mine}
        absent = k - len(present)
        if absent:
            reasons["ABSENT"] = absent
        out[iid] = {"unresolved_attempts": cnt, **dict(reasons)}
    return out


def arm_summary(rates_arm: dict, items: dict, k_max: int) -> dict:
    def block(ids):
        ids = [i for i in ids if i in rates_arm]
        if not ids:
            return {"n_items": 0}
        n_min = min(rates_arm[i][0] for i in ids)
        out = {"n_items": len(ids), "pass@1": round(p3stats.arm_pass_at_k(rates_arm, 1, ids), 4)}
        # Strict majority of attempts (F8): 2 of 4 is not "solved".
        x = sum(1 for i in ids if 2 * rates_arm[i][1] > rates_arm[i][0])
        out["majority_solved"] = f"{x}/{len(ids)}"
        out["majority_wilson95"] = [round(v, 4) for v in p3stats.wilson(x, len(ids))]
        out["majority_note"] = "binary majority outcome per item, not pass@1; parents may be correlated"
        if n_min >= k_max:
            out[f"pass@{k_max}"] = round(p3stats.arm_pass_at_k(rates_arm, k_max, ids), 4)
        return out
    base = {i: m for i, m in items.items() if m.get("role", "base") == "base"}
    cats = sorted({m["category"] for m in base.values()})
    tiers = [t for t in p3stats.TIER_ORDER if any(m["tier"] == t for m in base.values())]
    return {"overall": block(base),
            "by_category": {c: block([i for i, m in base.items() if m["category"] == c]) for c in cats},
            "by_tier": {t: block([i for i, m in base.items() if m["tier"] == t]) for t in tiers},
            "by_category_tier": {f"{c}/{t}": block([i for i, m in base.items()
                                                    if m["category"] == c and m["tier"] == t])
                                 for c in cats for t in tiers}}


def distractor_block(rates_arm: dict, items: dict) -> dict:
    """Base minus twin pass@1 over complete pairs (prereg 5.5); descriptive."""
    pairs = [(m["twin_of"], i) for i, m in items.items() if m.get("role") == "twin" and m.get("twin_of")]
    done = [(b, t) for b, t in pairs if b in rates_arm and t in rates_arm]
    if not done:
        return {"pairs": 0, "pairs_scheduled": len(pairs)}
    d = [rates_arm[b][1] / rates_arm[b][0] - rates_arm[t][1] / rates_arm[t][0] for b, t in done]
    return {"pairs": len(done), "pairs_scheduled": len(pairs), "mean_base_minus_twin": round(sum(d) / len(d), 4)}


def recovery_block(outcomes: list) -> dict:
    """Feedback round (prereg 5.4): eligible = repeat-1 round-1 counted failures; success at round 2."""
    r1 = {o["item_id"]: o for o in outcomes if o["round"] == 1 and o["repeat"] == 1 and o["counts_as_attempt"]}
    eligible = {i for i, o in r1.items() if o["status"] != "SUCCESS"}
    r2 = {o["item_id"]: o for o in outcomes if o["round"] == 2 and o["counts_as_attempt"]}
    seen = [i for i in eligible if i in r2]
    x = sum(r2[i]["status"] == "SUCCESS" for i in seen)
    out = {"eligible": len(eligible), "attempted": len(seen), "recovered": x,
           "round2_missing": len(eligible) - len(seen)}
    if eligible:
        # Prereg 5.4: denominator = eligible items (verify N4); a missing round 2 is not a recovery.
        out["recovery_rate"] = round(x / len(eligible), 4)
        out["wilson95"] = [round(v, 4) for v in p3stats.wilson(x, len(eligible))]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--results", nargs="+", required=True, help="ARM=path")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--primary", default=None,
                    help="primary comparator (prereg: opus-5.5); when given it must be present (verify N7)")
    ap.add_argument("--categories", nargs="*", default=None,
                    help="the planned category hypotheses (default: the observed categories, padded to four)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261013)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = {r["item_id"]: r for r in load_jsonl(Path(a.items))}
    base = {i: m for i, m in items.items() if m.get("role", "base") == "base"}
    parent = {i: m.get("parent_group", i) for i, m in items.items()}
    rates, missing, statuses, failures, outcomes_by_arm, missing_detail = {}, {}, {}, {}, {}, {}
    for spec in a.results:
        arm, path = spec.split("=", 1)
        if arm in rates:
            _refuse(f"arm {arm} given twice")
        rates[arm], miss, outs = build_rates(load_jsonl(Path(path)), items, a.k)
        outcomes_by_arm[arm] = outs
        missing[arm] = dict(miss)
        missing_detail[arm] = missing_by_reason(outs, miss, a.k)
        statuses[arm] = p3failure.tally_status(outs)
        failures[arm] = p3failure.tally(outs)
    if a.subject not in rates:
        _refuse(f"subject {a.subject} has no results")
    others = tuple(sorted(x for x in rates if x != a.subject))
    if a.primary is not None and a.primary not in others:
        _refuse(f"declared primary comparator {a.primary} has no results")
    observed = sorted({m["category"] for m in base.values()})
    planned = list(a.categories) if a.categories else list(observed)
    for c in observed:
        if c not in planned:
            _refuse(f"category {c} is not a planned hypothesis {planned}")
    # The family is fixed by the plan: categories with no items still count as hypotheses (p = 1).
    pad = [f"unobserved-{n}" for n in range(1, PLANNED_FAMILY_SIZE - len(planned) + 1)]
    family = planned + pad
    tier_of = {i: m["tier"] for i, m in base.items()}
    rep = {"subject": a.subject, "primary": a.primary, "planned_family": family,
           "arms": sorted(rates), "n_items": len(base), "schedule_k": a.k,
           "missing_measurements": missing, "missing_by_reason": missing_detail,
           "status_counts": statuses, "failure_classes": failures,
           "per_arm": {arm: arm_summary(rates[arm], items, a.k) for arm in rates},
           "distractors": {arm: distractor_block(rates[arm], items) for arm in rates},
           "recovery": {arm: recovery_block(outcomes_by_arm[arm]) for arm in rates}}
    if others:
        comps = {}
        for o in others:
            family_label = "primary" if o == a.primary else "secondary-descriptive"
            pvals = {}
            for cat in family:
                ids = [i for i, m in base.items() if m["category"] == cat]
                key = f"{a.subject}-vs-{o}:{cat}"
                if not ids:
                    comps[key] = {"error": "no items in this planned category", "family": family_label,
                                  "estimable": False}
                    pvals[key] = 1.0
                    continue
                try:
                    bs = p3stats.cluster_bootstrap_diff(rates, a.subject, o, parent, ids, a.draws, a.seed)
                    sf = p3stats.sign_flip_test(rates, a.subject, o, parent, ids, seed=a.seed)
                except ValueError as e:
                    # Kept in the family as not estimable (p = 1), never silently dropped (astra A3).
                    comps[key] = {"error": str(e), "family": family_label, "estimable": False}
                    pvals[key] = 1.0
                    continue
                comps[key] = {**bs, "sign_flip": sf, "family": family_label, "estimable": True,
                              "interval": "marginal 95% cluster bootstrap (not simultaneous)"}
                pvals[key] = sf["p"]
            for k, (p_adj, rej) in p3stats.holm(pvals).items():
                comps[k]["holm_p"], comps[k]["holm_reject_0.05"] = round(p_adj, 6), rej
                comps[k]["holm_family_size"] = len(pvals)
        rep["paired_vs_subject"] = comps
        rep["gap_partition"] = p3stats.gap_partition(rates, a.subject, others, sorted(i for i in base
                                                     if all(i in rates[x] for x in rates)))
    tiers = p3stats.tier_separation(rates, tuple(sorted(rates)), tier_of, a.k)
    rep["tier_separation"] = tiers
    if others:
        rep["calibration_gate"] = p3stats.calibration_gate(tiers, others)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps({k: rep[k] for k in ("subject", "arms", "n_items", "missing_measurements")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
