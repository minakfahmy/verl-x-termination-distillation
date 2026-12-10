#!/usr/bin/env python3
"""SG-2 sizing (Phase 5.8, defect S3): the odds that SG-2 fills the 24 / 12 / 8 pilot split, and whether the pool can
supply the problems. CPU only, deterministic; reads ids, roles, contest ids and hashes only (never statements, never
hidden tests, never held-out content).

    kd_sg2_sizing.py odds [--totals 47,55,60] [--base 20,16,11] [--out F.json]
      Joint probability that every set reaches its row target (fit 15 = 24 - SG-1's 9, dev 12, sentinel 8), one
      rollout per problem, rollouts independent given the per-rollout eligibility p, the SAME p for all three sets
      (so the sets are positively correlated; the joint is NOT the product of the marginals unless p is fixed).
      Models of p, all from SG-1 (12 rollouts, 9 eligible; natural close 7 -> 6 eligible, budget-forced 5 -> 3):
        fixed       p = 9/12
        beta        p ~ Beta(1 + 9, 1 + 3)                        (uniform prior; exact quadrature)
        stratified  p = q pn + (1 - q) pf, q ~ Beta(1 + 7, 1 + 5), pn ~ Beta(1 + 6, 1 + 1), pf ~ Beta(1 + 3, 1 + 2)
                    (natural-close share and per-termination yield; Monte Carlo, seed 20261031, 400k draws)
      For each total N the best allocation (max joint under `beta`) is reported twice: unconstrained, and as an
      EXTENSION of the planned base split (every set >= its base size, so the 47 planned rollouts stay valid).
      Also: the per-set problems for a 90% marginal, and the smallest N whose best joint reaches 90%.
    kd_sg2_sizing.py capacity --screen-dir S --pool T1.jsonl --pool-sha256 HEX --plan SG2_PLAN.json [--out F.json]
      Problems still available beyond SG-1 and the plan under the planner's rules (kd_sg2_plan.eligible_problems,
      role, contest bans), with duplicate checks on statement / content / canon key / Codeforces id / alias keys.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

NEED = {"fit": 15, "dev": 12, "sentinel": 8}         # rows still needed from SG-2 (24 - 9 SG-1, 12, 8)
SG1 = {"rollouts": 12, "eligible": 9, "natural": 7, "natural_eligible": 6, "forced": 5, "forced_eligible": 3}
SETS = ("fit", "dev", "sentinel")
SEED, DRAWS = 20261031, 400_000


def _tail(n: int, k: int, p):
    """P(Bin(n, p) >= k), vectorised over p."""
    import numpy as np
    from math import comb
    p = np.asarray(p, dtype=float)
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def joint(sizes: dict, model: str, _cache={}) -> float:
    import numpy as np
    from math import lgamma
    if model == "fixed":
        p = SG1["eligible"] / SG1["rollouts"]
        return float(np.prod([_tail(sizes[s], NEED[s], p) for s in SETS]))
    if model == "beta":
        a, b = 1 + SG1["eligible"], 1 + SG1["rollouts"] - SG1["eligible"]
        # Gauss-Legendre on [0, 1] (numpy only; the Turing kernel venv has no scipy). 400 nodes integrate this
        # polynomial-times-Beta integrand to < 1e-10 here.
        x, w = np.polynomial.legendre.leggauss(400)
        p, w = (x + 1) / 2, w / 2
        logpdf = (a - 1) * np.log(p) + (b - 1) * np.log1p(-p) + lgamma(a + b) - lgamma(a) - lgamma(b)
        return float(np.sum(w * np.exp(logpdf) * np.prod([_tail(sizes[s], NEED[s], p) for s in SETS], axis=0)))
    if model == "stratified":
        if "p" not in _cache:
            rng = np.random.default_rng(SEED)
            q = rng.beta(1 + SG1["natural"], 1 + SG1["forced"], DRAWS)
            pn = rng.beta(1 + SG1["natural_eligible"], 1 + SG1["natural"] - SG1["natural_eligible"], DRAWS)
            pf = rng.beta(1 + SG1["forced_eligible"], 1 + SG1["forced"] - SG1["forced_eligible"], DRAWS)
            _cache["p"] = q * pn + (1 - q) * pf
        p = _cache["p"]
        return float(np.mean(np.prod([_tail(sizes[s], NEED[s], p) for s in SETS], axis=0)))
    raise ValueError(model)


def best_allocation(total: int, floor: dict, cap: dict, train_total: int = 10 ** 6) -> dict | None:
    """The allocation of `total` problems maximising the `beta` joint, each set >= max(need, floor) and <= cap, and
    fit + sentinel <= train_total (both use train-role problems)."""
    lo = {s: max(NEED[s], floor.get(s, 0)) for s in SETS}
    best = None
    for f in range(lo["fit"], cap["fit"] + 1):
        for d in range(lo["dev"], cap["dev"] + 1):
            s = total - f - d
            if s < lo["sentinel"] or s > cap["sentinel"] or f + s > train_total:
                continue
            al = {"fit": f, "dev": d, "sentinel": s}
            j = joint(al, "beta")
            if best is None or j > best[0] + 1e-12:
                best = (j, al)
    return best and best[1]


def marginal90(model: str) -> dict:
    out = {}
    for s in SETS:
        n = NEED[s]
        while joint(_single(s, n), model) < 0.9:
            n += 1
        out[s] = n
    return out


def _single(s, n):
    # the other two sets are given so many problems that they are certain: their tails are ~1
    return {x: (n if x == s else 400) for x in SETS}


def cmd_odds(a):
    totals = [int(x) for x in a.totals.split(",")]
    base = dict(zip(SETS, (int(x) for x in a.base.split(","))))
    cap = {"fit": 60, "dev": 60, "sentinel": 60}
    if a.cap:
        cap = dict(zip(SETS, (int(x) for x in a.cap.split(","))))
    models = ("fixed", "beta", "stratified")
    rows = []
    for n in totals:
        for kind, floor in (("unconstrained", {}), ("extends_base", base)):
            al = base if (n == sum(base.values())) else best_allocation(n, floor, cap, a.train_total)
            if al is None:
                rows.append({"total": n, "allocation_kind": kind, "allocation": None, "note": "infeasible under cap"})
                continue
            rows.append({"total": n, "allocation_kind": kind, "allocation": al,
                         "joint": {m: round(joint(al, m), 4) for m in models},
                         "marginal": {m: {s: round(joint(_single(s, al[s]), m), 4) for s in SETS} for m in models}})
    need90 = {}
    for m in models:
        n = sum(NEED.values())
        while True:
            al = best_allocation(n, {}, cap, a.train_total)
            if al and joint(al, m) >= 0.9:
                need90[m] = {"total": n, "allocation": al, "joint": round(joint(al, m), 4)}
                break
            n += 1
            if n > 150:
                need90[m] = None
                break
    rep = {"kind": "kd-sg2-sizing-odds-v1", "need_rows": NEED, "sg1_yield": SG1, "seed": SEED, "draws": DRAWS,
           "base": base, "cap": cap, "train_total": a.train_total, "rows": rows, "marginal_90pct_problems": {m: marginal90(m) for m in models},
           "smallest_total_joint_90pct": need90,
           "assumptions": ["one rollout per problem; independent given p", "same p for fit, dev and sentinel",
                           "SG-1 (12 train-role rollouts) is representative of SG-2 (incl. val-role dev problems)",
                           "the S4 answer_truncated exclusion does not change SG-1's 9/12 (its only capped row failed)"]}
    s = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(s + "\n")
    print(s)
    return 0


def cmd_capacity(a):
    import kd_sg2_plan as P
    from verlx_harness.kd.clearance import Clearance
    if P.sha_file(a.pool) != a.pool_sha256:
        raise SystemExit("refusing: T1 pool digest differs from the pin")
    sd = Path(a.screen_dir)
    rep = json.loads((sd / "screen_report.json").read_text())
    if P.sha_file(sd / "accepted.jsonl") != rep["accepted_sha256"]:
        raise SystemExit("refusing: accepted.jsonl does not match the screen report")
    plan = json.loads(Path(a.plan).read_text())
    if P.digest(plan) != plan["self_digest"]:
        raise SystemExit("refusing: plan self_digest does not verify")
    pool = {r["item_id"]: r for r in P.rj(a.pool)}
    ok, reasons = P.eligible_problems(P.rj(sd / "accepted.jsonl"), pool, Clearance.load(sd / "clearance.json").covers)
    sg1 = set(plan["sg1"]["attempted"])
    planned = {s: set(plan["sets"][s]["problem_ids"]) for s in SETS}
    used = sg1 | set().union(*planned.values())
    con = {s: {str(pool[p]["contest_id"]) for p in planned[s]} for s in SETS}
    sg1c = {str(pool[p]["contest_id"]) for p in sg1}
    rest = [r for r in ok.values() if r["problem_id"] not in used]
    # per-set availability for an EXTENSION of the plan (same bans as kd_sg2_plan extend)
    avail = {"dev": [r for r in rest if r["role"] == "val" and r["contest_id"] not in sg1c | con["fit"] | con["sentinel"]],
             "fit": [r for r in rest if r["role"] == "train" and r["contest_id"] not in con["dev"] | con["sentinel"]],
             "sentinel": [r for r in rest if r["role"] == "train"
                          and r["contest_id"] not in sg1c | con["fit"] | con["dev"]]}
    keys = {}
    for pid in sorted(sg1 | set(ok)):
        p = pool[pid]
        for k in ("statement_sha256", "content_sha256", "canon_key", "cf_id"):
            if p.get(k):
                keys.setdefault((k, p[k]), set()).add(pid)
        for k in p.get("alias_keys") or []:
            keys.setdefault(("alias", k), set()).add(pid)
    dups = {f"{k}={v}": sorted(ps) for (k, v), ps in keys.items() if len(ps) > 1}
    out = {"kind": "kd-sg2-capacity-v1", "plan_self_digest": plan["self_digest"], "pool_sha256": a.pool_sha256,
           "accepted_sha256": rep["accepted_sha256"], "accepted_problems": len(ok), "excluded_by_rules": reasons,
           "sg1": len(sg1), "planned": {s: len(planned[s]) for s in SETS}, "remaining_unique": len(rest),
           "remaining_by_role": {r: sum(x["role"] == r for x in rest) for r in ("train", "val")},
           "extension_candidates": {s: len(v) for s, v in avail.items()},
           "extension_note": "fit and sentinel draw on the same train-role problems (a problem / contest goes to one)",
           "train_contests_shared_by_two_remaining_problems": sorted(
               c for c in {x["contest_id"] for x in rest} if sum(x["contest_id"] == c for x in rest) > 1),
           "duplicate_keys_over_sg1_and_accepted": dups}
    s = json.dumps(out, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(s + "\n")
    print(s)
    return 0 if not dups else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("odds")
    s.add_argument("--totals", default="47,55,60")
    s.add_argument("--base", default="20,16,11")
    s.add_argument("--cap", help="max problems per set fit,dev,sentinel (default 60 each)")
    s.add_argument("--train-total", type=int, default=10 ** 6, help="max fit + sentinel (train-role problems)")
    s.add_argument("--out")
    s = sub.add_parser("capacity")
    for f in ("--screen-dir", "--pool", "--pool-sha256", "--plan"):
        s.add_argument(f, required=True)
    s.add_argument("--out")
    a = ap.parse_args(argv)
    return {"odds": cmd_odds, "capacity": cmd_capacity}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
