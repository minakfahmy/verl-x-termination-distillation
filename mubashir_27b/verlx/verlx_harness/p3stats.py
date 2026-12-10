"""P3 statistics (owner: opus, 2026-10-13). Stdlib only, deterministic given a seed.

Implements docs/P3_PREREGISTRATION.md section 5 on top of docs/P2_STATS_PLAN.md (astra):
item-weighted pass@1 from repeats, the unbiased pass@k estimator, Wilson intervals, paired
cluster-bootstrap CIs, an exact sign-flip permutation test for repeat-averaged paired differences,
exact McNemar for single-attempt pairs, Holm, the phase-7 A-F partition and tier-separation checks.

Inputs are plain dicts so the module is independent of any runner:
  rates[arm][item_id] = (n_attempts, n_success)          missing pairs are simply absent
  parent[item_id]     = parent group (distractor twins share their base item's parent)
"""
from __future__ import annotations

import itertools
import math
import random
from math import comb

Z95 = 1.959963984540054


# ---------------------------------------------------------------- per-item estimators
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c successes (Chen et al. 2021). Needs k <= n."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0<=c<=n and 1<=k<=n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def arm_pass_at_k(rates_arm: dict, k: int, items=None) -> float:
    """Item-weighted mean of the per-item unbiased pass@k (each item counts once)."""
    ids = sorted(items if items is not None else rates_arm)
    vals = [pass_at_k(*rates_arm[i], k) for i in ids if i in rates_arm]
    if not vals:
        raise ValueError("no items")
    return sum(vals) / len(vals)


def wilson(x: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for x successes in n independent single attempts."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------- paired comparisons
def paired_items(rates: dict, a: str, b: str, items=None) -> list:
    """Items attempted by both arms (missing pairs are reported, never imputed)."""
    ids = items if items is not None else set(rates[a]) | set(rates[b])
    return sorted(i for i in ids if i in rates[a] and i in rates[b])


def _item_p(r):
    n, c = r
    return c / n


def paired_diff(rates: dict, a: str, b: str, items=None) -> float:
    ids = paired_items(rates, a, b, items)
    if not ids:
        raise ValueError("no paired items")
    return sum(_item_p(rates[a][i]) - _item_p(rates[b][i]) for i in ids) / len(ids)


def cluster_bootstrap_diff(rates: dict, a: str, b: str, parent: dict, items=None,
                           draws: int = 10000, seed: int = 20261013, level: float = 0.95) -> dict:
    """Percentile CI for the item-weighted paired difference, resampling parent groups."""
    ids = paired_items(rates, a, b, items)
    groups = {}
    for i in ids:
        groups.setdefault(parent.get(i, i), []).append(_item_p(rates[a][i]) - _item_p(rates[b][i]))
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("need at least 2 parent groups")
    if draws < 1:
        raise ValueError("draws must be positive")
    sums = [sum(groups[k]) for k in keys]
    cnts = [len(groups[k]) for k in keys]
    rng = random.Random(seed)
    est = []
    for _ in range(draws):
        pick = [rng.randrange(len(keys)) for _ in keys]
        est.append(sum(sums[j] for j in pick) / sum(cnts[j] for j in pick))
    est.sort()
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    return {"diff": sum(sums) / sum(cnts), "lo": est[int(lo_q * (draws - 1))],
            "hi": est[int(math.ceil(hi_q * (draws - 1)))], "parents": len(keys), "items": len(ids),
            "draws": draws, "seed": seed}


def sign_flip_test(rates: dict, a: str, b: str, parent: dict, items=None,
                   max_exact: int = 20, draws: int = 100000, seed: int = 20261013) -> dict:
    """Two-sided paired permutation test on parent-level summed differences.

    Under H0 (arms exchangeable within each parent) each parent's summed difference is equally
    likely to have either sign. Exact enumeration when there are at most max_exact non-zero
    parents, otherwise Monte Carlo with a fixed seed (p includes the +1 correction).
    """
    ids = paired_items(rates, a, b, items)
    g = {}
    for i in ids:
        g[parent.get(i, i)] = g.get(parent.get(i, i), 0.0) + _item_p(rates[a][i]) - _item_p(rates[b][i])
    d = [v for v in g.values() if abs(v) > 1e-12]
    obs = abs(sum(d))
    if not d:
        return {"p": 1.0, "method": "degenerate", "nonzero_parents": 0}
    if len(d) <= max_exact:
        hits = sum(1 for signs in itertools.product((1, -1), repeat=len(d))
                   if abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12)
        return {"p": hits / 2 ** len(d), "method": "exact", "nonzero_parents": len(d)}
    rng = random.Random(seed)
    hits = sum(1 for _ in range(draws)
               if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12)
    return {"p": (hits + 1) / (draws + 1), "method": "monte_carlo", "nonzero_parents": len(d),
            "draws": draws, "seed": seed}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    """Holm step-down. Returns {name: (adjusted_p, rejected)}."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running, stop = {}, 0.0, False
    for rank, k in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[k])
        running = max(running, adj)
        rej = (not stop) and pvals[k] <= alpha / (m - rank)
        stop = stop or not rej
        out[k] = (running, rej)
    return out


def mde_paired(n: int, q: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Near-null MDE for a paired binary comparison: (z_a + z_b) * sqrt(q / n) (P2_STATS_PLAN)."""
    za = _z(1 - alpha / 2)
    zb = _z(power)
    return (za + zb) * math.sqrt(q / n)


def _z(p: float) -> float:
    """Inverse standard normal CDF by bisection on erf (no scipy)."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- phase 7 partition
SOLVE_MIN = 0.8      # an arm "solves" an item at >= 4/5 attempts
FAIL_MAX = 0.0       # an arm "fails" an item at 0/5


def item_status(r) -> str:
    p = _item_p(r)
    if p >= SOLVE_MIN:
        return "solves"
    if p <= FAIL_MAX:
        return "fails"
    return "inconsistent"


def gap_partition(rates: dict, subject: str, frontier: tuple, items=None) -> dict:
    """Owner phase-7 sets A-F. Only items attempted by every arm are classified.

    A all solve; B subject solves, every frontier arm fails; C every frontier arm solves, subject
    fails; D all fail; E subject inconsistent; F at least one frontier arm inconsistent.
    E and F may overlap each other and A-D are mutually exclusive; items in none of A-D
    (mixed outcomes) are listed under "mixed" so nothing disappears from the table.
    """
    arms = (subject,) + tuple(frontier)
    ids = sorted(items if items is not None else set.intersection(*(set(rates[a]) for a in arms)))
    ids = [i for i in ids if all(i in rates[a] for a in arms)]
    out = {k: [] for k in ("A", "B", "C", "D", "E", "F", "mixed")}
    for i in ids:
        s = item_status(rates[subject][i])
        fr = [item_status(rates[a][i]) for a in frontier]
        if s == "solves" and all(x == "solves" for x in fr):
            out["A"].append(i)
        elif s == "solves" and all(x == "fails" for x in fr):
            out["B"].append(i)
        elif s == "fails" and all(x == "solves" for x in fr):
            out["C"].append(i)
        elif s == "fails" and all(x == "fails" for x in fr):
            out["D"].append(i)
        else:
            out["mixed"].append(i)
        if s == "inconsistent":
            out["E"].append(i)
        if any(x == "inconsistent" for x in fr):
            out["F"].append(i)
    return out


# ---------------------------------------------------------------- difficulty calibration
TIER_ORDER = ("foundational", "intermediate", "advanced", "expert", "frontier")


def empirical_difficulty(rates: dict, arms, item: str) -> float:
    """1 - mean solve rate over the arms that attempted the item (equal arm weights)."""
    ps = [_item_p(rates[a][item]) for a in arms if item in rates[a]]
    if not ps:
        raise ValueError(f"{item}: no arm attempted it")
    return 1 - sum(ps) / len(ps)


def kendall_tau_b(x: list, y: list) -> float:
    """Kendall tau-b with tie correction (labels are heavily tied)."""
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den else 0.0


def tier_separation(rates: dict, arms, tier_of: dict, k: int = 5) -> dict:
    """Calibration report: per-tier mean solve rate per arm, monotonicity, tau(label, difficulty),
    and the ceiling/floor items that the preregistration says must be investigated, not dropped.

    The tier grid is the scheduled one (every tier that has an item in tier_of), so a tier with no
    data in any arm stays in the report as all-None (verify N6). An arm with no attempts in a tier
    gets None, never 0.0. Monotonicity is computed on unrounded means and is None (unevaluable) for
    an arm with any missing scheduled cell. Ceiling and floor need the full panel at the scheduled
    k: every arm (k, k) or every arm (k, 0) (prereg section 4 "5/5 each"; verify N5). Display
    values are rounded; the *_raw keys carry the exact values that calibration_gate decides on."""
    arms = tuple(arms)
    scheduled = sorted(tier_of)
    items = [i for i in scheduled if any(i in rates[a] for a in arms)]
    per_tier, raw = {}, {}
    for t in TIER_ORDER:
        its = [i for i in scheduled if tier_of[i] == t]
        if not its:
            continue
        raw[t] = {}
        for a in arms:
            got = [_item_p(rates[a][i]) for i in its if i in rates[a]]
            raw[t][a] = sum(got) / len(got) if got else None
        per_tier[t] = {a: (None if v is None else round(v, 4)) for a, v in raw[t].items()}
        per_tier[t]["n_items"] = len(its)
        per_tier[t]["n_items_with_data"] = sum(1 for i in its if i in items)
    mono = {}
    for a in arms:
        seq = [raw[t][a] for t in TIER_ORDER if t in raw]
        if len(seq) < 2 or any(v is None for v in seq):
            mono[a] = None
        else:
            mono[a] = all(seq[j] >= seq[j + 1] for j in range(len(seq) - 1))
    lab = [TIER_ORDER.index(tier_of[i]) for i in items]
    diff = [empirical_difficulty(rates, arms, i) for i in items]
    tau = kendall_tau_b(lab, diff)
    full = [i for i in items if all(i in rates[a] for a in arms)]
    all_solve = [i for i in full if all(rates[a][i] == (k, k) for a in arms)]
    all_fail = [i for i in full if all(rates[a][i] == (k, 0) for a in arms)]
    spread = {}
    for i in items:
        ps = [_item_p(rates[a][i]) for a in arms if i in rates[a]]
        spread[i] = round(max(ps) - min(ps), 4)
    return {"per_tier": per_tier, "per_tier_raw": raw, "monotone_by_arm": mono,
            "kendall_tau_b": round(tau, 4), "kendall_tau_b_raw": tau, "schedule_k": k,
            "investigate_all_solve": all_solve, "investigate_all_fail": all_fail,
            "incomplete_panel": [i for i in items if i not in full],
            "arm_spread": spread, "n_items": len(items), "n_items_scheduled": len(scheduled)}


def calibration_gate(rep: dict, frontier: tuple, min_monotone: int = 3, tau_min: float = 0.4,
                     hard_tiers=("expert", "frontier"), hard_max: float = 0.8) -> dict:
    """Prereg section 3 calibration criterion applied to a tier_separation() report, on raw values.

    "unevaluable" whenever any arm has a missing scheduled cell (amendment A1: missing cells never
    pass; verify N6) or a hard tier lacks a full frontier panel. Otherwise "pass" needs (a) at least
    min_monotone monotone arms, (b) raw tau-b >= tau_min, (c) in every hard tier present, at least
    one frontier arm with a raw mean below hard_max."""
    mono = rep["monotone_by_arm"]
    raw = rep.get("per_tier_raw") or rep["per_tier"]
    tau = rep.get("kendall_tau_b_raw", rep["kendall_tau_b"])
    reasons = []
    missing = sorted(a for a, v in mono.items() if v is None)
    if missing:
        reasons.append(f"arms with a missing scheduled tier cell: {missing}")
    a_ok = sum(1 for v in mono.values() if v) >= min_monotone
    b_ok = tau >= tau_min
    c_ok, c_missing = True, []
    for t in hard_tiers:
        cell = raw.get(t)
        vals = None if cell is None else [cell.get(a) for a in frontier]
        if vals is None or any(v is None for v in vals):
            c_missing.append(t)
            continue
        c_ok &= any(v < hard_max for v in vals)
    if c_missing:
        reasons.append(f"hard tiers without a full frontier panel: {c_missing}")
    verdict = "unevaluable" if reasons else ("pass" if (a_ok and b_ok and c_ok) else "fail")
    return {"verdict": verdict, "monotone_arms": sum(1 for v in mono.values() if v), "tau_ok": b_ok,
            "hard_tier_challenges_frontier": c_ok if not c_missing else None, "reasons": reasons}
