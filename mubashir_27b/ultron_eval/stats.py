"""Interval estimates and paired tests used by the report and the run comparison (stdlib only).

All resampling uses ``random.Random(seed).randrange`` (stable across CPython 3.x for integer
seeds), so every interval in a report is reproducible bit-for-bit from the same per-item scores.
"""
import math
import random

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n Bernoulli trials; None when n == 0."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _percentile_interval(values, level=0.95):
    s = sorted(values)
    b = len(s)
    lo = s[max(0, math.ceil((1 - level) / 2 * b) - 1)]
    hi = s[max(0, math.ceil((1 + level) / 2 * b) - 1)]
    return [lo, hi]


def stratified_bootstrap(strata, statistic, b=10000, seed=20261009):
    """Percentile CI for statistic(list_of_resampled_strata).

    strata: list of lists of per-item values. Each stratum is resampled with replacement
    independently, keeping its size, so a macro-average over strata keeps its weighting.
    """
    if any(len(s) == 0 for s in strata):
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(b):
        sample = [[s[rng.randrange(len(s))] for _ in range(len(s))] for s in strata]
        stats.append(statistic(sample))
    return _percentile_interval(stats)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def macro_mean(strata):
    return mean([mean(s) for s in strata])


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_delta(a, b_, b=10000, seed=20261009):
    """Percentile CI for mean(b_) - mean(a) resampling item pairs together."""
    if len(a) != len(b_) or not a:
        return None
    n, rng = len(a), random.Random(seed)
    stats = []
    for _ in range(b):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(sum(b_[i] - a[i] for i in idx) / n)
    return _percentile_interval(stats)


def holm(pvalues):
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj
