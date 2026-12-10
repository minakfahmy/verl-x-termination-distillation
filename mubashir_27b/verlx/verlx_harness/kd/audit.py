"""Teacher memorisation audit for the sealed test statements (report section 6.7).

A teacher that has memorised a test problem assigns its exact statement an unusually high likelihood compared
with (a) a perturbed version of the same statement and (b) statements it cannot have seen. Two signals:

    Min-K% prob (Shi et al., 2023): mean log-prob of the k% least likely tokens of the statement (high = suspicious)
    perturbation gap: NLL(perturbed) - NLL(original), per token (large positive = suspicious)

Perturbation (deterministic, meaning-preserving enough for a likelihood contrast): every integer is replaced by a
different integer of the same digit count, and sentences are rotated by one. Each signal is converted to a z-score
against CONTROL statements (newly written or post-cutoff problems the teacher cannot have seen), and an item is
flagged when either z-score exceeds `z_flag`. This is a screening heuristic, not proof; flagged items are reported
and excluded from the headline analysis by the pre-registered rule, never silently dropped.

The scorer is any callable ids -> per-token target log-probs (StreamedTeacher.score in the GPU job).
"""
from __future__ import annotations

import random
import re
import statistics

_INT = re.compile(r"\d+")
_SENT = re.compile(r"(?<=[.!?])\s+")


def perturb_text(text: str, seed: int = 0) -> str:
    rng = random.Random(f"perturb:{seed}:{len(text)}")

    def sub(m):
        s = m.group(0)
        lo = 10 ** (len(s) - 1) if len(s) > 1 else 0
        hi = 10 ** len(s) - 1
        v = int(s)
        for _ in range(10):
            w = rng.randint(lo, hi)
            if w != v:
                return str(w)
        return str((v + 1) % (hi + 1))
    t = _INT.sub(sub, text)
    sents = _SENT.split(t.strip())
    if len(sents) > 1:
        sents = sents[1:] + sents[:1]
    return " ".join(sents)


def min_k_prob(token_logps, k: float = 0.2) -> float:
    xs = sorted(float(x) for x in token_logps)
    n = max(1, int(len(xs) * k))
    return sum(xs[:n]) / n


def nll(token_logps) -> float:
    xs = [float(x) for x in token_logps]
    return -sum(xs) / len(xs)


def item_signals(scorer, text: str, encode, seed: int = 0) -> dict:
    o = scorer(encode(text))
    p = scorer(encode(perturb_text(text, seed)))
    return {"nll": nll(o), "nll_perturbed": nll(p), "gap": nll(p) - nll(o), "min_k": min_k_prob(o)}


def audit(scorer, encode, items: dict, controls: dict, z_flag: float = 3.0, seed: int = 0) -> dict:
    """items / controls: id -> statement text. Returns per-item signals, z-scores vs controls and flags."""
    if len(controls) < 5:
        raise ValueError("need at least 5 control statements to calibrate")
    ctrl = {k: item_signals(scorer, t, encode, seed) for k, t in controls.items()}

    def z(v, key):
        xs = [c[key] for c in ctrl.values()]
        mu, sd = statistics.mean(xs), statistics.pstdev(xs) or 1e-9
        return (v - mu) / sd
    out = {}
    for k, t in items.items():
        s = item_signals(scorer, t, encode, seed)
        s["z_gap"], s["z_min_k"] = z(s["gap"], "gap"), z(s["min_k"], "min_k")
        s["flagged"] = s["z_gap"] > z_flag or s["z_min_k"] > z_flag
        out[k] = s
    return {"items": out, "controls": ctrl, "flagged": sorted(k for k, v in out.items() if v["flagged"]),
            "z_flag": z_flag}
