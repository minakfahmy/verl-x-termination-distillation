"""Frozen, deterministic repetition / loop detector for KD evaluation traces (independent review R3 E1 / E2).

independent review R3: natural-close and forced-rescue rates do not measure loops, and shorter traces do not show fewer loops; a
loop claim needs a FROZEN repetition detector reported separately. This module is that detector. It is a pure
function of a token-id sequence (no model, no tokenizer, no randomness, no clock), so the same ids always give the
same verdict on any machine.

Definition (version REPETITION_DETECTOR_VERSION, parameters PARAMS; any change is a new version and a new digest):
  loop        the sequence ENDS in an exact periodic run: for some period p in 1..max_period, the longest suffix in
              which every token equals the token p positions earlier (plus the first p tokens of that run) spans at
              least max(min_span, min_repeats * p) tokens, i.e. at least min_repeats back-to-back copies of a p-token
              block and at least min_span tokens. The smallest such p is reported, with the run length.
  dup_ngram_fraction
              descriptive only, never a flag: the share of the sequence's n-grams (n = ngram) that equal an EARLIER
              n-gram of the same sequence (None for sequences shorter than n).
Apply it to the think segment of an attempt (drivers.eval_items: output_token_ids[:think_tokens]); a trace forced at
the budget while looping is the case the detector exists for. A loop flag is evidence of repetition at the end of the
think segment only: it is not a cause of failure and not a claim about the model's reasoning.
"""
from __future__ import annotations

import hashlib
import json

REPETITION_DETECTOR_VERSION = "kd-repetition-v1"
PARAMS = {"max_period": 512, "min_repeats": 4, "min_span": 128, "ngram": 16}
PARAMS_SHA256 = hashlib.sha256(json.dumps({"version": REPETITION_DETECTOR_VERSION, **PARAMS},
                                          sort_keys=True).encode()).hexdigest()


def periodic_suffix(ids, period: int) -> int:
    """Length of the longest suffix of `ids` that is periodic with `period` (0 if shorter than one period)."""
    n = len(ids)
    if period <= 0 or n < period:
        return 0
    i = n - 1
    while i - period >= 0 and ids[i] == ids[i - period]:
        i -= 1
    # positions i+1 .. n-1 equal the token one period earlier; the run also includes the period before them
    return min(n, (n - 1 - i) + period)


def dup_ngram_fraction(ids, n: int = PARAMS["ngram"]):
    if len(ids) < n:
        return None
    seen, dup, total = set(), 0, 0
    for k in range(len(ids) - n + 1):
        g = tuple(ids[k:k + n])
        total += 1
        if g in seen:
            dup += 1
        else:
            seen.add(g)
    return dup / total


def detect(ids) -> dict:
    """The frozen verdict for one token-id sequence."""
    ids = [int(x) for x in ids]
    p_cfg = PARAMS
    loop, period, span = False, None, 0
    for p in range(1, p_cfg["max_period"] + 1):
        need = max(p_cfg["min_span"], p_cfg["min_repeats"] * p)
        if need > len(ids):
            break
        run = periodic_suffix(ids, p)
        if run >= need:
            loop, period, span = True, p, run
            break
    return {"version": REPETITION_DETECTOR_VERSION, "loop": loop, "period": period, "span": span,
            "tokens": len(ids), "dup_ngram_fraction": dup_ngram_fraction(ids, p_cfg["ngram"])}


def summarise(verdicts) -> dict:
    """Arm-level loop report (descriptive; reported separately from termination, independent review R3)."""
    vs = list(verdicts)
    n = len(vs)
    loops = sum(bool(v["loop"]) for v in vs)
    fr = [v["dup_ngram_fraction"] for v in vs if v["dup_ngram_fraction"] is not None]
    return {"detector": REPETITION_DETECTOR_VERSION, "params_sha256": PARAMS_SHA256, "attempts": n, "loops": loops,
            "loop_rate": loops / n if n else None,
            "dup_ngram_fraction_mean": sum(fr) / len(fr) if fr else None}
