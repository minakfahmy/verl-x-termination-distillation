"""Canonical arm names of the CS541 KD study (owner-approved research design, 2026-10-28).

Internal ids (S / D1 / D2) are STABLE: data files, manifests, attestations, score-store keys, run hashes and the
trainer use them, and they never change. Study labels (A2 / A3 / A4) are what the pre-registration, reports and
the paper use. The mapping is one-to-one:

    study  internal  arm
    A2     S         verified self-training control: CE-only SFT on the verified student pool (no teacher)
    A3     D1        conventional teacher distillation: 0.5 CE + 0.5 KL over top-64 U {</think>} U tail
    A4     D2        termination-aware teacher distillation: D1's loss on the same examples shortened to t*, the
                     earliest teacher-ranked stop whose answer passes the sandbox
    T0     T0        base student, inference only
    T0-F   T0-F      base student with inline C4096 forced closure, inference only (same generation pass as T0)

HISTORICAL: docs/SDGEN_SCOPE_OPTIONS.md (2026-10-24) used A0 / A1 / A2 / A3 for an older SELF-distillation design
(A0 base, A1 base + budget forcing, A2 verified self-distillation, A3 termination-aware verified
self-distillation). Those labels are superseded and do NOT mean the arms above; see SUPERSEDED_SDGEN below.
"""
from __future__ import annotations

ALIASES = {"A2": "S", "A3": "D1", "A4": "D2"}                 # study label -> internal id (one-to-one)
INTERNAL = {v: k for k, v in ALIASES.items()}                  # internal id -> study label
BASELINES = ("T0", "T0-F")
TRAINED_CHOICES = tuple(INTERNAL) + tuple(ALIASES)              # CLI --arm for trained arms (either form)
DESCRIPTIONS = {
    "S": "verified self-training control (CE-only SFT on the verified student pool)",
    "D1": "conventional teacher distillation (0.5 CE + 0.5 KL, top-64 U </think> U tail)",
    "D2": "termination-aware teacher distillation (D1 loss, shortened to the earliest sandbox-verified "
          "teacher-ranked stop t*)",
    "T0": "base student, inference only",
    "T0-F": "base student with inline C4096 forced closure, inference only",
}
# The 2026-10-24 self-distillation scheme (docs/SDGEN_SCOPE_OPTIONS.md), kept for reading old documents only.
SUPERSEDED_SDGEN = {
    "A0": "base (now T0)",
    "A1": "base + budget forcing, inference only (now T0-F)",
    "A2": "standard verified self-distillation (closest current arm: S, now labelled A2)",
    "A3": "termination-aware verified SELF-distillation, no teacher (no current arm; D2 is the teacher version)",
}


def internal(arm: str) -> str:
    """A2/A3/A4 or S/D1/D2 or T0/T0-F -> the internal id."""
    if arm in ALIASES:
        return ALIASES[arm]
    if arm in INTERNAL or arm in BASELINES:
        return arm
    raise ValueError(f"unknown arm {arm!r}; study labels {sorted(ALIASES)}, internal ids {sorted(INTERNAL)}, "
                     f"baselines {list(BASELINES)}")


def study(arm: str) -> str:
    """Internal id -> study label (baselines keep their names)."""
    a = internal(arm)
    return INTERNAL.get(a, a)


def label(arm: str) -> str:
    """Report label, e.g. 'A4 (D2)'; baselines as they are."""
    a = internal(arm)
    return f"{INTERNAL[a]} ({a})" if a in INTERNAL else a


def table_markdown() -> str:
    rows = ["| Study label | Internal id | Arm |", "|---|---|---|"]
    for s, a in ALIASES.items():
        rows.append(f"| {s} | {a} | {DESCRIPTIONS[a]} |")
    for b in BASELINES:
        rows.append(f"| {b} | {b} | {DESCRIPTIONS[b]} |")
    return "\n".join(rows) + "\n"
