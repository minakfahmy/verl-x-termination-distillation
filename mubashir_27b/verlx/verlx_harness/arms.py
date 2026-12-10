"""Comparison arms. Records owner decision 1 of 2026-10-11.

Primary frontier comparator for RQ1: Claude Opus 5.5. Fable 5.1 and GPT-6 Astra are
independent secondary comparators; the combined three-model collaboration is a
separate arm evaluated on its own. No planned comparison is removed.

An arm is runnable only after its runner is admitted (isolated contestant runner,
trusted model broker, no repo/mailbox/memory visibility). Until then every request
for it is recorded as terminal "not_run". Collaborating engineering sessions are
never contestants.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    id: str
    role: str            # subject | primary | secondary | collaboration | proxy
    model: str
    tracks: tuple        # "M", "A"
    runner: str          # backend that would serve it
    admitted: bool = False
    note: str = ""


ARMS = (
    Arm("ultron-27b", "subject", "Qwen3.8-27B NF4 (ULTRON, rev 1d4bf0f2ff60)", ("M", "A"),
        "hf-local-turing", note="B4 baseline reproduced, job <job-id>"),
    Arm("proxy-9b", "proxy", "Qwen3.5-9B (rev c20223623576)", ("M", "A"), "hf-local-turing",
        note="download authorized 2026-10-11, task verlx-proxy-download"),
    Arm("opus-5.5", "primary", "claude-opus-5-5", ("M", "A"), "isolated-api-runner",
        note="PRIMARY frontier comparator (owner decision 1)"),
    Arm("fable-5.1", "secondary", "claude-fable-5-1", ("M", "A"), "isolated-api-runner"),
    Arm("astra-gpt6", "secondary", "GPT-6 Astra", ("M", "A"), "isolated-api-runner"),
    Arm("collab-3", "collaboration", "opus-5.5 + fable-5.1 + astra-gpt6", ("A",),
        "isolated-api-runner", note="separate arm; topology frozen before running"),
)

PRIMARY = "opus-5.5"


def get(arm_id: str) -> Arm:
    for a in ARMS:
        if a.id == arm_id:
            return a
    raise KeyError(arm_id)
