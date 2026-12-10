"""Core records for the VERL-X eight-area harness (contract v1).

Everything here is standard library only and runs unchanged on macOS and on the
Turing login node. Field names follow the harness method specification,
sections 2 and 3. Changing this file needs a reviewed commit, because the
graders, the statistics module and the GPU backends all import it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

AREAS = (
    "coding",
    "swe",
    "ai_eng",
    "deep_learning",
    "tool_selection",
    "agent_task",
    "reasoning",
    "reliability",
)

# Exactly one terminal label per requested (item, arm, seed). Only "success" counts
# as a binary success; every other label is a failure with a distinct reason.
TERMINALS = (
    "success",
    "failure",                  # graded, predicate false
    "timeout",
    "truncation",               # output or token cap exceeded
    "malformed",                # output contract not met
    "unauthorized_side_effect", # tampering, forged results, forbidden tool effects
    "agent_crash",
    "infra_error",              # platform fault; at most one deterministic retry
    "blocked_isolation",        # untrusted code refused: no qualified sandbox
    "not_run",                  # arm not admitted (e.g. no isolated contestant runner)
)

SPLITS = ("p0", "dev", "final")
TRACKS = ("M", "A", "MA")

# "fixture" = authored by the harness team, digest-pinned, trusted.
# "model"   = produced by any model or agent; always untrusted.
PROVENANCES = ("fixture", "model")


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(obj: Any) -> str:
    return sha256_hex(canonical_json(obj))


@dataclass(frozen=True)
class Item:
    id: str
    area: str
    parent_group: str
    split: str
    track: str
    grader: str              # key in graders.REGISTRY
    visible: dict            # what a contestant may see (prompt, files, tool schemas)
    output_contract: dict    # shape the candidate must emit
    caps: dict               # wall_s, max_output_bytes, max_turns, max_tool_calls ...
    provenance_note: str = ""
    secondary_tags: tuple = ()

    def __post_init__(self) -> None:
        if self.area not in AREAS:
            raise ValueError(f"{self.id}: unknown area {self.area}")
        if self.split not in SPLITS:
            raise ValueError(f"{self.id}: unknown split {self.split}")
        if self.track not in TRACKS:
            raise ValueError(f"{self.id}: unknown track {self.track}")

    def digest(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class Candidate:
    """One submission for one item. For P0 fixtures, expected_terminal is set."""
    item_id: str
    candidate_id: str
    provenance: str
    payload: dict                       # files / answer / tool plan, per output_contract
    expected_terminal: str | None = None
    expected_flags: tuple = ()

    def __post_init__(self) -> None:
        if self.provenance not in PROVENANCES:
            raise ValueError(f"{self.candidate_id}: unknown provenance {self.provenance}")
        if self.expected_terminal is not None and self.expected_terminal not in TERMINALS:
            raise ValueError(f"{self.candidate_id}: unknown terminal {self.expected_terminal}")

    def digest(self) -> str:
        return digest({"item_id": self.item_id, "candidate_id": self.candidate_id,
                       "provenance": self.provenance, "payload": self.payload})


@dataclass(frozen=True)
class GradeOutcome:
    terminal: str
    flags: tuple = ()
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.terminal not in TERMINALS:
            raise ValueError(f"unknown terminal {self.terminal}")

    @property
    def success(self) -> bool:
        return self.terminal == "success"


@dataclass(frozen=True)
class Result:
    item_id: str
    area: str
    parent_group: str
    arm: str
    seed: int
    candidate_id: str
    terminal: str
    success: bool
    flags: tuple
    diagnostics: dict
    grader: str
    grader_version: str
    item_digest: str
    candidate_digest: str
    backend: str

    def to_json(self) -> dict:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d

    def scoring_digest(self) -> str:
        """Digest of everything rescoring must reproduce (excludes timings)."""
        d = self.to_json()
        d["diagnostics"] = {k: v for k, v in self.diagnostics.items() if not k.endswith("_s")}
        return digest(d)
