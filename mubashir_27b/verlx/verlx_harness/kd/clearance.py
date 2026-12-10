"""Leakage clearances: the binding record that a token sequence was screened against its problem's hidden material.

A clearance file lists entries "<problem_id>:<sha256 of the token ids>" plus the digests of the tokenizer used to
decode the sequences and of the hidden material screened against. Every consumer of training or teacher inputs calls
require(problem_id, ids): selection (also when it reuses an earlier selection), sequence export for the teacher,
teacher scoring, D2 resolution (shortened and unchanged examples) and training (review 9e1c3a35 N1). An entry
cleared for problem A does not clear the same ids for problem B. A file with hits or uncovered problems clears
nothing.

Schema 2 (Phase 5.1) records the public-statement-example policy the screen ran under (kd/screening.py): "keep"
(strict: public examples stay in the hidden set) or "strip" (docs/KD_H4_PLAN.md section 9), the per-problem
removed counts, and the problems whose hidden set the strip emptied. A schema-2 file without a valid policy record,
or with any emptied problem, clears nothing. Schema 1 files (H4) are read as policy "keep". A ClearanceSet refuses
to mix policies, and a consumer may require one (`policy=`).

Schema-2 files carry a self_digest (sha256 of the canonical JSON without it, as isolation.py) and a file whose
digest does not verify clears nothing, so an edited `cleared` list is refused (independent review 61aca2e6 item 1). Schema 1
is accepted only where a caller passes allow_schema1=True (the H4 / h4diag engineering paths), so a strip file
relabelled as schema 1 cannot pass a pilot or study consumer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ClearanceError(RuntimeError):
    pass


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids], sort_keys=True).encode()).hexdigest()


def entry(problem_id: str, ids) -> str:
    return f"{problem_id}:{ids_sha(ids)}"


def tokenizer_sha(tok_dir) -> str:
    p = Path(tok_dir) / "tokenizer.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "none"


def hidden_sha(hidden: dict) -> str:
    return hashlib.sha256(json.dumps({k: sorted(v) for k, v in hidden.items()}, sort_keys=True).encode()).hexdigest()


SCHEMA = 2
POLICIES = ("keep", "strip")


def _digest(data: dict) -> str:
    body = {k: v for k, v in data.items() if k != "self_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sign(data: dict) -> dict:
    """The clearance with its self_digest (written by kd_pilot.screen)."""
    return dict(data, self_digest=_digest(data))


def _policy_ok(data: dict) -> bool:
    if data.get("schema") == 1:
        return True
    if data.get("schema") != 2 or data.get("public_example_policy") not in POLICIES:
        return False
    removed = data.get("public_examples_removed")
    if not isinstance(removed, dict) or not all(isinstance(v, int) and v >= 0 for v in removed.values()):
        return False
    if data["public_example_policy"] == "keep" and any(removed.values()):
        return False
    return (not data.get("emptied_by_public_examples") and bool(data.get("screened_hidden_sha256"))
            and data.get("self_digest") == _digest(data))


class Clearance:
    def __init__(self, data: dict, path=None, allow_schema1: bool = False):
        self.path, self.data = path, data
        self.entries = set(data.get("cleared", []))
        # a clearance without its context (schema, tokenizer, hidden-material digest) clears nothing (review f0dc1188 R1)
        self.ok = (not data.get("hits") and not data.get("problems_without_hidden_material")
                   and data.get("schema") in ((1, SCHEMA) if allow_schema1 else (SCHEMA,)) and _policy_ok(data)
                   and data.get("tokenizer_sha256") not in (None, "", "unknown", "none")
                   and bool(data.get("hidden_sha256")))
        self.tokenizer_sha256, self.hidden_sha256 = data.get("tokenizer_sha256"), data.get("hidden_sha256")
        self.policy = data.get("public_example_policy", "keep") if data.get("schema") == 2 else "keep"

    def check_context(self, tokenizer_sha256=None, hidden_sha256=None) -> None:
        if tokenizer_sha256 is not None and self.tokenizer_sha256 != tokenizer_sha256:
            raise ClearanceError(f"{self.path}: screened with another tokenizer")
        if hidden_sha256 is not None and self.hidden_sha256 != hidden_sha256:
            raise ClearanceError(f"{self.path}: screened against another hidden-material set")

    @classmethod
    def load(cls, path, allow_schema1: bool = False) -> "Clearance":
        p = Path(path)
        return cls(json.loads(p.read_text()), p, allow_schema1=allow_schema1)

    def sha256(self) -> str:
        return hashlib.sha256(Path(self.path).read_bytes()).hexdigest() if self.path else "memory"

    def covers(self, problem_id: str, ids) -> bool:
        return self.ok and entry(problem_id, ids) in self.entries

    def require(self, problem_id: str, ids, where: str = "") -> None:
        if not self.ok:
            raise ClearanceError(f"clearance {self.path} has hits or uncovered problems: it clears nothing")
        if entry(problem_id, ids) not in self.entries:
            raise ClearanceError(f"{where or problem_id}: token sequence not cleared for problem {problem_id} "
                                 f"by {self.path}")


class ClearanceSet:
    """Several clearances (e.g. the pool screen and the probe / D2 screen): a sequence is cleared if any clears it."""

    def __init__(self, paths, tokenizer_sha256=None, hidden_sha256=None, policy=None, allow_schema1: bool = False):
        """All clearances must share one tokenizer, one hidden-material digest and one public-example policy, equal
        to the expected ones when given (the consumer's own tokenizer; the hidden digest recorded at selection)."""
        if not paths:
            raise ClearanceError("no clearance given")
        self.items = [Clearance.load(p, allow_schema1=allow_schema1) for p in paths]
        bad = [str(c.path) for c in self.items if not c.ok]
        if bad:
            raise ClearanceError(f"clearance(s) with hits, uncovered problems or no context: {bad}")
        if len({c.tokenizer_sha256 for c in self.items}) != 1 or len({c.hidden_sha256 for c in self.items}) != 1:
            raise ClearanceError("clearances were made with different tokenizers or hidden-material sets")
        if len({c.policy for c in self.items}) != 1:
            raise ClearanceError("clearances were made under different public-example policies")
        if policy is not None and self.items[0].policy != policy:
            raise ClearanceError(f"clearances use public-example policy {self.items[0].policy!r}, required {policy!r}")
        for c in self.items:
            c.check_context(tokenizer_sha256, hidden_sha256)
        self.tokenizer_sha256, self.hidden_sha256 = self.items[0].tokenizer_sha256, self.items[0].hidden_sha256
        self.policy = self.items[0].policy
        self.sha256s = [c.sha256() for c in self.items]

    def record(self) -> dict:
        """What a consumer binds into its run / store manifest (independent review 61aca2e6 items 1, 5, 12)."""
        return {"clearance_sha256s": self.sha256s, "public_example_policy": self.policy,
                "hidden_sha256": self.hidden_sha256, "tokenizer_sha256": self.tokenizer_sha256}

    def require(self, problem_id: str, ids, where: str = "") -> None:
        bad = [c.path for c in self.items if not c.ok]
        if bad:
            raise ClearanceError(f"clearance(s) with hits or uncovered problems: {bad}")
        if not any(c.covers(problem_id, ids) for c in self.items):
            raise ClearanceError(f"{where or problem_id}: token sequence not cleared for problem {problem_id}")
