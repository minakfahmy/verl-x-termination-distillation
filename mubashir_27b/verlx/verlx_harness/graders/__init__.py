"""Grader registry (contract v1).

A grader is `grade(item, candidate, hidden, policy) -> GradeOutcome`.
  item      schema.Item
  candidate schema.Candidate
  hidden    dict loaded from the item's hidden/ directory (custodian-owned checks;
            never shown to the candidate and never copied into its workdir)
  policy    execution.ExecutionPolicy; graders that execute code MUST obtain the
            backend via policy.backend_for(candidate) and let IsolationRequired
            propagate (the runner turns it into terminal "blocked_isolation").

Graders must be deterministic, must not trust anything the candidate claims about
itself, and must report tampering with terminal "unauthorized_side_effect".
Register with @register("name", version="1").

Modules:
  code_exec.py                       coding, swe, ai_eng, deep_learning
  tool_selection.py agent_task.py
  reasoning.py reliability.py        the remaining areas
"""
from __future__ import annotations

import importlib
import pkgutil

REGISTRY: dict = {}
VERSIONS: dict = {}


def register(name: str, version: str = "1"):
    def deco(fn):
        if name in REGISTRY:
            raise ValueError(f"grader {name} registered twice")
        REGISTRY[name] = fn
        VERSIONS[name] = version
        return fn
    return deco


def load_all() -> None:
    for mod in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{mod.name}")
