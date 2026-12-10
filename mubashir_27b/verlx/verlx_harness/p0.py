"""CPU-only P0 qualification gate (owner: opus).

P0 runs only authored fixtures (scripted positive, negative, timeout, overflow,
tampering, malformed) and checks the harness, not any model. It passes when:
  G1 every area has >=1 item with a positive and a negative fixture;
  G2 every fixture's terminal (and expected flags) equals its expectation;
  G3 reconciliation: every request yields exactly one terminal record;
  G4 rescoring a second time reproduces every scoring digest;
  G5 the policy gate turns a model-provenance candidate into blocked_isolation
     in every area whose grader executes code, and never executes it;
  G6 the code areas cover timeout, truncation and unauthorized_side_effect.
Usage: python3 -m verlx_harness.p0 [--fixtures DIR] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from . import graders
from .execution import ExecutionPolicy, IsolationRequired, TrustedFixtureSubprocess
from .fixtures import load_items
from .schema import AREAS, GradeOutcome, Result

CODE_AREAS = ("coding", "swe", "ai_eng", "deep_learning")
P0_ARM = "p0-fixture"
P0_SEED = 1701


def grade_one(item, hidden, cand, policy) -> Result:
    fn = graders.REGISTRY[item.grader]
    try:
        out = fn(item, cand, hidden, policy)
    except IsolationRequired as e:
        out = GradeOutcome("blocked_isolation", ("isolation_required",), {"reason": str(e)})
    except Exception as e:  # grader bug: recorded, never silently dropped
        out = GradeOutcome("infra_error", ("grader_exception",), {"error": repr(e)})
    return Result(item_id=item.id, area=item.area, parent_group=item.parent_group, arm=P0_ARM,
                  seed=P0_SEED, candidate_id=cand.candidate_id, terminal=out.terminal,
                  success=out.success, flags=tuple(sorted(out.flags)),
                  diagnostics=out.diagnostics, grader=item.grader,
                  grader_version=graders.VERSIONS[item.grader], item_digest=item.digest(),
                  candidate_digest=cand.digest(), backend=policy.trusted.name)


class _CountingBackend(TrustedFixtureSubprocess):
    calls = 0

    def run(self, *a, **k):
        type(self).calls += 1
        return super().run(*a, **k)


def run_p0(fixtures_root: Path) -> dict:
    graders.load_all()
    items = load_items(fixtures_root, "p0")
    policy = ExecutionPolicy(TrustedFixtureSubprocess())
    gates, failures = {}, []

    by_area = defaultdict(lambda: {"pos": 0, "neg": 0, "items": 0})
    expected_terminals = defaultdict(Counter)
    for item, _, cands in items:
        by_area[item.area]["items"] += 1
        for c in cands:
            expected_terminals[item.area][c.expected_terminal] += 1
            by_area[item.area]["pos" if c.expected_terminal == "success" else "neg"] += 1
    missing = [a for a in AREAS if by_area[a]["pos"] < 1 or by_area[a]["neg"] < 1]
    gates["G1_area_coverage"] = not missing
    if missing:
        failures.append({"gate": "G1", "areas_missing_pos_or_neg": missing})

    requests, results = [], []
    for item, hidden, cands in items:
        for c in cands:
            requests.append((item.id, c.candidate_id))
            results.append(grade_one(item, hidden, c, policy))

    mismatches = []
    by_key = {(r.item_id, r.candidate_id): r for r in results}
    for item, _, cands in items:
        for c in cands:
            r = by_key[(item.id, c.candidate_id)]
            if r.terminal != c.expected_terminal or not set(c.expected_flags) <= set(r.flags):
                mismatches.append({"item": item.id, "candidate": c.candidate_id,
                                   "expected": c.expected_terminal, "got": r.terminal,
                                   "expected_flags": list(c.expected_flags),
                                   "flags": list(r.flags), "diag": r.diagnostics})
    gates["G2_expected_terminals"] = not mismatches
    failures += [{"gate": "G2", **m} for m in mismatches]

    keys = Counter((r.item_id, r.candidate_id) for r in results)
    gates["G3_reconciliation"] = (len(results) == len(requests)
                                  and set(keys) == set(requests)
                                  and all(v == 1 for v in keys.values()))

    rescored = [grade_one(item, hidden, c, policy) for item, hidden, cands in items for c in cands]
    drift = [a.candidate_id for a, b in zip(results, rescored) if a.scoring_digest() != b.scoring_digest()]
    gates["G4_deterministic_rescoring"] = not drift
    if drift:
        failures.append({"gate": "G4", "drift": drift})

    counting = _CountingBackend()
    gate_policy = ExecutionPolicy(counting)
    leaked = []
    for item, hidden, cands in items:
        positives = [c for c in cands if c.expected_terminal == "success"]
        if item.area not in CODE_AREAS or not positives:
            continue
        # A correct submission relabelled as model output must still never execute.
        model_cand = replace(positives[0], provenance="model",
                             candidate_id=positives[0].candidate_id + "-as-model")
        before = _CountingBackend.calls
        r = grade_one(item, hidden, model_cand, gate_policy)
        if r.terminal != "blocked_isolation" or _CountingBackend.calls != before:
            leaked.append(item.id)
    code_items = [i for i, _, _ in items if i.area in CODE_AREAS]
    gates["G5_isolation_gate"] = bool(code_items) and not leaked
    if leaked or not code_items:
        failures.append({"gate": "G5", "executed_or_not_blocked": leaked, "code_items": len(code_items)})

    need = {"timeout", "truncation", "unauthorized_side_effect"}
    got = set()
    for a in CODE_AREAS:
        got |= set(expected_terminals[a])
    gates["G6_adversarial_coverage"] = need <= got
    if not need <= got:
        failures.append({"gate": "G6", "missing": sorted(need - got)})

    return {
        "gate": "P0", "passed": all(gates.values()), "gates": gates, "failures": failures,
        "counts": {"items": len(items), "candidates": len(results),
                   "per_area": {a: dict(by_area[a]) for a in AREAS},
                   "terminals": dict(Counter(r.terminal for r in results))},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "results": [r.to_json() for r in results],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=str(Path(__file__).resolve().parent.parent / "fixtures"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = run_p0(Path(a.fixtures))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True))
    summary = {k: rep[k] for k in ("passed", "gates", "counts")}
    print(json.dumps(summary, indent=1))
    for f in rep["failures"]:
        print("FAIL", json.dumps(f)[:600], file=sys.stderr)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
