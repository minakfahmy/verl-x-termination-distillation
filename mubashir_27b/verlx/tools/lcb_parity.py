#!/usr/bin/env python3
"""LCB grader parity: our sandbox-split grader (verlx_harness/graders/lcb.py) against the official checker.

The official side runs the unmodified lcb_runner/evaluation/testing_util.py (LiveCodeBench @ 28fef95, a verbatim
copy is tests/lcb_official/official_lcb_testing_util.py) the way compute_code_generation_metrics.check_correctness
does: run_test(sample, test=code, timeout=t) in a child process with the global timeout (t + 1) * N + 5 and
sys.set_int_max_str_digits(50000); no result -> [-1] * N. numpy is stubbed in the child when missing (the
checker imports it but never uses it).

AUTHORED PROGRAMS ONLY. Both sides execute the program on this machine (ours through the trusted-fixture
backend), so --programs must contain programs written by the harness team, never model output.

  python3 -I tools/lcb_parity.py --data ULTRON-Data/livecodebench/test6.jsonl \
      --programs ULTRON-Data/livecodebench/parity/programs.json --out ULTRON-Data/livecodebench/parity/REPORT.json \
      [--tests public|all] [--timeout 6]
programs.json: [{"question_id": ..., "name": ..., "code": ..., "expect_pass": true|false}, ...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verlx_harness.execution import ExecutionPolicy, TrustedFixtureSubprocess  # noqa: E402
from verlx_harness.graders import lcb  # noqa: E402

OFFICIAL = ROOT / "tests" / "lcb_official" / "official_lcb_testing_util.py"
OFFICIAL_SHA256 = "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2"

CHILD = r'''
import json, sys, types
spec = json.load(open(sys.argv[2]))
sys.set_int_max_str_digits(50000)
try:
    import numpy
except ImportError:
    sys.modules["numpy"] = types.ModuleType("numpy")
import importlib.util
s = importlib.util.spec_from_file_location("official_testing_util", sys.argv[1])
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
out = sys.stdout
res, meta = m.run_test(spec["sample"], test=spec["code"], debug=False, timeout=spec["timeout"])
fixed = [bool(r) if type(r).__name__ == "bool_" else r for r in res]
out.write("\nOFFICIAL " + json.dumps({"results": fixed}) + "\n"); out.flush()
'''


def sample_of(problem: dict) -> dict:
    """CodeGenerationProblem.get_evaluation_sample: public + private inputs/outputs, fn_name."""
    return {"input_output": json.dumps({"inputs": [t["input"] for t in problem["tests"]],
                                        "outputs": [t["output"] for t in problem["tests"]],
                                        "fn_name": problem["fn_name"]})}


def run_official(problem: dict, code: str, timeout: int) -> list:
    n = len(problem["tests"])
    with tempfile.TemporaryDirectory(prefix="lcb-official-") as d:
        spec = Path(d) / "spec.json"
        spec.write_text(json.dumps({"sample": sample_of(problem), "code": code, "timeout": timeout}))
        try:
            p = subprocess.run([sys.executable, "-I", "-c", CHILD, str(OFFICIAL), str(spec)], cwd=d,
                               stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=(timeout + 1) * n + 5)
        except subprocess.TimeoutExpired:
            return [-1] * n
    for ln in reversed(p.stdout.splitlines()):
        if ln.startswith("OFFICIAL "):
            return json.loads(ln[len("OFFICIAL "):])["results"]
    return [-1] * n


def run_ours(problem: dict, code: str, timeout: int):
    pol = ExecutionPolicy(TrustedFixtureSubprocess())
    out = lcb.grade_code(problem, code, pol, candidate_id="parity", provenance="fixture", timeout=timeout)
    return out, out.diagnostics.get("official_results")


def compare(problem: dict, code: str, timeout: int) -> dict:
    off = run_official(problem, code, timeout)
    ours, ours_res = run_ours(problem, code, timeout)
    return {"official_results": off, "official_pass": lcb.passed(off) and len(off) == len(problem["tests"]),
            "ours_results": ours_res, "ours_terminal": ours.terminal, "ours_flags": list(ours.flags),
            "ours_pass": ours.success, "results_equal": off == ours_res}


def only_public(problem: dict, n_public: int) -> dict:
    return dict(problem, tests=problem["tests"][:n_public])


def main(argv=None) -> int:
    import hashlib
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", choices=("public", "all"), default="public")
    ap.add_argument("--timeout", type=int, default=lcb.DEFAULT_TIMEOUT)
    a = ap.parse_args(argv)
    if hashlib.sha256(OFFICIAL.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        raise SystemExit("refusing: the vendored official checker is not the pinned copy")
    progs = json.loads(Path(a.programs).read_text())
    want = {p["question_id"] for p in progs}
    probs = {}
    with open(a.data) as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["question_id"] in want:
                p = lcb.parse_problem(r)
                probs[p["question_id"]] = only_public(p, p["n_public"]) if a.tests == "public" else p
    rows = []
    for pr in progs:
        prob = probs[pr["question_id"]]
        c = compare(prob, pr["code"], a.timeout)
        c.update(question_id=pr["question_id"], name=pr["name"], mode=prob["mode"], n_tests=len(prob["tests"]),
                 expect_pass=pr["expect_pass"], expectation_met=c["official_pass"] == pr["expect_pass"])
        rows.append(c)
        print(pr["question_id"], pr["name"], "official", c["official_pass"], "ours", c["ours_pass"],
              "equal" if c["results_equal"] else "DIFF", flush=True)
    summary = {"cases": len(rows), "verdict_agree": sum(r["official_pass"] == r["ours_pass"] for r in rows),
               "results_equal": sum(r["results_equal"] for r in rows),
               "expectation_met": sum(r["expectation_met"] for r in rows), "tests": a.tests,
               "timeout": a.timeout, "official": {"file": str(OFFICIAL.relative_to(ROOT)), "sha256": OFFICIAL_SHA256,
                                                   **lcb.UPSTREAM}}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary))
    return 0 if summary["verdict_agree"] == summary["results_equal"] == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
