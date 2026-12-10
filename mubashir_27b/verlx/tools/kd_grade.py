#!/usr/bin/env python3
"""Sandboxed grading of KD answers (verified-pool rollouts, D2 stop probes) for LCB-format training problems.

    kd_grade.py --problems JSONL --answers JSONL --out DIR --image SIF --record RECORD.json
                --seccomp-profile JSON --work-root /dev/shm/verlx-sbx --step-prefix "srun --overlap ..."

Same backend construction and refusal as tools/p2_grade.py: ApptainerBackend + owner-signed qualification record;
exit 3 (nothing executed) unless qualification_failure() is None. problems rows are lcb.parse_problem-compatible
dicts with their hidden tests (they never leave this process); answers rows: {"problem_id", "candidate_id",
"text"}. Writes verdicts.jsonl (VerifyResult per answer) and gate.json; verdicts are cached in
<out>/cache.jsonl keyed by (problem, tests digest, answer, sandbox record).
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--problems", "--answers", "--out", "--image", "--record", "--seccomp-profile", "--work-root",
              "--step-prefix"):
        ap.add_argument(f, required=True)
    ap.add_argument("--apptainer", default="apptainer")
    ap.add_argument("--timeout", type=int, default=None)
    a = ap.parse_args(argv)
    from verlx_harness.backends.apptainer import ApptainerBackend
    from verlx_harness.execution import ExecutionPolicy, TrustedFixtureSubprocess
    from verlx_harness.graders import lcb
    from verlx_harness.kd.sandbox import SandboxVerifier, VerificationCache, sha256_text   # stdlib-only imports:

    def sha256_file(p):                         # this tool runs under the node's system python (no torch/numpy)
        import hashlib
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    be = ApptainerBackend(a.image, a.record, apptainer=a.apptainer, step_prefix=tuple(shlex.split(a.step_prefix)),
                          seccomp_profile=a.seccomp_profile, work_root=a.work_root)
    why = be.qualification_failure()
    (out / "gate.json").write_text(json.dumps({"qualified": why is None, "reason": why, "record": a.record,
                                               "record_sha256": sha256_file(a.record) if Path(a.record).is_file() else None,
                                               "limit_layer": be.limit_layer(),
                                               "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    if why is not None:
        print("REFUSED: sandbox not qualified:", why, file=sys.stderr)
        return 3
    problems = {}
    for line in Path(a.problems).read_text().splitlines():
        if line.strip():
            p = lcb.parse_problem(json.loads(line))
            problems[p["question_id"]] = p
    pol = ExecutionPolicy(TrustedFixtureSubprocess(), isolated=be)
    ver = SandboxVerifier(pol, problems, a.record, timeout=a.timeout)
    cache = VerificationCache(out / "cache.jsonl", ver)
    n = ok = 0
    with open(out / "verdicts.jsonl", "a") as fh:
        for line in Path(a.answers).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            res = cache.verify(r["problem_id"], r["text"], lcb.tests_digest(problems[r["problem_id"]]),
                               candidate_id=r["candidate_id"])
            fh.write(json.dumps({"candidate_id": r["candidate_id"], **asdict(res)}, sort_keys=True) + "\n")
            n += 1
            ok += res.passed
            if res.verdict == "blocked_isolation":
                print("STOP: sandbox qualification lapsed", file=sys.stderr)
                return 4
    print(json.dumps({"graded": n, "passed": ok, "cache_hits": cache.hits, "answers_sha256":
                      sha256_text(Path(a.answers).read_text())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
