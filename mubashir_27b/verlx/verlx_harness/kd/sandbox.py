"""Verifier interface for D2 stop probes, the verified pool and evaluation.

The ONLY route to executing generated code is the harness's ExecutionPolicy with a qualified isolated backend
(ApptainerBackend + owner-signed record a932e970; docs/SANDBOX_QUALIFICATION.md). SandboxVerifier refuses to
construct otherwise, and the grader itself re-checks per call (policy.backend_for raises IsolationRequired).
Nothing in this module weakens or bypasses that gate.

Hidden tests live only inside the verifier (the `problems` mapping it is given). Callers pass a problem id and
the student's answer text and get back a verdict plus evidence hashes; they never see the tests, which is how
hidden tests are kept out of teacher prompts and training inputs (termination.LeakageGuard checks the rest).

FakeVerifier exists for CPU tests: it never executes anything (it compares the answer to a stored token) and
carries `is_fake = True`, which production entry points refuse.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from ..execution import IsolationRequired


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VerifyResult:
    problem_id: str
    passed: bool
    verdict: str                  # grader terminal ("success", "failure", "timeout", ...) or "blocked_isolation"
    answer_sha256: str
    tests_sha256: str             # digest of the hidden tests used (never the tests themselves)
    sandbox_record_sha256: str
    evidence_sha256: str          # hash of the grader's diagnostic record
    cached: bool = False


class SandboxVerifier:
    is_fake = False

    def __init__(self, policy, problems: dict, record_path, grade_fn=None, timeout: int | None = None):
        iso = getattr(policy, "isolated", None)
        if iso is None or not iso.isolation_qualified:
            why = iso.qualification_failure() if iso is not None and hasattr(iso, "qualification_failure") else "no isolated backend"
            raise IsolationRequired(f"generated code needs the qualified sandbox: {why}")
        if grade_fn is None:
            from ..graders import lcb
            grade_fn, digest = lcb.grade_generation, lcb.tests_digest
        else:
            digest = lambda p: sha256_text(json.dumps(p.get("tests", []), sort_keys=True))  # noqa: E731
        self.policy, self.problems, self.grade_fn, self.digest = policy, problems, grade_fn, digest
        self.record_sha = hashlib.sha256(Path(record_path).read_bytes()).hexdigest()
        self.timeout = timeout

    def verify(self, problem_id: str, answer_text: str, candidate_id: str = "kd") -> VerifyResult:
        prob = self.problems[problem_id]
        kw = {"candidate_id": candidate_id, "provenance": "model"}
        if self.timeout is not None:
            kw["timeout"] = self.timeout
        try:
            out = self.grade_fn(prob, answer_text, self.policy, **kw)
            verdict, diag = out.terminal, {"flags": list(out.flags), "diagnostics": out.diagnostics}
        except IsolationRequired as e:                    # qualification lapsed mid-run: never a model failure
            verdict, diag = "blocked_isolation", {"error": str(e)}
        ev = sha256_text(json.dumps(diag, sort_keys=True, default=str))
        return VerifyResult(problem_id, verdict == "success", verdict, sha256_text(answer_text), self.digest(prob),
                            self.record_sha, ev)


class FakeVerifier:
    """CPU-test stand-in: passes iff `expected[problem_id]` occurs in the answer. Executes nothing."""
    is_fake = True

    def __init__(self, expected: dict):
        self.expected = expected
        self.calls = []

    def verify(self, problem_id: str, answer_text: str, candidate_id: str = "kd") -> VerifyResult:
        self.calls.append((problem_id, answer_text))
        ok = self.expected[problem_id] in answer_text
        return VerifyResult(problem_id, ok, "success" if ok else "failure", sha256_text(answer_text),
                            sha256_text("fake:" + problem_id), "fake", sha256_text(f"{problem_id}:{ok}"))


class VerificationCache:
    """Append-only cache of verdicts keyed by (problem, hidden-tests digest, answer, sandbox record). A changed
    test set or a re-qualified sandbox therefore never reuses an old verdict. Blocked runs are not cached."""

    def __init__(self, path, verifier):
        self.path, self.v = Path(path), verifier
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mem = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                self.mem[e["key"]] = e["result"]
        self.hits = self.misses = 0

    def _key(self, problem_id, answer_text, tests_sha, record_sha):
        return sha256_text(json.dumps([problem_id, tests_sha, sha256_text(answer_text), record_sha]))

    def verify(self, problem_id: str, answer_text: str, tests_sha: str, candidate_id: str = "kd") -> VerifyResult:
        rec_sha = getattr(self.v, "record_sha", "fake")
        key = self._key(problem_id, answer_text, tests_sha, rec_sha)
        if key in self.mem:
            self.hits += 1
            return VerifyResult(**dict(self.mem[key], cached=True))
        self.misses += 1
        r = self.v.verify(problem_id, answer_text, candidate_id)
        if r.tests_sha256 != tests_sha:
            raise RuntimeError(f"{problem_id}: verifier used tests {r.tests_sha256}, cache key says {tests_sha}")
        if r.verdict != "blocked_isolation":
            self.mem[key] = asdict(r)
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": key, "result": asdict(r)}, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return r


def require_real(verifier) -> None:
    """Production entry points call this: a FakeVerifier must never produce training labels."""
    if getattr(verifier, "is_fake", True):
        raise IsolationRequired("a fake or unknown verifier cannot certify training data")
