"""verlx_harness/kd/sandbox.py: the verifier only runs behind a qualified sandbox; caching is keyed safely.
Nothing here executes generated code: the qualified path is exercised with a fake grade function behind a
stub backend whose isolation_qualified flag is set by the test."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from verlx_harness.execution import ExecutionPolicy, IsolationRequired
from verlx_harness.kd import sandbox as SB


class StubBackend:
    def __init__(self, qualified):
        self.isolation_qualified = qualified

    def qualification_failure(self):
        return None if self.isolation_qualified else "owner_approval missing"


class Outcome:
    def __init__(self, terminal):
        self.terminal, self.flags, self.diagnostics = terminal, (), {"n": 1}


def fake_grade(problem, text, policy, **kw):
    if not policy.isolated.isolation_qualified:
        raise IsolationRequired("lapsed")
    return Outcome("success" if problem["want"] in text else "failure")


class Verifier(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="kd-sb-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.record = self.dir / "record.json"
        self.record.write_text(json.dumps({"owner_approval": None}))
        self.problems = {"p1": {"want": "42", "tests": [{"input": "1", "output": "42"}]}}

    def test_refuses_unqualified_or_missing_sandbox(self):
        with self.assertRaisesRegex(IsolationRequired, "owner_approval missing"):
            SB.SandboxVerifier(ExecutionPolicy(trusted=None, isolated=StubBackend(False)), self.problems, self.record)
        with self.assertRaisesRegex(IsolationRequired, "no isolated backend"):
            SB.SandboxVerifier(ExecutionPolicy(trusted=None), self.problems, self.record)

    def test_real_apptainer_backend_without_signed_record_is_refused(self):
        from verlx_harness.backends.apptainer import ApptainerBackend
        be = ApptainerBackend(self.dir / "missing.sif", self.record)
        self.assertFalse(be.isolation_qualified)
        with self.assertRaises(IsolationRequired):
            SB.SandboxVerifier(ExecutionPolicy(trusted=None, isolated=be), self.problems, self.record)

    def test_qualified_path_verdicts_and_lapse(self):
        be = StubBackend(True)
        v = SB.SandboxVerifier(ExecutionPolicy(trusted=None, isolated=be), self.problems, self.record, grade_fn=fake_grade)
        self.assertTrue(v.verify("p1", "answer 42").passed)
        r = v.verify("p1", "answer 41")
        self.assertFalse(r.passed)
        self.assertEqual(len(r.tests_sha256), 64)
        be.isolation_qualified = False
        self.assertEqual(v.verify("p1", "42").verdict, "blocked_isolation")

    def test_fake_is_never_accepted_for_training_labels(self):
        with self.assertRaises(IsolationRequired):
            SB.require_real(SB.FakeVerifier({"p": "x"}))
        with self.assertRaises(IsolationRequired):
            SB.require_real(object())

    def test_cache_keys_and_persistence(self):
        fv = SB.FakeVerifier({"p": "ok"})
        path = self.dir / "cache.jsonl"
        tsha = SB.sha256_text("fake:p")
        c = SB.VerificationCache(path, fv)
        self.assertTrue(c.verify("p", "ok!", tsha).passed)
        self.assertTrue(c.verify("p", "ok!", tsha).cached)
        self.assertEqual((c.hits, c.misses, len(fv.calls)), (1, 1, 1))
        c2 = SB.VerificationCache(path, fv)                                  # reload from disk
        self.assertTrue(c2.verify("p", "ok!", tsha).cached)
        with self.assertRaises(RuntimeError):                                # tests changed -> no stale reuse
            c2.verify("p", "ok!", SB.sha256_text("other tests"))

    def test_blocked_runs_are_not_cached(self):
        be = StubBackend(True)
        v = SB.SandboxVerifier(ExecutionPolicy(trusted=None, isolated=be), self.problems, self.record, grade_fn=fake_grade)
        c = SB.VerificationCache(self.dir / "c.jsonl", v)
        tsha = v.digest(self.problems["p1"])
        be.isolation_qualified = False
        self.assertEqual(c.verify("p1", "42", tsha).verdict, "blocked_isolation")
        be.isolation_qualified = True
        self.assertFalse(c.verify("p1", "42", tsha).cached)


if __name__ == "__main__":
    unittest.main()
