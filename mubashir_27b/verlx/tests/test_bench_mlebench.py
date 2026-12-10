"""MLE-bench adapter. SYNTHETIC competition ids, descriptions and grading reports (CompetitionReport.to_dict shape);
no Kaggle or MLE-bench content. Nothing is executed or downloaded."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from verlx_harness.bench import common as c
from verlx_harness.bench import mlebench as mle

IMG = "localhost/mlebench-env@sha256:" + "34" * 32


def report(**kw):
    r = {"competition_id": "synthetic-housing", "score": 0.95, "gold_threshold": 0.9, "silver_threshold": 0.8,
         "bronze_threshold": 0.7, "median_threshold": 0.5, "any_medal": True, "gold_medal": True,
         "silver_medal": False, "bronze_medal": False, "above_median": True, "submission_exists": True,
         "valid_submission": True, "is_lower_better": False, "created_at": "2026-10-18T00:00:00",
         "submission_path": "/scratch/run/submission.csv"}
    r.update(kw)
    return r


class TestLoader(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_split_and_description(self):
        (self.root / "low.txt").write_text("# synthetic split\nsynthetic-housing\nsynthetic-digits\n")
        self.assertEqual(mle.load_split(self.root, "low.txt"), ["synthetic-housing", "synthetic-digits"])
        d = self.root / "competitions" / "synthetic-housing"
        d.mkdir(parents=True)
        (d / "description.md").write_text("SYNTHETIC: predict price.\n")
        comp = mle.load_competition(self.root / "competitions", "synthetic-housing")
        pr = mle.render_prompt(comp)
        self.assertIn("SYNTHETIC: predict price.", pr)
        self.assertIn("/home/submission/submission.csv", pr)

    def test_refusals(self):
        (self.root / "bad.txt").write_text("ok-one\n../etc\n")
        (self.root / "dup.txt").write_text("a-b\na-b\n")
        for rel in ("bad.txt", "dup.txt", "missing.txt"):
            with self.subTest(rel=rel), self.assertRaises(c.BenchError):
                mle.load_split(self.root, rel)
        with self.assertRaises(c.BenchError):
            mle.load_competition(self.root, "../x")
        d = self.root / "comps" / "synthetic-x"
        d.mkdir(parents=True)
        os.symlink("/etc/hosts", d / "description.md")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            mle.load_competition(self.root / "comps", "synthetic-x")
        with self.assertRaises(c.BenchError):
            mle.submission_line("synthetic-x", "relative.csv")
        self.assertEqual(json.loads(mle.submission_line("synthetic-x", "/s/sub.csv")),
                         {"competition_id": "synthetic-x", "submission_path": "/s/sub.csv"})


class TestPlan(unittest.TestCase):
    def test_gpu_needs_approval(self):
        comp = {"competition_id": "synthetic-housing", "description": ""}
        p = mle.plan(comp, image=IMG, sif_dir="/s", run_dir="/r", data_dir="/data/synthetic-housing")
        self.assertIn("GPU", p.excluded)
        self.assertEqual(p.gpus, 0)
        self.assertEqual(p.network, "none")
        self.assertIn(c.Mount("/data/synthetic-housing", "/home/data", "ro"), p.mounts)
        p = mle.plan(comp, image=IMG, sif_dir="/s", run_dir="/r", data_dir="/d", allow_gpu=True)
        self.assertIn("--nv", p.argv)
        self.assertEqual(p.needs_owner_approval, ("gpu",))
        self.assertEqual(p.timeout_s, 86400.0)
        with self.assertRaises(c.BenchError):
            mle.plan(comp, image="mlebench-env:latest", sif_dir="/s", run_dir="/r", data_dir="/d")


class TestGrading(unittest.TestCase):
    def g(self, r, cid="synthetic-housing", **kw):
        return mle.grade_report(cid, json.dumps(r) if not isinstance(r, str) else r, **kw)

    def test_medals(self):
        self.assertEqual(self.g(report()).flags, ("medal_gold", "unreviewed"))
        o = self.g(report(score=0.85, gold_medal=False, silver_medal=True))
        self.assertEqual((o.terminal, o.flags), ("success", ("medal_silver", "unreviewed")))
        o = self.g(report(score=0.7, gold_medal=False, bronze_medal=True))       # threshold inclusive
        self.assertEqual(o.flags, ("medal_bronze", "unreviewed"))

    def test_no_medal(self):
        o = self.g(report(score=0.6, any_medal=False, gold_medal=False))
        self.assertEqual((o.terminal, o.flags), ("failure", ("above_median_no_medal",)))
        o = self.g(report(score=0.5, any_medal=False, gold_medal=False, above_median=False))   # median strict
        self.assertEqual(o.flags, ("below_median",))

    def test_lower_is_better(self):
        r = report(is_lower_better=True, gold_threshold=0.1, silver_threshold=0.2, bronze_threshold=0.3,
                   median_threshold=0.5, score=0.15, gold_medal=False, silver_medal=True)
        self.assertEqual(self.g(r).flags, ("medal_silver", "unreviewed"))
        r.update(score=0.95, any_medal=False, silver_medal=False, above_median=False)
        self.assertEqual(self.g(r).terminal, "failure")

    def test_score_none_and_submission_flags(self):
        r = report(score=None, any_medal=False, gold_medal=False, above_median=False, valid_submission=False)
        self.assertEqual(self.g(r).flags, ("invalid_submission",))
        r = report(submission_exists=False)
        self.assertEqual(self.g(r).flags, ("no_submission",))

    def test_inconsistent_report_is_failure(self):
        o = self.g(report(score=0.1))                       # claims gold with a below-median score
        self.assertEqual((o.terminal, o.flags), ("failure", ("report_inconsistent",)))

    def test_malformed_never_pass(self):
        bads = ["", "not json", "[]", json.dumps(report(score="0.95")), json.dumps(report(any_medal="yes")),
                json.dumps(report(gold_threshold=True)), json.dumps(report(score=float("nan"))),
                json.dumps({k: v for k, v in report().items() if k != "valid_submission"}), None]
        for i, b in enumerate(bads):
            with self.subTest(i=i):
                o = mle.grade_report("synthetic-housing", b)
                self.assertEqual(o.terminal, "failure")
        self.assertEqual(self.g(report(), cid="synthetic-other").terminal, "failure")

    def test_list_and_wrapped_reports(self):
        other = report(competition_id="synthetic-other")
        self.assertEqual(self.g([other, report()]).terminal, "success")
        self.assertEqual(self.g({"competition_reports": [report()]}).terminal, "success")
        self.assertEqual(self.g([report(), report()]).terminal, "failure")       # ambiguous

    def test_infra_and_timeout(self):
        self.assertEqual(self.g(report(), run=c.RunRecord(infra_error="gpu_unavailable")).terminal, "infra_error")
        o = self.g(report(), run=c.RunRecord(timed_out=True))
        self.assertEqual((o.terminal, o.flags), ("success", ("agent_wall_limit", "medal_gold", "unreviewed")))
        o = self.g(report(submission_exists=False), run=c.RunRecord(timed_out=True))
        self.assertEqual(o.terminal, "failure")


if __name__ == "__main__":
    unittest.main()
