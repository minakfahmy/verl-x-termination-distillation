"""Scoring integration, report semantics, reproducibility and paired comparison."""
import json
import os
import unittest
from unittest import mock

from ultron_eval.backends import Generation
from ultron_eval.backends.fake import FakeBackend
from ultron_eval.compare import CompareError, compare
from ultron_eval.evaluate import CATEGORIES, EvalError, evaluate
from ultron_eval.runner import run
from ultron_eval.stats import wilson
from ultron_eval.suite import Suite, SuiteError

from .fixtures import ALL_OUTCOMES_MODEL, load_cfg, mini_suite, tmpdir

QUIET = {"log": lambda *_: None}
B = 200   # bootstrap resamples in tests (reports use 10,000)
APPROVAL = "unit-test fixture (synthetic mini suite)"


def run_and_eval(model, split="dev", gen="N", suite=None, out=None, **kw):
    out = out or os.path.join(tmpdir(), "run")
    approval = APPROVAL if split == "test" else None
    run(suite or mini_suite(), out, model, load_cfg("gen", gen), split, batch_size=4,
        heldout_approval=approval, **kw, **QUIET)
    q, perf, scored = evaluate(out, suite or mini_suite(), b=B, **QUIET)
    return out, q, perf, {r["item_id"]: r for r in scored}


def planner(model, split):
    s = Suite(mini_suite())
    items = s.items(split)
    return FakeBackend(model, load_cfg("gen", "N"),
                       {"suite": s, "split": split, "items": items, "variants": True}), items


class TestScoringIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.q, cls.perf, cls.scored = run_and_eval(ALL_OUTCOMES_MODEL, split="test")
        cls.fake, cls.items = planner(ALL_OUTCOMES_MODEL, "test")

    def test_every_outcome_is_exercised(self):
        seen = {self.fake.planned_outcome(i["item_id"]) for i in self.items}
        self.assertEqual(len(seen), 10, seen)

    def test_each_item_scores_as_its_planned_outcome(self):
        expected = {
            "correct": "correct", "error_transient": "correct", "incorrect": "wrong_answer",
            "malformed": "invalid:parse_error", "no_marker": "invalid:no_marker",
            "thinking_unclosed": "invalid:no_answer", "empty": "invalid:no_answer",
            "timeout": "timeout", "error_persistent": "error",
        }
        for item in self.items:
            planned = self.fake.planned_outcome(item["item_id"])
            r = self.scored[item["item_id"]]
            if planned == "truncated":
                self.assertEqual(r["finish_reason"], "length")
                self.assertNotEqual(r["category"], "correct", item["item_id"])
            else:
                self.assertEqual(r["category"], expected[planned], (item["item_id"], planned))
            self.assertEqual(r["score"], 1.0 if r["category"] == "correct" else 0.0)
            if planned == "no_marker":
                self.assertEqual(r["lenient_score"], 1.0)      # diagnostic only
            if planned == "error_transient":
                self.assertEqual(r["attempts"], 2)
            if planned == "error_persistent":
                self.assertEqual(r["attempts"], 3)

    def test_categories_partition_the_planned_items(self):
        for t, b in self.q["tasks"].items():
            self.assertEqual(sum(b["failure_breakdown"].values()), b["n"], t)
            self.assertEqual(set(b["failure_breakdown"]), set(CATEGORIES))
            self.assertEqual(b["accuracy"]["n"], b["n"])

    def test_primary_metrics_use_canonical_items_only(self):
        n_canon = {t: len([i for i in self.items if i["task"] == t and i["variant"] == 0])
                   for t in self.q["tasks"]}
        self.assertEqual({t: b["n"] for t, b in self.q["tasks"].items()}, n_canon)
        for t in ("logic.zebra", "logic.knights"):
            c = self.q["consistency"][t]
            self.assertEqual(c["groups"], n_canon[t])
            self.assertEqual(c["renderings_per_group"], [3])

    def test_errors_make_the_report_incomplete_and_count_as_failures(self):
        self.assertEqual(self.q["status"], "incomplete")
        self.assertTrue(any(c.startswith("INCOMPLETE") for c in self.q["caveats"]))
        self.assertGreater(self.q["completeness"]["error"], 0)

    def test_no_cross_family_composite(self):
        self.assertFalse(self.q["overall"]["reported"])
        self.assertEqual(set(self.q["families"]), {"A_reasoning", "C_planning"})

    def test_provenance_fields(self):
        p = self.q["provenance"]
        for path in [("model", "model_id"), ("model", "revision"), ("suite", "sha256"),
                     ("suite", "item_set_sha256"), ("prompt", "task_prompt_versions"),
                     ("generation", "max_new_tokens"), ("evaluator", "version"),
                     ("evaluator", "code_sha256")]:
            self.assertIsNotNone(p[path[0]][path[1]], path)
        s = p["sessions"][0]
        for k in ("start", "end", "host", "python", "git", "hardware", "generation_code_sha256"):
            self.assertIn(k, s)
        self.assertEqual(p["heldout_approval"], APPROVAL)

    def test_perf_is_separate_and_marked_synthetic(self):
        self.assertTrue(self.perf["synthetic"])
        self.assertNotIn("output_tokens_per_s", json.dumps(self.q))
        with open(os.path.join(self.out, "eval", "report.md")) as f:
            md = f.read()
        self.assertIn("SYNTHETIC", md)
        self.assertIn("No cross-family overall score", md)


class TestReportSemantics(unittest.TestCase):
    def test_oracle70_is_recovered_exactly_and_within_ci(self):
        model = load_cfg("models", "fake-oracle70")
        _, q, _, scored = run_and_eval(model, split="test")
        fake, items = planner(model, "test")
        for t, b in q["tasks"].items():
            canon = [i for i in items if i["task"] == t and i["variant"] == 0]
            k = sum(1 for i in canon if fake.planned_outcome(i["item_id"]) == "correct")
            self.assertEqual(b["accuracy"]["k"], k, t)
            lo, hi = b["accuracy"]["ci95"]
            self.assertTrue(lo <= 0.7 <= hi, (t, b["accuracy"]))
        self.assertEqual(q["status"], "complete")

    def test_fake_mix_frequencies(self):
        fake, _ = planner(load_cfg("models", "fake-oracle70"), "dev")
        n = 4000
        k = sum(1 for i in range(n) if fake.planned_outcome(f"probe/{i}") == "correct")
        lo, hi = wilson(k, n)
        self.assertTrue(lo <= 0.7 <= hi, k / n)

    def test_missing_items_stay_in_the_denominator(self):
        out = os.path.join(tmpdir(), "run")
        model = load_cfg("models", "fake-oracle70")
        run(mini_suite(), out, model, load_cfg("gen", "N"), "dev", batch_size=4, shards=2,
            shard=0, **QUIET)
        q, _, scored = evaluate(out, mini_suite(), b=B, **QUIET)
        self.assertEqual(q["status"], "incomplete")
        self.assertEqual(q["completeness"]["missing"], 15)
        self.assertEqual(len(scored), 30)
        for b in q["tasks"].values():
            self.assertEqual(b["accuracy"]["n"], b["n"])
            self.assertLessEqual(b["accuracy"]["rate"], 0.5 + 1e-9 + b["missing_rate"]["rate"])

    def test_wall_clock_timeout_never_scores_even_with_a_full_answer(self):
        real = FakeBackend.generate

        def timeout_with_full_answer(self, reqs):
            return [Generation(g.item_id, "timeout", self._correct(self.items[g.item_id]))
                    for g in real(self, reqs)]
        with mock.patch.object(FakeBackend, "generate", timeout_with_full_answer):
            _, q, _, scored = run_and_eval(load_cfg("models", "fake-oracle70"))
        self.assertTrue(all(r["category"] == "timeout" and r["score"] == 0.0 for r in scored.values()))
        self.assertTrue(all(b["timeout_rate"]["rate"] == 1.0 for b in q["tasks"].values()))

    def test_thinking_arm_strips_reasoning(self):
        model = dict(load_cfg("models", "fake-oracle70"), fake={"seed": 1, "mix": {"correct": 1}})
        out, q, _, scored = run_and_eval(model, gen="T")
        recs = [json.loads(l) for l in open(os.path.join(out, "generations", "shard-00-of-01.jsonl"))]
        self.assertTrue(all(r["response"].startswith("<think>") for r in recs))
        self.assertTrue(all(r["score"] == 1.0 for r in scored.values()))


class TestReproducibilityAndIntegrity(unittest.TestCase):
    def test_two_independent_runs_are_identical(self):
        a, qa, _, _ = run_and_eval(ALL_OUTCOMES_MODEL)
        b, qb, _, _ = run_and_eval(ALL_OUTCOMES_MODEL)
        sa = open(os.path.join(a, "eval", "scores.jsonl"), "rb").read()
        sb = open(os.path.join(b, "eval", "scores.jsonl"), "rb").read()
        self.assertEqual(sa, sb)
        strip = lambda q: {k: v for k, v in q.items() if k != "provenance"}
        self.assertEqual(strip(qa), strip(qb))
        self.assertEqual(qa["provenance"]["config_hash"], qb["provenance"]["config_hash"])

    def test_reevaluation_is_idempotent(self):
        out, q1, _, _ = run_and_eval(ALL_OUTCOMES_MODEL)
        s1 = open(os.path.join(out, "eval", "scores.jsonl"), "rb").read()
        q2, _, scored = evaluate(out, mini_suite(), b=B, **QUIET)
        self.assertEqual(open(os.path.join(out, "eval", "scores.jsonl"), "rb").read(), s1)
        self.assertEqual(len(scored), 30)
        self.assertEqual(q1["tasks"], q2["tasks"])

    def test_evaluate_rejects_other_suite_and_edited_spec(self):
        out, _, _, _ = run_and_eval(ALL_OUTCOMES_MODEL)
        with self.assertRaisesRegex(SuiteError, "dataset mismatch"):
            evaluate(out, mini_suite(2), b=B, **QUIET)
        path = os.path.join(out, "run.json")
        with open(path) as f:
            r = json.load(f)
        r["spec"]["generation"]["max_new_tokens"] = 1
        with open(path, "w") as f:
            json.dump(r, f)
        with self.assertRaisesRegex(EvalError, "modified"):
            evaluate(out, mini_suite(), b=B, **QUIET)

    def test_torn_tail_is_ignored_with_warning(self):
        out, q1, _, _ = run_and_eval(load_cfg("models", "fake-oracle70"))
        with open(os.path.join(out, "generations", "shard-00-of-01.jsonl"), "ab") as f:
            f.write(b'{"item_id": "logic.zeb')
        logs = []
        q2, _, _ = evaluate(out, mini_suite(), b=B, log=logs.append)
        self.assertTrue(any("incomplete line" in m for m in logs))
        self.assertEqual(q1["tasks"], q2["tasks"])


class TestCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, *_ = run_and_eval(load_cfg("models", "fake-oracle70"))
        cls.b, *_ = run_and_eval(dict(load_cfg("models", "fake-oracle70"),
                                      fake={"seed": 71, "mix": {"correct": 0.9, "incorrect": 0.1}}))

    def test_self_comparison_is_null(self):
        c = compare(self.a, self.a, b=B)
        for t in c["tasks"].values():
            self.assertEqual((t["delta"], t["mcnemar_p"], t["delta_ci95"]), (0.0, 1.0, [0.0, 0.0]))
            self.assertEqual(t["identical_response_rate"], 1.0)
        self.assertEqual(c["differences"], [])

    def test_paired_comparison(self):
        c = compare(self.a, self.b, b=B)
        self.assertIn("model.fake.seed", c["differences"])
        for t in c["tasks"].values():
            self.assertAlmostEqual(t["delta"], t["accuracy_b"] - t["accuracy_a"])
            self.assertGreaterEqual(t["mcnemar_p_holm"], t["mcnemar_p"])
            self.assertLess(t["identical_response_rate"], 1.0)
            self.assertLessEqual(t["a_only_correct"] + t["b_only_correct"], t["n"])
        for f in c["families"].values():
            lo, hi = f["delta_ci95"]
            self.assertTrue(lo <= f["delta"] <= hi)

    def test_refuses_incomparable_runs(self):
        other, *_ = run_and_eval(load_cfg("models", "fake-oracle70"), suite=mini_suite(2))
        with self.assertRaisesRegex(CompareError, "suite.sha256"):
            compare(self.a, other, b=B)
        nov = os.path.join(tmpdir(), "nov")
        run(mini_suite(), nov, load_cfg("models", "fake-oracle70"), load_cfg("gen", "N"), "dev",
            variants=False, **QUIET)
        evaluate(nov, mini_suite(), b=B, **QUIET)
        with self.assertRaisesRegex(CompareError, "item_set_sha256"):
            compare(self.a, nov, b=B)

    def test_refuses_incomplete_unless_allowed(self):
        inc, *_ = run_and_eval(ALL_OUTCOMES_MODEL)
        with self.assertRaisesRegex(CompareError, "incomplete"):
            compare(self.a, inc, b=B)
        self.assertIn("tasks", compare(self.a, inc, allow_incomplete=True, b=B))

    def test_unevaluated_run(self):
        raw = os.path.join(tmpdir(), "raw")
        run(mini_suite(), raw, load_cfg("models", "fake-oracle70"), load_cfg("gen", "N"), "dev", **QUIET)
        with self.assertRaisesRegex(CompareError, "not been evaluated"):
            compare(self.a, raw, b=B)


if __name__ == "__main__":
    unittest.main()
