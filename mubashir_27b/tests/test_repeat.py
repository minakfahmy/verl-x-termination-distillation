"""B5A repeatability analysis on real runner records (HF backend + mock runtime, CPU only):
exact repeats, batch-size and budget comparisons, simulated nondeterminism, answer and
correctness disagreements, interrupted / resumed (rebatched) runs, OOMs and refusals."""
import json
import os
import unittest
from unittest import mock

from ultron_eval import repeat
from ultron_eval.evaluate import evaluate
from ultron_eval.repeat import RepeatError, analyse, parsed_answer
from ultron_eval.store import read_records, seal

from .fixtures import mini_suite, tmpdir
from .test_hf_backend import FakeOOM, MockRuntime, gen_n, gen_t, go, gold_script


def scripted(perturb=None, wrong=(), long=()):
    """Gold-answering mock model. perturb: item_id -> alternative prose (a near-tie paraphrase:
    tokens differ, answer identical). wrong: items answered with a well-formed wrong answer.
    long: items that never stop (cut by max_new_tokens)."""
    base, _ = gold_script(mini_suite())
    by_prompt = {}
    from ultron_eval.suite import Suite
    s = Suite(mini_suite())
    for it in s.items("dev", s.tasks, True):
        by_prompt[it["prompt"].strip()] = it["item_id"]

    def script(prompt, settings, seed):
        kind, text = base(prompt, settings, seed)
        iid = by_prompt[prompt]
        if iid in long:
            return "length", "Case analysis continues"
        if iid in wrong:
            text = "FINAL ANSWER:\npickup(Z)" if "blocksworld" in iid else 'FINAL ANSWER:\n{"x": "y"}'
        return kind, (perturb or {}).get(iid, "Analysis A.\n") + text
    return script


def run_and_eval(gen=None, script=None, evaluate_run=True, rt=None, **kw):
    out = os.path.join(tmpdir(), "run")
    go(out, gen=gen, rt_factory=rt or (lambda: MockRuntime(script or scripted())), **kw)
    if evaluate_run:
        with mock.patch("sys.stdout"):
            evaluate(out, mini_suite())
    return out


class TestParsedAnswer(unittest.TestCase):
    def test_normalised_json_and_plans(self):
        a, s = parsed_answer("logic.knights", 'FINAL ANSWER:\n{"Ann": "Knight",  "Bo": "knave"}')
        b, _ = parsed_answer("logic.knights", 'x\nFINAL ANSWER:\n{"ann":"knight","bo":"knave"}')
        self.assertEqual((a, s), (b, "ok"))
        p, s = parsed_answer("planning.blocksworld", "FINAL ANSWER:\nunstack(A,B)\nputdown(A)")
        self.assertEqual(s, "ok")
        self.assertEqual(parsed_answer("logic.zebra", "no marker here"), (None, "no_marker"))


class TestRepeatability(unittest.TestCase):
    def test_exact_same_config_repeat(self):
        a, b = run_and_eval(), run_and_eval()
        r = analyse(a, b)
        self.assertEqual(r["kind"], "same-config")
        self.assertTrue(r["exact_repeat"])
        n = r["items"]["total"]
        for level in ("token_identical", "text_identical", "parsed_answer", "correctness"):
            self.assertEqual((r["agreement"][level]["agree"], r["agreement"][level]["n"]), (n, n), level)
        self.assertEqual(r["token_mismatches"], [])
        self.assertGreater(r["runtime"]["paired"]["same_work_batches"], 0)

    def test_simulated_nondeterminism_is_detected_but_answers_agree(self):
        a = run_and_eval()
        victim = sorted(json.loads(l)["item_id"] for l in open(os.path.join(a, "generations", "shard-00-of-01.jsonl")))[3]
        b = run_and_eval(script=scripted(perturb={victim: "Analysis B.\n"}))
        r = analyse(a, b)
        self.assertFalse(r["exact_repeat"])
        self.assertEqual(r["token_mismatches"], [victim])
        row = next(x for x in r["per_item"] if x["item_id"] == victim)
        self.assertEqual(row["first_divergence"], len("Analysis "))   # char-level mock tokenizer
        self.assertTrue(row["answer_agree"] and row["correctness_agree"])
        self.assertFalse(row["text_identical"])
        self.assertEqual(r["answer_disagreements"], [])

    def test_answer_and_correctness_disagreements_are_listed(self):
        a = run_and_eval()
        ids = sorted(json.loads(l)["item_id"] for l in open(os.path.join(a, "generations", "shard-00-of-01.jsonl")))
        victim = next(i for i in ids if "knights" in i)
        r = analyse(a, run_and_eval(script=scripted(wrong=(victim,))))
        self.assertEqual(r["answer_disagreements"], [victim])
        self.assertEqual(r["correctness_disagreements"], [victim])
        self.assertEqual(r["agreement"]["correctness"]["agree"], r["items"]["total"] - 1)

    def test_batch_size_comparison(self):
        r = analyse(run_and_eval(batch_size=1), run_and_eval(batch_size=4))
        self.assertEqual(r["kind"], "batch-size")
        self.assertTrue(r["exact_repeat"])        # the mock is batch-invariant; real GPUs are not (B4)

    def test_budget_comparison_censors_items_cut_by_the_smaller_budget(self):
        a0 = run_and_eval(evaluate_run=False)
        ids = sorted(json.loads(l)["item_id"] for l in open(os.path.join(a0, "generations", "shard-00-of-01.jsonl")))
        long_item = ids[0]
        script = scripted(long=(long_item,))
        a = run_and_eval(gen=gen_n(max_new_tokens=2048), script=script)
        b = run_and_eval(gen=gen_n(max_new_tokens=4096, version=2), script=script)
        r = analyse(a, b)
        self.assertEqual(r["kind"], "budget")
        self.assertEqual(r["common_token_budget"], 2048)
        self.assertEqual(r["items"]["censored"], [long_item])
        row = next(x for x in r["per_item"] if x["item_id"] == long_item)
        self.assertTrue(row["token_identical"])                 # first 2048 tokens: same computation
        self.assertIsNone(row["answer_agree"])                  # answers are not comparable
        self.assertTrue(r["exact_repeat"])

    def test_resumed_run_with_partial_batch_is_flagged_rebatched(self):
        a = run_and_eval(evaluate_run=False)
        b = run_and_eval(evaluate_run=False)
        shard = os.path.join(b, "generations", "shard-00-of-01.jsonl")
        lines = open(shard).read().splitlines(True)
        # 30 items at bs=4: batches of 4 and a final batch of 2. Losing the last 3 records loses
        # the whole final batch (resent intact: nominal) and 1 member of the batch before it
        # (resent alone: a different batch shape, i.e. different numerics on a GPU).
        with open(shard, "w") as f:
            f.writelines(lines[:-3])
        split_member = json.loads(lines[-3])["item_id"]
        go(b, rt_factory=lambda: MockRuntime(scripted()))
        r = analyse(a, b)
        self.assertEqual(r["items"]["rebatched"], [split_member])
        self.assertEqual(r["items"]["nominal_batch"], r["items"]["comparable"] - 1)
        self.assertTrue(r["exact_repeat"])          # verdict uses nominally batched items only

    def test_interrupted_whole_batch_resumes_in_its_nominal_batch(self):
        a = run_and_eval(evaluate_run=False)
        rt = MockRuntime(scripted(), fail=lambda n: KeyboardInterrupt() if n == 3 else None)
        b = os.path.join(tmpdir(), "run")
        s = go(b, rt_factory=lambda: rt)
        self.assertEqual(s["status"], "interrupted")
        go(b, rt_factory=lambda: MockRuntime(scripted()))
        r = analyse(a, b)
        self.assertEqual(r["items"]["rebatched"], [])
        self.assertTrue(r["exact_repeat"])

    def test_oom_without_retry_leaves_items_not_comparable(self):
        a = run_and_eval(evaluate_run=False)
        rt = MockRuntime(scripted(), fail=lambda n: FakeOOM("CUDA out of memory") if n == 2 else None)
        b = run_and_eval(evaluate_run=False, rt=lambda: rt, max_attempts=1)
        r = analyse(a, b)
        self.assertEqual(len(r["items"]["not_comparable"]), 4)
        self.assertTrue(all("missing terminal record in B" == v for v in r["items"]["not_comparable"].values()))

    def test_oom_retry_is_attempt_two_and_rebatched(self):
        a = run_and_eval(evaluate_run=False)
        rt = MockRuntime(scripted(), fail=lambda n: FakeOOM("CUDA out of memory") if n == 2 else None)
        b = run_and_eval(evaluate_run=False, rt=lambda: rt, max_attempts=2)
        r = analyse(a, b)
        self.assertEqual(len(r["items"]["rebatched"]), 4)

    def test_sampled_same_config_repeat(self):
        a = run_and_eval(gen=gen_t(), batch_size=1, evaluate_run=False)
        b = run_and_eval(gen=gen_t(), batch_size=1, evaluate_run=False)
        r = analyse(a, b)
        self.assertEqual((r["kind"], r["sampled"], r["exact_repeat"]), ("same-config", True, True))
        self.assertIsNone(r["agreement"]["correctness"]["rate"])     # not evaluated: reported as such


class TestRefusals(unittest.TestCase):
    def test_different_arms_models_or_code_are_refused(self):
        a = run_and_eval(evaluate_run=False)
        with self.assertRaisesRegex(RepeatError, "samples"):
            analyse(a, run_and_eval(gen=gen_t(), batch_size=1, evaluate_run=False))
        b = run_and_eval(evaluate_run=False)
        spec_path = os.path.join(b, "run.json")
        stored = json.load(open(spec_path))
        stored["spec"]["code"]["generation_code_sha256"] = "0" * 64
        json.dump(stored, open(spec_path, "w"))
        with self.assertRaisesRegex(RepeatError, "generation code"):
            analyse(a, b)
        self.assertEqual(analyse(a, b, allow_code_change=True)["kind"], "same-config")
        stored["spec"]["generation"]["seed"] = 1
        json.dump(stored, open(spec_path, "w"))
        with self.assertRaisesRegex(RepeatError, "generation.seed"):
            analyse(a, b, allow_code_change=True)

    def test_sampled_runs_with_different_batch_sizes_are_refused(self):
        a = run_and_eval(gen=gen_t(), batch_size=1, evaluate_run=False)
        b = run_and_eval(gen=gen_t(), batch_size=1, evaluate_run=False)
        stored = json.load(open(os.path.join(b, "run.json")))
        stored["spec"]["execution"]["batch_size"] = 4
        json.dump(stored, open(os.path.join(b, "run.json"), "w"))
        with self.assertRaisesRegex(RepeatError, "random"):
            analyse(a, b)

    def test_prompt_token_mismatch_is_fatal(self):
        a, b = run_and_eval(evaluate_run=False), run_and_eval(evaluate_run=False)
        shard = os.path.join(b, "generations", "shard-00-of-01.jsonl")
        recs, _ = read_records(shard)
        recs[0]["backend_meta"]["prompt_ids_sha256"] = "f" * 64
        with open(shard, "w") as f:
            f.writelines(json.dumps(seal({k: v for k, v in r.items() if k != "crc"})) + "\n" for r in recs)
        with self.assertRaisesRegex(RepeatError, "different prompt tokens"):
            analyse(a, b)

    def test_torn_shard_is_refused_until_resumed(self):
        a, b = run_and_eval(evaluate_run=False), run_and_eval(evaluate_run=False)
        with open(os.path.join(b, "generations", "shard-00-of-01.jsonl"), "a") as f:
            f.write('{"partial": ')
        with self.assertRaisesRegex(RepeatError, "torn"):
            analyse(a, b)

    def test_cli(self):
        a, b = run_and_eval(evaluate_run=False), run_and_eval(evaluate_run=False)
        out = os.path.join(tmpdir(), "rep.json")
        with mock.patch("sys.stdout"):
            self.assertEqual(repeat.main([a, b, "--out", out]), 0)
            with mock.patch("sys.stderr"):
                self.assertEqual(repeat.main([a, os.path.join(tmpdir(), "nothing")]), 2)
        self.assertEqual(json.load(open(out))["format"], "ultron-repeat-1")
        with mock.patch("sys.stdout"), self.assertRaises(FileExistsError):
            repeat.main([a, b, "--out", out])


if __name__ == "__main__":
    unittest.main()
