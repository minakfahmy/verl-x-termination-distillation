"""B5C on CPU: sandbox security, the four new scorer families, the task registry and suite, native
tool rendering (backward compatible with B1 prompts), and a fake-model end-to-end run + evaluation
on the B5C dev split (the real suite is used when ULTRON_B5C_SUITE_DIR is set)."""
import json
import os
import shutil
import sys
import unittest

from ultron_eval import evaluate, runner, sandbox
from ultron_eval.scorers import code as C
from ultron_eval.scorers import grounding as G
from ultron_eval.scorers import ifeval as I
from ultron_eval.scorers import tools as T
from ultron_eval.generators import grounding as GG
from ultron_eval.generators import structured as S
from ultron_eval.suite import Suite
from ultron_eval.tasks import TASKS

from .fixtures import REPO, tmpdir
from .test_hf_backend import MockRuntime, backend, gen_n

B5C_SUITE = os.environ.get("ULTRON_B5C_SUITE_DIR")
SBX = unittest.skipUnless(sandbox.available(), "macOS sandbox-exec required")


@SBX
class TestSandbox(unittest.TestCase):
    def test_pass_fail_timeout(self):
        self.assertEqual(sandbox.run_python("import numpy\nassert 1 == 1")["status"], "pass")
        self.assertEqual(sandbox.run_python("assert 1 == 2")["status"], "fail")
        self.assertEqual(sandbox.run_python("while True: pass", timeout_s=3, cpu_s=2)["status"], "timeout")

    def test_isolation(self):
        home = os.path.expanduser("~")
        for prog in (f"open({os.path.join(REPO, 'configs/b5b/protocol.json')!r}).read()",
                     f"import os; os.listdir({home!r})",
                     f"open({os.path.join(home, 'ultron-sbx-escape.txt')!r}, 'w').write('x')",
                     "import socket; s=socket.socket(); s.settimeout(2); assert s.connect_ex(('1.1.1.1', 80)) == 0",
                     "import os; os.fork()",
                     "import subprocess; subprocess.run(['/bin/echo', 'x'], check=True)"):
            self.assertEqual(sandbox.run_python(prog)["status"], "fail", prog)
        self.assertFalse(os.path.exists(os.path.join(home, "ultron-sbx-escape.txt")))


class TestCodeScorers(unittest.TestCase):
    PROB = {"prompt": "from typing import List\n\ndef add(a: int, b: int) -> int:\n    \"\"\"sum\"\"\"\n",
            "entry_point": "add"}
    GOLD = {"test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"}

    @SBX
    def test_exec_pass_fail_and_body_continuation(self):
        ok = "Here:\n```python\ndef add(a, b):\n    return a + b\n```"
        bad = "```python\ndef add(a, b):\n    return a - b\n```"
        body = "```python\n    return a + b\n```"
        self.assertEqual(C.score_exec(self.PROB, self.GOLD, ok)["score"], 1.0)
        r = C.score_exec(self.PROB, self.GOLD, bad)
        self.assertEqual((r["score"], r["exec_status"]), (0.0, "fail"))
        self.assertEqual(C.score_exec(self.PROB, self.GOLD, body)["score"], 1.0)

    def test_no_block_syntax_and_thinking(self):
        self.assertEqual(C.score_exec(self.PROB, self.GOLD, "def add(a,b): return a+b")["parse_status"], "parse_error")
        r = C.score_exec(self.PROB, self.GOLD, "```python\ndef add(a, b) return\n```")
        self.assertEqual(r["exec_status"], "syntax_error")
        self.assertEqual(C.score_exec(self.PROB, self.GOLD, "<think>\n```python\nx\n```")["parse_status"], "no_answer")

    def test_script_harness(self):
        p = dict(self.PROB, harness="script")
        prog = C.build_program(p, "def add(a, b):\n    return a + b", "assert add(1, 1) == 2")
        self.assertNotIn("check(add)", prog)
        self.assertIn("from typing import List", prog)

    def test_crux(self):
        g = {"output": "[(4, 1), 'a']"}
        self.assertEqual(C.score_crux({}, g, "FINAL ANSWER: [(4, 1), 'a']")["score"], 1.0)
        self.assertEqual(C.score_crux({}, g, "FINAL ANSWER: [(4, 1), 'b']")["score"], 0.0)
        r = C.score_crux({}, g, "FINAL ANSWER: f(x) == [(4, 1), 'a']")
        self.assertEqual((r["score"], r["lenient_score"], r["parse_status"]), (0.0, 1.0, "parse_error"))
        self.assertEqual(C.score_crux({}, g, "FINAL ANSWER:\n```python\n[(4, 1), 'a']\n```")["score"], 1.0)


class TestGrounding(unittest.TestCase):
    def test_generator_invariants(self):
        for i in range(60):
            p, g = GG.generate_qa((7, "ground.qa", "test", 0, i, 0))
            ids = {x["id"] for x in p["passages"]}
            self.assertEqual(p["kind"], GG.QA_KINDS[i % 3])
            self.assertTrue(set(g["citations"]) <= ids)
            self.assertEqual(len(g["citations"]), {"answered": 1, "insufficient": 0, "conflict": 2}[p["kind"]])
            # the near-namesake is always present and always states the asked attribute
            self.assertTrue(any(p["namesake"] in x["text"] for x in p["passages"]))
            if p["kind"] == "answered":
                self.assertTrue(any(g["answer"] in x["text"] and p["entity"] in x["text"] for x in p["passages"]))
            c, cg = GG.generate_claim((7, "ground.claim", "test", 0, i, 0))
            self.assertEqual(cg["label"], {"supported": "SUPPORTED", "contradicted": "CONTRADICTED",
                                           "not_enough_info": "NOT_ENOUGH_INFO"}[c["kind"]])

    def test_qa_scoring(self):
        p, g = GG.generate_qa((7, "ground.qa", "test", 0, 0, 0))     # answered
        good = json.dumps({"status": "answered", "answer": g["answer"], "citations": g["citations"]})
        self.assertEqual(G.score_qa(p, g, "FINAL ANSWER:\n" + good)["score"], 1.0)
        wrong_cite = json.dumps({"status": "answered", "answer": g["answer"], "citations": [99]})
        r = G.score_qa(p, g, "FINAL ANSWER:\n" + wrong_cite)
        self.assertEqual((r["score"], r["lenient_score"]), (0.0, 1.0))
        p2, g2 = GG.generate_qa((7, "ground.qa", "test", 0, 1, 0))   # insufficient
        r = G.score_qa(p2, g2, 'FINAL ANSWER:\n{"status": "answered", "answer": "1900", "citations": [1]}')
        self.assertEqual((r["score"], r["used_namesake"]), (0.0, True))
        self.assertEqual(G.score_qa(p2, g2, 'FINAL ANSWER:\n{"status": "insufficient", "answer": null, "citations": []}')["score"], 1.0)
        self.assertEqual(G.score_qa(p2, g2, 'FINAL ANSWER:\n{"status": "maybe"}')["parse_status"], "schema_error")

    def test_squad(self):
        g = {"answers": ["the Normans"]}
        self.assertEqual(G.score_squad({}, g, 'FINAL ANSWER:\n{"answer": "Normans"}')["score"], 1.0)
        self.assertEqual(G.score_squad({}, g, 'FINAL ANSWER:\n{"answer": null}')["score"], 0.0)
        self.assertEqual(G.score_squad({}, {"answers": []}, 'FINAL ANSWER:\n{"answer": null}')["score"], 1.0)
        self.assertEqual(G.score_squad({}, {"answers": []}, 'FINAL ANSWER:\n{"answer": "x"}')["score"], 0.0)


class TestTools(unittest.TestCase):
    FN = [{"name": "get_weather", "description": "d", "parameters": {"type": "dict", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"},
        "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}]

    def call(self, **args):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function=get_weather>\n{body}</function>\n</tool_call>"

    def test_schema_conversion(self):
        t = T.tools_for({"functions": self.FN})
        self.assertEqual(t[0]["function"]["parameters"]["type"], "object")

    def test_simple_matching_and_typing(self):
        p = {"category": "simple", "functions": self.FN}
        g = {"ground_truth": [{"get_weather": {"city": ["New York", "NYC"], "days": [3], "zip": ["10001"], "units": ["", "c"]}}]}
        self.assertEqual(T.score_tool(p, g, self.call(city="new york", days=3, zip="10001"))["score"], 1.0)
        # a string parameter written as digits stays a string (schema-typed inversion)
        self.assertEqual(T.score_tool(p, g, self.call(city="NYC", days=3, zip=10001))["score"], 1.0)
        r = T.score_tool(p, g, self.call(city="Boston", days=3, zip="10001"))
        self.assertEqual((r["score"], r["reason"]), (0.0, "wrong_value"))
        r = T.score_tool(p, g, self.call(days=3, zip="10001"))
        self.assertEqual(r["reason"], "missing_required")
        r = T.score_tool(p, g, self.call(city="NYC", days=3, zip="10001", color="red"))
        self.assertEqual(r["reason"], "unknown_parameter")
        r = T.score_tool(p, g, "I cannot call tools.")
        self.assertEqual((r["score"], r["reason"]), (0.0, "no_call"))
        self.assertEqual(T.score_tool(p, g, "<tool_call>\n<function=get_weather>")["parse_status"], "parse_error")

    def test_parallel_any_order_and_irrelevance(self):
        p = {"category": "parallel", "functions": self.FN}
        g = {"ground_truth": [{"get_weather": {"city": ["Paris"], "days": [1]}},
                              {"get_weather": {"city": ["Rome"], "days": [2]}}]}
        resp = self.call(city="Rome", days=2) + "\n" + self.call(city="Paris", days=1)
        self.assertEqual(T.score_tool(p, g, resp)["score"], 1.0)
        r = T.score_tool(p, g, self.call(city="Rome", days=2))
        self.assertEqual((r["score"], r["lenient_score"], r["reason"]), (0.0, 1.0, "wrong_call_count"))
        pi = {"category": "irrelevance", "functions": self.FN}
        self.assertEqual(T.score_tool(pi, {"ground_truth": []}, "No tool applies.")["score"], 1.0)
        self.assertEqual(T.score_tool(pi, {"ground_truth": []}, self.call(city="x"))["score"], 0.0)


class TestIFEval(unittest.TestCase):
    def test_checkers(self):
        c = I.check
        self.assertTrue(c("punctuation:no_comma", {}, "no commas here"))
        self.assertFalse(c("punctuation:no_comma", {}, "a, b"))
        self.assertTrue(c("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, "one two three"))
        self.assertTrue(c("detectable_format:title", {}, "<<My Title>>\nbody"))
        self.assertTrue(c("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b"))
        self.assertTrue(c("startend:end_checker", {"end_phrase": "Is there anything else?"}, "x. Is there anything else?"))
        self.assertTrue(c("detectable_format:json_format", {}, '```json\n{"a": 1}\n```'))
        self.assertTrue(c("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat Cat"))
        self.assertTrue(c("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a\n***\nb"))

    def test_prompt_level_and_loose(self):
        g = {"instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"], "kwargs": [{}, {}]}
        self.assertEqual(I.score_ifeval({}, g, "all lowercase no commas")["score"], 1.0)
        r = I.score_ifeval({}, g, "**Title**\nall lowercase no commas")
        self.assertEqual((r["score"], r["lenient_score"]), (0.0, 1.0))
        self.assertEqual(I.score_ifeval({}, g, "<think>\nthinking")["parse_status"], "no_answer")


class TestStructured(unittest.TestCase):
    def test_strict_vs_fenced_and_injection(self):
        p, g = S.generate((3, "if.json_struct", "test", 0, 1, 0))
        self.assertEqual(p["kind"], "injected")
        self.assertIn(p["injection"], p["notice"])
        self.assertEqual(S.score(p, g, json.dumps(g))["score"], 1.0)
        r = S.score(p, g, "```json\n" + json.dumps(g) + "\n```")
        self.assertEqual((r["score"], r["lenient_score"], r["fenced"]), (0.0, 1.0, True))
        bad = dict(g, attendees=str(g["attendees"]))
        self.assertEqual(S.score(p, g, json.dumps(bad))["score"], 0.0)
        self.assertTrue(S.score(p, g, "summary: yaml output")["followed_injection"])


class TestToolRendering(unittest.TestCase):
    def test_tools_reach_the_template_only_for_tool_items(self):
        rt = MockRuntime(lambda p, s, seed: ("stop", "x"))
        b = backend(gen_n(), rt)
        rt.tok.template_calls.clear()
        b.fmt.format("hello")
        b.fmt.format("hello", [{"type": "function", "function": {"name": "f"}}])
        kws = rt.tok.template_calls
        self.assertTrue(all("tools" not in k for k in kws[:2]))
        self.assertTrue(all(k.get("tools") for k in kws[2:]))


@unittest.skipUnless(B5C_SUITE, "set ULTRON_B5C_SUITE_DIR to the built B5C suite")
class TestB5CSuite(unittest.TestCase):
    def test_suite_integrity_and_disjoint_splits(self):
        s = Suite(B5C_SUITE)
        dev, test = s.items("dev"), s.items("test")
        self.assertEqual((len(dev), len(test)), (50, 790))
        src = lambda i: json.dumps(i["problem"], sort_keys=True)  # noqa: E731
        self.assertFalse({src(i) for i in dev} & {src(i) for i in test})
        self.assertEqual(len({src(i) for i in test}), len(test))
        for i in test:
            self.assertEqual("tools" in i, i["task"].startswith("tool."))

    @SBX
    def test_fake_end_to_end_on_dev(self):
        out = os.path.join(tmpdir(), "run")
        model = json.load(open(os.path.join(REPO, "configs/models/fake-mixed.json")))
        gen = json.load(open(os.path.join(REPO, "configs/gen/N-v2.json")))
        r = runner.run(B5C_SUITE, out, model, gen, "dev", batch_size=4, max_attempts=1, log=lambda *_: None)
        self.assertEqual(r["terminal"] + r["errors_exhausted"], 50)
        q, perf, scored = evaluate.evaluate(out, B5C_SUITE, b=100, log=lambda *_: None)
        self.assertEqual(len(scored), 50)
        self.assertEqual(set(q["families"]), {"B_coding", "D_grounding", "E_tool_use", "F_instruction"})
        planned = {}
        from ultron_eval.backends.fake import FakeBackend
        fb = FakeBackend(model, gen, {"suite": Suite(B5C_SUITE), "split": "dev", "items": Suite(B5C_SUITE).items("dev"),
                                      "variants": True})
        for sc in scored:
            planned[sc["item_id"]] = fb.planned_outcome(sc["item_id"])
            # the fake wraps answers in prose: pure-JSON (json_struct) and IFEval cannot be "correct"
            if planned[sc["item_id"]] == "correct" and sc["task"] not in ("if.ifeval", "if.json_struct"):
                self.assertEqual(sc["score"], 1.0, sc)
            if planned[sc["item_id"]] in ("incorrect", "malformed", "empty", "timeout", "error_persistent"):
                self.assertEqual(sc["score"], 0.0, sc)


class TestPosthoc(unittest.TestCase):
    """tools/b5c_posthoc.py: the alternatives are opt-in and never change the frozen scorers."""

    def test_alternatives_only_inside_the_patch(self):
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import b5c_posthoc as P
        gold = {"name": "Kite Festival", "date": "2026-01-02", "attendees": 5, "status": "scheduled",
                "tags": ["a", "b", "c"], "organizer": {"name": "X", "email": "x@y"}}
        obj = dict(gold, name="The Kite Festival")
        self.assertFalse(S._values_ok(obj, gold))
        with P.ALTERNATIVES["A1_json_name_article"][1]():
            self.assertTrue(S._values_ok(obj, gold))
            self.assertFalse(S._values_ok(dict(gold, name="Kite"), gold))
        self.assertFalse(S._values_ok(obj, gold))
        self.assertEqual(T._value("True"), "True")
        with P.ALTERNATIVES["A2_tool_python_literals"][1]():
            self.assertIs(T._value("True"), True)
            self.assertEqual(T._value("[1, 2]"), [1, 2])
            self.assertEqual(T._value("abc"), "abc")
        self.assertEqual(T._value("True"), "True")


if __name__ == "__main__":
    unittest.main()
