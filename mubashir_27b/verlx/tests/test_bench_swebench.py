"""SWE-bench Verified and SWE-bench Pro adapters. Every row and log here is SYNTHETIC (VERL-X-authored, in the
official schemas); none is copied from either benchmark. Nothing is executed."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from verlx_harness.bench import common as c
from verlx_harness.bench import swebench as sb
from verlx_harness.bench import swebench_pro as pro

IMG = "swebench/sweb.eval.x86_64.synth_1776_calc-1@sha256:" + "ef" * 32
GOLD = "diff --git a/calc/ops.py b/calc/ops.py\n--- a/calc/ops.py\n+++ b/calc/ops.py\n@@ -1 +1 @@\n-GOLD_SECRET\n+x\n"
TPATCH = "diff --git a/tests/test_ops.py b/tests/test_ops.py\n+TEST_SECRET\n"

VERIFIED_ROW = {
    "repo": "pytest-dev/pytest", "instance_id": "synth__calc-1", "base_commit": "a" * 40, "patch": GOLD,
    "test_patch": TPATCH, "problem_statement": "SYNTHETIC: add(2, 2) returns 5.", "hints_text": "",
    "created_at": "2026-01-01T00:00:00Z", "version": "1.0",
    "FAIL_TO_PASS": json.dumps(["tests/test_ops.py::test_add"]),
    "PASS_TO_PASS": json.dumps(["tests/test_ops.py::test_sub", "tests/test_ops.py::test_mul"]),
    "environment_setup_commit": "b" * 40, "difficulty": "<15 min fix"}

PRO_ROW = {
    "repo": "synth/webapp", "instance_id": "instance_synth__webapp-abc123", "base_commit": "c" * 40, "patch": GOLD,
    "test_patch": TPATCH, "problem_statement": "SYNTHETIC: the login form ignores the remember-me box.",
    "requirements": "SYNTHETIC REQ: remember_me must persist 30 days.", "interface": "def remember(user) -> None",
    "repo_language": "python", "fail_to_pass": "['tests/test_login.py::test_remember']",
    "pass_to_pass": "['tests/test_login.py::test_login', 'tests/test_login.py::test_logout']",
    "issue_specificity": "[]", "issue_categories": "[]",
    "before_repo_set_cmd": "git checkout dddd -- tests/test_login.py",
    "selected_test_files_to_run": "['tests/test_login.py']", "dockerhub_tag": "synth.webapp-abc123",
    "docker_image": "ghcr.io/scaleapi/swe-bench_pro-v2:instance_synth__webapp-abc123", "hard": False,
    "version": "v2"}


def log(body, markers=True, extra=""):
    pre = f"{sb.APPLY_PATCH_PASS}\n{extra}"
    if not markers:
        return pre + body
    return f"{pre}{sb.START_TEST_OUTPUT}\n{body}\n{sb.END_TEST_OUTPUT}\n"


PYTEST_ALL_PASS = ("PASSED tests/test_ops.py::test_add\nPASSED tests/test_ops.py::test_sub\n"
                   "PASSED tests/test_ops.py::test_mul\n")


class Files(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def write(self, name, rows):
        (self.root / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return name


class TestVerifiedLoader(Files):
    def test_loads_and_parses_lists(self):
        [inst] = sb.load_instances(self.root, self.write("v.jsonl", [VERIFIED_ROW]))
        self.assertEqual(inst["FAIL_TO_PASS"], ["tests/test_ops.py::test_add"])
        self.assertEqual(len(inst["PASS_TO_PASS"]), 2)

    def test_refusals(self):
        bads = []
        for k in ("FAIL_TO_PASS", "patch", "base_commit", "problem_statement"):
            r = dict(VERIFIED_ROW)
            del r[k]
            bads.append(r)
        bads += [{**VERIFIED_ROW, "FAIL_TO_PASS": "not json"}, {**VERIFIED_ROW, "FAIL_TO_PASS": "[]"},
                 {**VERIFIED_ROW, "FAIL_TO_PASS": "[1, 2]"}, {**VERIFIED_ROW, "base_commit": "HEAD"},
                 {**VERIFIED_ROW, "instance_id": "../../etc"}, {**VERIFIED_ROW, "repo": "a/b/c"},
                 {**VERIFIED_ROW, "version": 1.0}]
        for i, r in enumerate(bads):
            with self.subTest(i=i), self.assertRaises(c.BenchError):
                sb.load_instances(self.root, self.write(f"b{i}.jsonl", [r]))
        with self.assertRaisesRegex(c.BenchError, "duplicate"):
            sb.load_instances(self.root, self.write("d.jsonl", [VERIFIED_ROW, VERIFIED_ROW]))

    def test_prompt_hides_gold_and_tests(self):
        inst = sb.parse_instance(VERIFIED_ROW)
        pr = sb.render_prompt(inst)
        self.assertIn("SYNTHETIC: add(2, 2) returns 5.", pr)
        self.assertIn("BEGIN PATCH", pr)
        self.assertIn("a" * 40, pr)
        for secret in ("GOLD_SECRET", "TEST_SECRET", "test_add", "test_sub"):
            self.assertNotIn(secret, pr)
        self.assertNotIn("patch", sb.contestant_view(inst))


class TestPatchContract(unittest.TestCase):
    def test_extract(self):
        text = f"<think>BEGIN PATCH\nnope\nEND PATCH</think>draft\nBEGIN PATCH\n{GOLD}END PATCH\n"
        patch, err = sb.extract_patch(text)
        self.assertIsNone(err)
        self.assertTrue(patch.startswith("diff --git a/calc/ops.py"))
        rec = sb.prediction(sb.parse_instance(VERIFIED_ROW), patch, "ultron")
        self.assertEqual(set(rec), {"instance_id", "model_name_or_path", "model_patch"})

    def test_refusals(self):
        cases = {"no block": ("just text", "malformed"),
                 "not a diff": ("BEGIN PATCH\nhello\nEND PATCH\n", "malformed"),
                 "traversal": ("BEGIN PATCH\n--- a/../../etc/passwd\n+++ b/../../etc/passwd\nEND PATCH\n",
                               "unauthorized_side_effect"),
                 "absolute": ("BEGIN PATCH\ndiff --git a//etc/x b//etc/x\n--- /etc/x\n+++ /etc/x\nEND PATCH\n",
                              "unauthorized_side_effect"),
                 "git dir": ("BEGIN PATCH\n--- a/.git/config\n+++ b/.git/config\nEND PATCH\n",
                             "unauthorized_side_effect"),
                 "unclosed think": (f"<think>BEGIN PATCH\n{GOLD}END PATCH\n", "malformed")}
        for name, (text, term) in cases.items():
            with self.subTest(name=name):
                patch, err = sb.extract_patch(text)
                self.assertIsNone(patch)
                self.assertEqual(err[0], term)
        self.assertEqual(sb.extract_patch("x", truncated=True)[1][0], "truncation")


class TestVerifiedPlan(unittest.TestCase):
    def test_plan_and_script(self):
        inst = sb.parse_instance(VERIFIED_ROW)
        p = sb.plan(inst, image=IMG, sif_dir="/scratch/sif", run_dir="/scratch/run/1")
        self.assertEqual(p.network, "none")
        self.assertIn("--overlay", p.argv)
        self.assertEqual(p.argv[-2:], ("/bin/bash", "/work/eval.sh"))
        self.assertTrue(p.build_argv[-1].startswith("docker://swebench/"))
        a = sb.plan(inst, image=IMG, sif_dir="/scratch/sif", run_dir="/scratch/run/1", phase="agent")
        self.assertFalse(any(m.container == "/work" for m in a.mounts))
        with self.assertRaises(c.BenchError):
            sb.plan(inst, image="swebench/sweb.eval.x86_64.synth_1776_calc-1:latest", sif_dir="/s", run_dir="/r")
        s = sb.eval_script("pytest -rA", ["tests/test_ops.py"])
        self.assertIn(sb.START_TEST_OUTPUT, s)
        self.assertIn(sb.END_TEST_OUTPUT, s)
        self.assertIn(sb.APPLY_PATCH_FAIL, s)
        for bad in (["../x"], ["/abs"], ["a;rm -rf /"]):
            with self.subTest(bad=bad), self.assertRaises(c.BenchError):
                sb.eval_script("pytest", bad)
        with self.assertRaises(c.BenchError):
            sb.eval_script("pytest\nrm -rf /", [])
        self.assertEqual(sb.image_name("synth__calc-1"), "swebench/sweb.eval.x86_64.synth_1776_calc-1")


class TestVerifiedGrading(unittest.TestCase):
    def setUp(self):
        self.inst = sb.parse_instance(VERIFIED_ROW)

    def g(self, text, **kw):
        return sb.grade_log(self.inst, text, **kw)

    def test_full_pass(self):
        o = self.g(log(PYTEST_ALL_PASS))
        self.assertEqual(o.terminal, "success")
        self.assertEqual(o.diagnostics["resolution"], "RESOLVED_FULL")

    def test_xfail_counts_as_pass(self):
        o = self.g(log(PYTEST_ALL_PASS.replace("PASSED tests/test_ops.py::test_mul", "XFAIL tests/test_ops.py::test_mul")))
        self.assertEqual(o.terminal, "success")

    def test_f2p_unfixed(self):
        o = self.g(log(PYTEST_ALL_PASS.replace("PASSED tests/test_ops.py::test_add",
                                               "FAILED tests/test_ops.py::test_add - AssertionError: 5 != 4")))
        self.assertEqual((o.terminal, o.flags), ("failure", ("fail_to_pass_unfixed",)))
        self.assertEqual(o.diagnostics["resolution"], "RESOLVED_NO")

    def test_p2p_broken_and_missing_test_is_failure(self):
        o = self.g(log("PASSED tests/test_ops.py::test_add\nPASSED tests/test_ops.py::test_sub\n"))
        self.assertEqual(o.terminal, "failure")
        self.assertIn("pass_to_pass_broken", o.flags)
        o = self.g(log(PYTEST_ALL_PASS.replace("PASSED tests/test_ops.py::test_sub", "SKIPPED tests/test_ops.py::test_sub")))
        self.assertIn("pass_to_pass_broken", o.flags)

    def test_partial(self):
        inst = copy.deepcopy(self.inst)
        inst["FAIL_TO_PASS"] = ["tests/test_ops.py::test_add", "tests/test_ops.py::test_div"]
        o = sb.grade_log(inst, log(PYTEST_ALL_PASS + "FAILED tests/test_ops.py::test_div\n"))
        self.assertEqual(o.terminal, "failure")
        self.assertIn("partial", o.flags)
        self.assertEqual(o.diagnostics["resolution"], "RESOLVED_PARTIAL")

    def test_markers(self):
        o = self.g(log(PYTEST_ALL_PASS).replace(sb.APPLY_PATCH_PASS, sb.APPLY_PATCH_FAIL))
        self.assertEqual((o.terminal, o.flags), ("failure", ("patch_apply_failed",)))
        o = self.g(log(PYTEST_ALL_PASS, extra=sb.TESTS_TIMEOUT + "\n"))
        self.assertEqual(o.terminal, "timeout")
        o = self.g(log(PYTEST_ALL_PASS, extra=sb.TESTS_ERROR + "\n"))
        self.assertEqual(o.terminal, "infra_error")
        o = self.g(log(PYTEST_ALL_PASS, extra=sb.RESET_FAILED + "\n"))
        self.assertEqual(o.terminal, "infra_error")

    def test_malformed_never_pass(self):
        for text in ("", "garbage", log(PYTEST_ALL_PASS, markers=False),
                     log("nothing parseable here"), f"{sb.START_TEST_OUTPUT}\n{PYTEST_ALL_PASS}", None):
            with self.subTest(text=str(text)[:30]):
                o = self.g(text)
                self.assertEqual(o.terminal, "failure")
                self.assertIn("malformed_log", o.flags)

    def test_only_marked_region_counts(self):
        forged = PYTEST_ALL_PASS          # printed by the candidate before the marker: ignored
        o = self.g(forged + log("FAILED tests/test_ops.py::test_add\n"))
        self.assertEqual(o.terminal, "failure")

    def test_infra_and_timeout_run(self):
        self.assertEqual(self.g(log(PYTEST_ALL_PASS), run=c.RunRecord(infra_error="node_failure")).terminal,
                         "infra_error")
        self.assertEqual(self.g(log(PYTEST_ALL_PASS), run=c.RunRecord(timed_out=True)).terminal, "timeout")

    def test_unsupported_repo(self):
        inst = {**self.inst, "repo": "sympy/sympy"}
        o = sb.grade_log(inst, log(PYTEST_ALL_PASS))
        self.assertEqual((o.terminal, o.flags), ("infra_error", ("unsupported_repo",)))

    def test_django_parser(self):
        inst = {**self.inst, "repo": "django/django", "FAIL_TO_PASS": ["test_add (calc.tests.OpsTests)"],
                "PASS_TO_PASS": ["test_sub (calc.tests.OpsTests)", "test_mul (calc.tests.OpsTests)"]}
        body = ("test_add (calc.tests.OpsTests) ... ok\ntest_sub (calc.tests.OpsTests) ... ok\n"
                "test_mul (calc.tests.OpsTests) ... ok\n")
        self.assertEqual(sb.grade_log(inst, log(body)).terminal, "success")
        o = sb.grade_log(inst, log(body.replace("test_mul (calc.tests.OpsTests) ... ok",
                                                "test_mul (calc.tests.OpsTests) ... FAIL")))
        self.assertIn("pass_to_pass_broken", o.flags)
        sm = sb.parse_log_django("test_x (a.B) ... skipped 'no db'\ntest_y (a.B) ... ERROR\n")
        self.assertEqual(sm, {"test_x (a.B)": "SKIPPED", "test_y (a.B)": "ERROR"})

    def test_pytest_parsers(self):
        sm = sb.parse_log_pytest("FAILED t.py::a - assert 1\nSKIPPED [2] t.py:3: reason\nPASSED t.py::b\nPASSED\n")
        self.assertEqual(sm, {"t.py::a": "FAILED", "t.py::b": "PASSED"})
        sm = sb.parse_log_pytest_v2("\x1b[32mPASSED\x1b[0m t.py::c[x y]\nFAILED t.py::d - boom - more\n"
                                    "t.py::e PASSED\n")
        self.assertEqual(sm, {"t.py::c[x y]": "PASSED", "t.py::d": "FAILED", "t.py::e": "PASSED"})


class TestPro(Files):
    def inst(self):
        [i] = pro.load_instances(self.root, self.write("p.jsonl", [PRO_ROW]))
        return i

    def test_load_literal_lists(self):
        i = self.inst()
        self.assertEqual(i["fail_to_pass"], ["tests/test_login.py::test_remember"])
        self.assertEqual(i["selected_test_files_to_run"], ["tests/test_login.py"])

    def test_refuses_code_in_test_lists(self):
        evil = "__import__('os').system('echo PWNED')"
        bads = [{**PRO_ROW, "fail_to_pass": evil}, {**PRO_ROW, "pass_to_pass": "[x for x in ()]"},
                {**PRO_ROW, "fail_to_pass": "[]"}, {**PRO_ROW, "selected_test_files_to_run": "['../../x']"},
                {**PRO_ROW, "selected_test_files_to_run": "['a; rm -rf /']"},
                {k: v for k, v in PRO_ROW.items() if k != "interface"}, {**PRO_ROW, "base_commit": "abc"}]
        for i, r in enumerate(bads):
            with self.subTest(i=i), self.assertRaises(c.BenchError):
                pro.load_instances(self.root, self.write(f"b{i}.jsonl", [r]))

    def test_prompt(self):
        pr = pro.render_prompt(self.inst())
        self.assertIn("SYNTHETIC REQ: remember_me", pr)
        self.assertIn("def remember(user)", pr)
        self.assertIn("/app", pr)
        for secret in ("GOLD_SECRET", "TEST_SECRET", "test_remember", "git checkout dddd"):
            self.assertNotIn(secret, pr)

    def test_entryscript_plan_and_records(self):
        i = self.inst()
        s = pro.entryscript(i)
        self.assertIn("git apply -v /workspace/patch.diff", s)
        self.assertIn("bash /workspace/run_script.sh tests/test_login.py > /workspace/stdout.log", s)
        self.assertLess(s.index("git apply"), s.index("git checkout dddd"))
        # official create_entryscript: only the LAST line of before_repo_set_cmd, files comma-joined
        multi = dict(i, before_repo_set_cmd="git reset --hard " + "c" * 40 + "\ngit clean -fd\n"
                     "git apply --verbose /tests/test_patch.patch", selected_test_files_to_run=["a.py", "b/c.py"])
        s2 = pro.entryscript(multi)
        self.assertNotIn("git clean -fd", s2)
        self.assertEqual(s2.count("git reset --hard"), 1)
        self.assertIn("git apply --verbose /tests/test_patch.patch", s2)
        self.assertIn("bash /workspace/run_script.sh a.py,b/c.py > ", s2)
        with self.assertRaises(c.BenchError):
            pro.plan(i, image=PRO_ROW["docker_image"], sif_dir="/s", run_dir="/r")   # tag only: refused
        p = pro.plan(i, image=PRO_ROW["docker_image"] + "@sha256:" + "12" * 32, sif_dir="/s", run_dir="/r")
        self.assertEqual(p.network, "none")
        self.assertEqual(p.argv[-1], "/workspace/entryscript.sh")
        self.assertEqual(set(pro.patch_record(i, GOLD, "ultron-c4096")), {"instance_id", "patch", "prefix"})
        with self.assertRaises(c.BenchError):
            pro.patch_record(i, GOLD, "../x")

    def test_run_scripts_loader_refuses_symlink(self):
        i = self.inst()
        d = self.root / "run_scripts" / i["instance_id"]
        d.mkdir(parents=True)
        (d / "run_script.sh").write_text("pytest \"$@\"\n")
        (d / "parser.py").symlink_to("/etc/hosts")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            pro.load_run_scripts(self.root / "run_scripts", i)
        (d / "parser.py").unlink()
        (d / "parser.py").write_text("# synthetic\n")
        self.assertEqual(set(pro.load_run_scripts(self.root / "run_scripts", i)), {"run_script.sh", "parser.py"})

    def out(self, statuses):
        return json.dumps({"tests": [{"name": n, "status": s} for n, s in statuses.items()]})

    def test_grading(self):
        i = self.inst()
        allp = {"tests/test_login.py::test_remember": "PASSED", "tests/test_login.py::test_login": "PASSED",
                "tests/test_login.py::test_logout": "PASSED"}
        self.assertEqual(pro.grade_output(i, self.out(allp)).terminal, "success")
        o = pro.grade_output(i, self.out({**allp, "tests/test_login.py::test_remember": "FAILED"}))
        self.assertEqual((o.terminal, o.flags), ("failure", ("fail_to_pass_unfixed",)))
        o = pro.grade_output(i, self.out({k: v for k, v in allp.items() if not k.endswith("logout")}))
        self.assertEqual(o.terminal, "failure")
        self.assertIn("pass_to_pass_broken", o.flags)
        i2 = {**i, "fail_to_pass": i["fail_to_pass"] + ["tests/test_login.py::test_expiry"]}
        o = pro.grade_output(i2, self.out(allp))
        self.assertIn("partial", o.flags)

    def test_malformed_never_pass(self):
        i = self.inst()
        for text in ("", "nope", "[]", '{"tests": {}}', '{"tests": [{"name": 1, "status": "PASSED"}]}',
                     '{"tests": ["PASSED"]}', None):
            with self.subTest(text=text):
                self.assertEqual(pro.grade_output(i, text).terminal, "failure")

    def test_infra_and_eval_results(self):
        i = self.inst()
        o = pro.grade_output(i, "", run=c.RunRecord(infra_error="image_missing"))
        self.assertEqual(o.terminal, "infra_error")
        ok = pro.grade_output(i, self.out({t: "PASSED" for t in i["fail_to_pass"] + i["pass_to_pass"]}))
        bad = pro.grade_output(i, "")
        self.assertEqual(pro.eval_results({"a": ok, "b": bad, "c": o}), {"a": True, "b": False})


if __name__ == "__main__":
    unittest.main()


class TestProV2(Files):
    """v2 verifier grade path (entryscript_v2 + write_v2_tests + grade_v2), synthetic files only."""

    def inst(self):
        [i] = pro.load_instances(self.root, self.write("p.jsonl", [PRO_ROW]))
        return i

    def task(self, i, **over):
        d = self.root / "tasks" / i["instance_id"] / "tests"
        d.mkdir(parents=True)
        cfg = {"fail_to_pass": PRO_ROW["fail_to_pass"], "pass_to_pass": PRO_ROW["pass_to_pass"],
               "selected_test_files_to_run": PRO_ROW["selected_test_files_to_run"]}
        files = {"test.sh": "# synthetic\n", "run_script.sh": "# synthetic\n", "parser.py": "# synthetic\n",
                 "config.json": json.dumps(cfg), "test_patch.patch": TPATCH}
        files.update(over)
        for n, t in files.items():
            (d / n).write_text(t)
        return self.root / "tasks"

    def test_entryscript_v2(self):
        s = pro.entryscript_v2(self.inst())
        self.assertIn("if [ -s /workspace/patch.diff ]", s)
        self.assertIn("git apply --verbose /workspace/patch.diff", s)
        self.assertLess(s.index("apply.rc"), s.index("bash /tests/test.sh"))
        self.assertNotIn("--3way", s)
        self.assertNotIn("git reset", s)

    def test_write_v2_tests_checks_row(self):
        i = self.inst()
        root = self.task(i)
        shas = pro.write_v2_tests(i, root, self.root / "run" / "tests")
        self.assertEqual(set(shas), set(pro.V2_TEST_FILES))
        with self.assertRaises(c.BenchError):      # dest must be fresh
            pro.write_v2_tests(i, root, self.root / "run" / "tests")

    def test_write_v2_tests_refuses_mismatch(self):
        i = self.inst()
        root = self.task(i, **{"config.json": json.dumps({"fail_to_pass": "['other']", "pass_to_pass": "[]",
                                                          "selected_test_files_to_run": "[]"})})
        with self.assertRaisesRegex(c.BenchError, "differs"):
            pro.write_v2_tests(i, root, self.root / "x")

    def write_run(self, rc="0", output=None, reward=None, name="run"):
        rd = self.root / name
        (rd / "workspace").mkdir(parents=True)
        (rd / "logs").mkdir()
        if rc is not None:
            (rd / "workspace" / "apply.rc").write_text(rc + "\n")
        if output is not None:
            (rd / "logs" / "output.json").write_text(output)
        if reward is not None:
            (rd / "logs" / "reward.txt").write_text(reward + "\n")
        return rd

    def out(self, statuses):
        return json.dumps({"tests": [{"name": n, "status": s} for n, s in statuses.items()]})

    def test_grade_v2(self):
        i = self.inst()
        allp = {"tests/test_login.py::test_remember": "PASSED", "tests/test_login.py::test_login": "PASSED",
                "tests/test_login.py::test_logout": "PASSED"}
        o = pro.grade_v2(i, self.write_run(output=self.out(allp), reward="1", name="a"))
        self.assertEqual((o.terminal, o.flags), ("success", ()))
        o = pro.grade_v2(i, self.write_run(output=self.out({**allp, "tests/test_login.py::test_remember": "FAILED"}),
                                           reward="0", name="b"))
        self.assertEqual((o.terminal, o.flags), ("failure", ("fail_to_pass_unfixed",)))
        # verifier says 1 but our criterion says no: our verdict stands, flagged
        o = pro.grade_v2(i, self.write_run(output=self.out({}), reward="1", name="c"))
        self.assertEqual(o.terminal, "failure")
        self.assertIn("verifier_reward_disagrees", o.flags)
        o = pro.grade_v2(i, self.write_run(rc="1", output=self.out(allp), reward="1", name="d"))
        self.assertEqual((o.terminal, o.flags), ("failure", ("patch_apply_failed",)))
        o = pro.grade_v2(i, self.write_run(rc=None, name="e"))
        self.assertEqual(o.terminal, "infra_error")
        o = pro.grade_v2(i, self.write_run(output=None, reward="0", name="f"))
        self.assertEqual((o.terminal, o.flags), ("failure", ("no_output",)))
        o = pro.grade_v2(i, self.write_run(output=self.out(allp), reward="1", name="g"),
                         run=c.RunRecord(exit_code=137, timed_out=True))
        self.assertEqual(o.terminal, "timeout")

    def test_grade_v2_refuses_symlinked_output(self):
        i = self.inst()
        rd = self.write_run(reward="1", name="s")
        (rd / "logs" / "output.json").symlink_to(self.root / "p.jsonl")
        o = pro.grade_v2(i, rd)
        self.assertEqual((o.terminal, o.flags), ("failure", ("refused_output_file",)))

    def test_plan_v2(self):
        i = self.inst()
        img = PRO_ROW["docker_image"] + "@sha256:" + "12" * 32
        p = pro.plan(i, image=img, sif_dir="/s", run_dir="/r", verifier="v2", env={"HOME": "/root"})
        pairs = list(zip(p.argv, p.argv[1:]))
        self.assertIn(("--network", "none"), pairs)
        self.assertIn(("--overlay", "/r/overlay.img"), pairs)
        self.assertIn(("--bind", "/r/tests:/tests:ro"), pairs)
        self.assertIn(("--bind", "/r/logs:/logs/verifier:rw"), pairs)
        self.assertIn(("--env", "HOME=/root"), pairs)
        self.assertEqual(p.argv[-1], "/workspace/entryscript.sh")
        with self.assertRaises(c.BenchError):
            pro.plan(i, image=img, sif_dir="/s", run_dir="/r", verifier="v3")
        p = pro.plan(i, image=img, sif_dir="/s", run_dir="/r", verifier="v2", repo_bind="/r/app", tmp_bind="/r/tmp")
        binds = [b for a, b in zip(p.argv, p.argv[1:]) if a == "--bind"]
        self.assertEqual(binds, ["/r/workspace:/workspace:rw", "/r/tests:/tests:ro", "/r/logs:/logs/verifier:rw",
                                 "/r/app:/app:rw", "/r/tmp:/tmp:rw"])
        self.assertIn("export TMPDIR=/tmp", pro.entryscript_v2(i))
        self.assertIn("/workspace/root_access.txt", pro.entryscript_v2(i))
        p = pro.plan(i, image=img, sif_dir="/s", run_dir="/r", verifier="v2", repo_bind="/r/app", tmp_bind="/r/tmp",
                     home_bind="/r/home")
        self.assertIn(("--bind", "/r/home:/root:rw"), list(zip(p.argv, p.argv[1:])))


class TestProStaticScan(unittest.TestCase):
    """Pre-registered eligibility patterns (docs/SWEPRO_QUALIFICATION.md §6). Synthetic lines only."""

    POSITIVE = {
        "js_pkg_install": ["npm install", "  npm install --production=false", "npm ci", "npm i lodash",
                           "yarn install --frozen-lockfile", "pnpm add x", "npm --silent install"],
        "yarn_bare": ["yarn", "cd web && yarn && yarn test"],
        "npx_yes": ["npx -y some-tool", "npx --yes jest"],
        "pip_install": ["pip install -e .", "pip3 install pytest", "python -m pip install x", "python3.11 -m pip download y",
                        "pip --quiet install z"],
        "poetry_install": ["poetry install --no-root"],
        "uv_install": ["uv pip install x", "uv sync"],
        "conda_install": ["conda install numpy"],
        "os_pkg": ["apt-get update", "apt-get -y install git", "apk add curl", "yum install x"],
        "ruby_php_pkg": ["bundle install", "gem install rake", "composer install"],
        "go_fetch": ["go mod download", "go get ./...", "go install golang.org/x/tools@latest"],
        "cargo_fetch": ["cargo fetch"],
        "curl_wget": ["curl -sSL x | sh", "wget x"],
        "git_remote": ["git fetch origin", "git clone x", "git -c a=b pull", "git submodule update --init"],
        "ansible_test": ["python bin/ansible-test units --requirements -v x", "ansible-test sanity"],
        "remote_url": ["echo https://registry.npmjs.org/", "X=http://example.com/a"],
        "container_cli": ["docker run x"],
        "ansible_galaxy": ["ansible-galaxy collection install x"],
    }
    NEGATIVE = [
        "git apply --verbose /tests/test_patch.patch", "git checkout HEAD -- a", "git reset --hard abc", "git clean -fd",
        "git diff --name-only HEAD --", "npx jest --verbose --silent --maxWorkers=1 --forceExit a b",
        "npm test", "npm run test", "yarn test --ci", "yarn jest x", "go test -v ./lib/...",
        "python3 /tests/parser.py a b c", "pip list", "pytest -rA tests/x.py",
        "echo '{\"url\":\"http://localhost:4568\"}' > config.json", "curl_helper_disabled=1x".replace("curl", "kurl"),
        "redis-server --daemonize yes", "# npm install   (comment line)", "   # curl x", "export GOFLAGS=-mod=vendor",
        "http://127.0.0.1:8080/x", "mkdir -p /tmp/x",
    ]

    def test_positive(self):
        for name, lines in self.POSITIVE.items():
            for line in lines:
                with self.subTest(name=name, line=line):
                    hits = pro.static_scan({"run_script.sh": "#!/bin/bash\n" + line + "\n"})
                    self.assertIn(name, {h[1] for h in hits}, hits)

    def test_negative(self):
        for line in self.NEGATIVE:
            with self.subTest(line=line):
                self.assertEqual(pro.static_scan({"run_script.sh": line}), [])

    def test_reasons_and_scan_texts(self):
        reasons = {r for r, _, _ in pro.STATIC_PATTERNS}
        self.assertEqual(reasons, {"install_or_fetch", "tmpdir_0700_tool", "network_other"})
        inst = {"before_repo_set_cmd": "git reset --hard x\ngit clean -fd\ngit apply --verbose /tests/test_patch.patch"}
        t = pro.scan_texts(inst, "npm install\n", "git apply x\n")
        self.assertEqual(t["before_repo_set_cmd[-1]"], "git apply --verbose /tests/test_patch.patch")
        self.assertEqual(pro.static_scan(t), [("install_or_fetch", "js_pkg_install", "run_script.sh", 1)])
        with self.assertRaises(c.BenchError):
            pro.static_scan({"x": None})

    def test_entryscript_v2_sets_home(self):
        row = {**PRO_ROW}
        s = pro.entryscript_v2(pro.parse_instance(row))
        self.assertIn("export HOME=/root", s)
        self.assertLess(s.index("export HOME=/root"), s.index("bash /tests/test.sh"))
        self.assertIn("/workspace/home.txt", s)
