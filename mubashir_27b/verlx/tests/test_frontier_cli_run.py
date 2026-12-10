"""Subscription CLI contestant runner: argv isolation, parsing, records (owner: opus, 2026-10-13).
No CLI or model is invoked; a fake runner returns synthetic event streams."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import frontier_cli_run as fc  # noqa: E402

ITEM = {"item_id": "dev-coding-001", "area": "coding", "prompt": "Write solution.py ...", "item_digest": "d"}


def claude_stream(tools=(), api="none", text="BEGIN FILE solution.py\nx=1\nEND FILE\n", ok=True):
    init = {"type": "system", "subtype": "init", "tools": list(tools), "mcp_servers": [], "apiKeySource": api,
            "model": "claude-opus-5-5", "claude_code_version": "2.1.296"}
    res = {"type": "result", "subtype": "success" if ok else "error_during_execution", "is_error": not ok,
           "result": text, "total_cost_usd": 0.01, "usage": {"input_tokens": 5, "output_tokens": 7}}
    return "\n".join(json.dumps(e) for e in (init, res)) + "\n"


class Argv(unittest.TestCase):
    def test_claude_flags(self):
        av = fc.argv_for("opus-5.5", "PROMPT", "/tmp/c-x")
        self.assertNotIn("--bare", av)                 # --bare would mean API-key billing
        for flag in ("--restricted", "--strict-mcp-config", "--no-session-persistence"):
            self.assertIn(flag, av)
        self.assertEqual(av[av.index("--tools") + 1], "")
        self.assertEqual(av[av.index("--system-prompt") + 1], fc.NEUTRAL_SYSTEM)
        self.assertEqual(av[av.index("--model") + 1], "claude-opus-5-5")
        self.assertEqual(av[2], "PROMPT")
        self.assertEqual(fc.argv_for("fable-5.1", "P", "/tmp/c-x")[fc.argv_for("fable-5.1", "P", "/tmp/c-x").index("--model") + 1],
                         "claude-fable-5-1")

    def test_codex_flags(self):
        av = fc.argv_for("astra-gpt6", "PROMPT", "/tmp/c-x")
        for flag in ("--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check"):
            self.assertIn(flag, av)
        self.assertEqual(av[av.index("-s") + 1], "read-only")
        disabled = {av[i + 1] for i, x in enumerate(av) if x == "--disable"}
        self.assertTrue({"shell_tool", "code_mode_host", "browser_use", "computer_use", "apps", "hooks"} <= disabled)
        self.assertIn('web_search="disabled"', av)
        self.assertEqual(av[-1], "PROMPT")


class Parse(unittest.TestCase):
    def test_claude_ok(self):
        r = fc.parse_claude(claude_stream().splitlines())
        self.assertEqual((r["finish_reason"], r["n_output_tokens"]), ("stop", 7))
        self.assertEqual(r["isolation"]["apiKeySource"], "none")

    def test_claude_isolation_breach_is_missing_not_scored(self):
        for stream in (claude_stream(tools=["Read"]), claude_stream(api="ANTHROPIC_API_KEY")):
            r = fc.parse_claude(stream.splitlines())
            self.assertEqual((r["finish_reason"], r["text"]), ("error", None))
            self.assertIn("isolation check failed", r["error"])

    def test_claude_error_and_garbage(self):
        self.assertEqual(fc.parse_claude(claude_stream(ok=False).splitlines())["finish_reason"], "error")
        self.assertEqual(fc.parse_claude(["not json"])["finish_reason"], "error")

    def test_codex(self):
        ok = [json.dumps({"type": "thread.started"}),
              json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}}),
              json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 3}})]
        r = fc.parse_codex(ok)
        self.assertEqual((r["finish_reason"], r["text"], r["n_output_tokens"]), ("stop", "answer", 3))
        tool = ok[:1] + [json.dumps({"type": "item.completed", "item": {"type": "command_execution"}})] + ok[1:]
        self.assertEqual(fc.parse_codex(tool)["isolation"]["tool_items"], ["command_execution"])
        self.assertEqual(fc.parse_codex([json.dumps({"type": "turn.failed"})])["finish_reason"], "error")


class Attempt(unittest.TestCase):
    def test_record_and_cleanup(self):
        seen = {}

        def runner(argv, cwd, **kw):
            seen["cwd"], seen["kw"] = cwd, kw
            self.assertTrue(Path(cwd).is_dir() and not any(Path(cwd).iterdir()))     # fresh and empty
            self.assertTrue(Path(cwd).name.startswith("c-"))
            return NS(stdout=claude_stream(), returncode=0)
        rec = fc.one_attempt("opus-5.5", ITEM, 2, runner=runner)
        self.assertFalse(Path(seen["cwd"]).exists())                                     # removed
        self.assertIs(seen["kw"]["stdin"], subprocess.DEVNULL)
        self.assertEqual(seen["kw"]["timeout"], fc.WALL_S)
        self.assertEqual((rec["repeat"], rec["arm"], rec["finish_reason"]), (2, "opus-5.5", "stop"))
        self.assertEqual(rec["meta"]["interface"], "subscription-cli:claude")
        for k in ("item_id", "area", "repeat", "finish_reason", "text", "n_prompt_tokens", "n_output_tokens",
                  "error", "wall_s", "meta", "prompt_sha256", "item_digest"):
            self.assertIn(k, rec)

    def test_timeout(self):
        def runner(argv, cwd, **kw):
            raise subprocess.TimeoutExpired(argv, kw["timeout"])
        rec = fc.one_attempt("astra-gpt6", ITEM, 1, runner=runner)
        self.assertEqual((rec["finish_reason"], rec["text"]), ("timeout", ""))


class Cli(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def files(self, item_id):
        p = self.d / "p.jsonl"
        p.write_text(json.dumps({**ITEM, "item_id": item_id}) + "\n")
        (self.d / "m.json").write_text(json.dumps({"prompts_sha256": fc.sha256_bytes(p.read_bytes())}))
        return ["--prompts", str(p), "--manifest", str(self.d / "m.json"), "--out", str(self.d / "o")]

    def test_plan_only_and_sealed_refused(self):
        self.assertEqual(fc.main(["plan", "--arm", "fable-5.1", *self.files("dev-coding-001")]), 0)
        plan = json.loads((self.d / "o" / "plan-fable-5.1.json").read_text())
        self.assertEqual(plan["attempts"], 5)
        self.assertNotIn("--bare", plan["argv_template"])
        with self.assertRaises(SystemExit):
            fc.main(["plan", "--arm", "fable-5.1", *self.files("final-coding-001")])

    def test_execute_needs_approval(self):
        with self.assertRaises(SystemExit):
            fc.main(["execute", "--arm", "opus-5.5", *self.files("dev-coding-001")])

    def test_execute_resume_and_provider_failures(self):
        # Runner schema 2 (2026-10-15): an unrecognised error (garbage, exit 1) is UNKNOWN_FAILURE, terminal and
        # never retried; its row is a missing measurement, the run exits 3, and --resume never re-invokes it.
        args = ["execute", "--arm", "opus-5.5", "--repeats", "1", "--approved-by", "test", *self.files("dev-coding-001")]
        out = self.d / "o"
        calls = []
        streams = iter(["garbage\n"] * 3)

        def fake(arm, it, rep, runner=None):
            calls.append((it["item_id"], rep))
            return real(arm, it, rep, runner=lambda argv, cwd, **kw: NS(stdout=next(streams), returncode=1))
        real, fc.one_attempt = fc.one_attempt, fake
        try:
            self.assertEqual(fc.main(args), 3)
            self.assertEqual(len(calls), 1)
            with self.assertRaises(SystemExit):                 # a rerun without --resume is refused
                fc.main(args)
            rows = [json.loads(x) for x in (out / "generations-opus-5.5-r1.jsonl").read_text().splitlines()]
            self.assertEqual([(r["finish_reason"], r["meta"]["failure_class"]) for r in rows],
                             [("error", "UNKNOWN_FAILURE")])
            side = (out / "provider-failures-opus-5.5.jsonl").read_text().splitlines()
            self.assertEqual(len(side), 1)
            self.assertEqual(fc.main(args + ["--resume"]), 3)   # terminal: no invocation, still reported
            self.assertEqual(len(calls), 1)
        finally:
            fc.one_attempt = real

    def test_consecutive_provider_failures_stop(self):
        p = self.d / "p.jsonl"
        p.write_text("".join(json.dumps({**ITEM, "item_id": f"dev-coding-00{i}"}) + "\n" for i in range(1, 6)))
        (self.d / "m.json").write_text(json.dumps({"prompts_sha256": fc.sha256_bytes(p.read_bytes())}))
        real = fc.one_attempt
        fc.one_attempt = lambda arm, it, rep, runner=None: real(
            arm, it, rep, runner=lambda argv, cwd, **kw: NS(stdout="garbage\n", returncode=1))
        try:
            rc = fc.main(["execute", "--arm", "opus-5.5", "--repeats", "1", "--approved-by", "t", "--prompts", str(p),
                          "--manifest", str(self.d / "m.json"), "--out", str(self.d / "o")])
        finally:
            fc.one_attempt = real
        self.assertEqual(rc, 4)
        self.assertEqual(len((self.d / "o" / "generations-opus-5.5-r1.jsonl").read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
