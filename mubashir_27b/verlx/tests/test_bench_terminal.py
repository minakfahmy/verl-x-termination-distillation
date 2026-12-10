"""Terminal-Bench (Harbor task format) adapter. SYNTHETIC task directories written here, not benchmark tasks."""
import os
import tempfile
import unittest
from pathlib import Path

from verlx_harness.bench import common as c
from verlx_harness.bench import terminal_bench as tb

IMG = "ghcr.io/example/synthetic-tb:1@sha256:" + "cd" * 32

TOML_N0 = """schema_version = "1.3"
[task]
name = "synthetic/count-lines"
[metadata]
category = "synthetic"
[verifier]
timeout_sec = 120.0
[agent]
timeout_sec = 900.0
[environment]
network_mode = "no-network"
cpus = 1
memory_mb = 2048
"""


class TB(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tasks = Path(self._td.name) / "tasks"
        self.logs = Path(self._td.name) / "logs"
        self.logs.mkdir()

    def tearDown(self):
        self._td.cleanup()

    def task(self, name="synthetic-count", toml=TOML_N0, extra=None, drop=()):
        files = {"instruction.md": "SYNTHETIC: write the number of lines of /data/in.txt to /out.txt.\n",
                 "task.toml": toml, "environment/Dockerfile": "FROM scratch\n",
                 "solution/solve.sh": "wc -l < /data/in.txt > /out.txt\n",
                 "tests/test.sh": "echo 1 > /logs/verifier/reward.txt\n"}
        files.update(extra or {})
        for rel, text in files.items():
            if rel in drop:
                continue
            p = self.tasks / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return name

    def load(self, name="synthetic-count", image=IMG, **kw):
        return tb.load_task(self.tasks, name, image_map={name: image} if image else {}, **kw)

    # ---------------------------------------------------------------- loader
    def test_load_n0_task(self):
        t = self.load(self.task())
        self.assertEqual(t["network"], "none")
        self.assertEqual(t["agent_timeout_s"], 900.0)
        self.assertEqual(t["verifier_timeout_s"], 120.0)
        self.assertFalse(t["multi_container"])
        self.assertIsNone(tb.exclusion(t))

    def test_default_network_is_public_and_excluded(self):
        t = self.load(self.task(toml='[environment]\ncpus = 1\n'))
        self.assertEqual(t["network"], "public")
        self.assertIn("network", tb.exclusion(t))
        t2 = self.load(self.task(name="t2", toml='[environment]\nallow_internet = true\n'), )
        self.assertEqual(t2["network"], "public")
        t3 = self.load(self.task(name="t3", toml='[environment]\nallow_internet = false\n'))
        self.assertEqual(t3["network"], "none")

    def test_refusals(self):
        self.task(name="no-test", drop=("tests/test.sh",))
        self.task(name="bad-toml", toml="[environment\n")
        self.task(name="bad-net", toml='[environment]\nnetwork_mode = "host"\n')
        self.task(name="bad-cpus", toml='[environment]\ncpus = -1\n')
        self.task(name="bad-timeout", toml='[agent]\ntimeout_sec = "long"\n')
        for name in ("no-test", "bad-toml", "bad-net", "bad-cpus", "bad-timeout", "missing", "../x"):
            with self.subTest(name=name), self.assertRaises(c.BenchError):
                self.load(name)

    def test_refuses_symlink_in_task(self):
        name = self.task(name="sym")
        os.symlink("/etc/passwd", self.tasks / name / "environment" / "passwd")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            self.load(name)
        name = self.task(name="sym2", drop=("instruction.md",))
        os.symlink("/etc/hosts", self.tasks / name / "instruction.md")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            self.load(name)

    def test_refuses_undigested_image(self):
        name = self.task()
        with self.assertRaises(c.BenchError):
            self.load(name, image="ghcr.io/example/synthetic-tb:latest")
        t = self.load(name, image=None)
        self.assertIn("digest", tb.exclusion(t))
        with self.assertRaises(c.BenchError):
            tb.plan(t, phase="agent", sif_dir="/scratch/sif", run_dir="/scratch/run/x")

    def test_compose_and_gpu_excluded(self):
        t = self.load(self.task(name="mc", extra={"environment/docker-compose.yaml": "services: {}\n"}))
        self.assertIn("multi-container", tb.exclusion(t))
        t = self.load(self.task(name="gpu", toml=TOML_N0 + "gpus = 1\n"))
        self.assertIn("GPU", tb.exclusion(t))
        p = tb.plan(t, phase="agent", sif_dir="/scratch/sif", run_dir="/scratch/run/gpu")
        self.assertEqual(p.gpus, 0)
        self.assertIsNotNone(p.excluded)

    def test_separate_verifier_excluded(self):
        t = self.load(self.task(name="sep", extra={"tests/Dockerfile": "FROM scratch\n"}))
        self.assertTrue(t["separate_verifier"])
        self.assertIn("separate verifier", tb.exclusion(t))
        self.assertNotIn("tests/Dockerfile", tb.contestant_files(t))

    # ---------------------------------------------------------------- prompt and plans
    def test_prompt_and_contestant_files(self):
        t = self.load(self.task())
        pr = tb.render_prompt(t)
        self.assertIn("SYNTHETIC: write the number of lines", pr)
        self.assertNotIn("reward.txt", pr)
        self.assertNotIn("wc -l", pr)
        files = tb.contestant_files(t)
        self.assertFalse(any(f.startswith(("tests/", "solution/")) for f in files))
        self.assertIn("instruction.md", files)

    def test_plans(self):
        t = self.load(self.task())
        a = tb.plan(t, phase="agent", sif_dir="/scratch/sif", run_dir="/scratch/run/x")
        g = tb.plan(t, phase="grade", sif_dir="/scratch/sif", run_dir="/scratch/run/x")
        for p in (a, g):
            self.assertEqual(p.network, "none")
            self.assertIn("none", p.argv[p.argv.index("--network") + 1])
            self.assertFalse(p.login_node_ok)
            self.assertIsNone(p.excluded)
        self.assertEqual(a.timeout_s, 900.0)
        self.assertFalse(any(m.container in ("/tests", "/logs/verifier") for m in a.mounts))
        self.assertIn(c.Mount("/scratch/run/x/tests", "/tests", "ro"), g.mounts)
        self.assertIn(c.Mount("/scratch/run/x/logs-verifier", "/logs/verifier", "rw"), g.mounts)
        self.assertEqual(g.argv[-2:], ("/bin/bash", "/tests/test.sh"))
        self.assertEqual(g.timeout_s, 120.0)
        with self.assertRaises(c.BenchError):
            tb.plan(t, phase="other", sif_dir="/scratch/sif", run_dir="/scratch/run/x")

    def test_public_task_with_permission(self):
        t = self.load(self.task(toml='[environment]\nnetwork_mode = "public"\n'))
        p = tb.plan(t, phase="agent", sif_dir="/s", run_dir="/r", allow_network=True)
        self.assertEqual(p.network, "public")
        self.assertIn("network", p.needs_owner_approval)

    # ---------------------------------------------------------------- grading
    def grade(self, files=None, run=None):
        for n, text in (files or {}).items():
            (self.logs / n).write_text(text)
        return tb.grade({"name": "synthetic"}, self.logs, run=run)

    def test_pass(self):
        o = self.grade({"reward.txt": "1\n"})
        self.assertEqual(o.terminal, "success")
        self.assertEqual(o.diagnostics["reward"], 1.0)

    def test_fail_and_partial(self):
        self.assertEqual(self.grade({"reward.txt": "0"}).flags, ("tests_failed",))

    def test_partial(self):
        o = self.grade({"reward.txt": "0.5"})
        self.assertEqual((o.terminal, o.flags), ("failure", ("partial_reward",)))

    def test_malformed_never_pass(self):
        for text in ("", "pass", "1 1", "nan", "inf", "1\n0\n", "x" * 5000):
            with self.subTest(text=text[:10]):
                for f in self.logs.iterdir():
                    f.unlink()
                o = self.grade({"reward.txt": text})
                self.assertEqual(o.terminal, "failure")
        for f in self.logs.iterdir():
            f.unlink()
        self.assertEqual(self.grade({"reward.txt": "2"}).flags, ("reward_out_of_range",))

    def test_missing_reward(self):
        o = self.grade()
        self.assertEqual((o.terminal, o.flags), ("failure", ("no_reward_file",)))

    def test_reward_json(self):
        self.assertEqual(self.grade({"reward.json": '{"reward": 1.0}'}).terminal, "success")

    def test_reward_json_bad(self):
        self.assertEqual(self.grade({"reward.json": '{"reward": true}'}).terminal, "failure")

    def test_symlinked_reward_refused(self):
        target = Path(self._td.name) / "forged"
        target.write_text("1")
        os.symlink(target, self.logs / "reward.txt")
        self.assertEqual(self.grade().terminal, "failure")

    def test_ctrf_mismatch(self):
        o = self.grade({"reward.txt": "1", "ctrf.json": '{"results": {"summary": {"tests": 3, "failed": 1}}}'})
        self.assertEqual((o.terminal, o.flags), ("failure", ("reward_ctrf_mismatch",)))
        for f in self.logs.iterdir():
            f.unlink()
        o = self.grade({"reward.txt": "1", "ctrf.json": '{"results": {"summary": {"tests": 3, "failed": 0}}}'})
        self.assertEqual(o.terminal, "success")

    def test_infra_separated(self):
        o = self.grade({"reward.txt": "1"}, run=c.RunRecord(exit_code=None, infra_error="container_start_failed"))
        self.assertEqual(o.terminal, "infra_error")
        o = self.grade(run=c.RunRecord(timed_out=True))
        self.assertEqual(o.terminal, "timeout")


if __name__ == "__main__":
    unittest.main()
