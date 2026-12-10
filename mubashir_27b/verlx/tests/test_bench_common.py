"""Benchmark adapters, shared layer (verlx_harness/bench/common.py). No network; nothing is executed.

All instance data in tests/test_bench_*.py is SYNTHETIC, written for VERL-X in each benchmark's published schema;
none of it is copied from a benchmark.
"""
import os
import tempfile
import unittest
from pathlib import Path

from verlx_harness.bench import common as c

DIG = "sha256:" + "ab" * 32
IMG = f"ghcr.io/example/synthetic-image:v1@{DIG}"


class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name) / "root"
        self.root.mkdir()

    def tearDown(self):
        self._td.cleanup()

    def put(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p


class TestSafeFiles(Tmp):
    def test_reads_regular_file(self):
        self.put("a/b.json", '{"x": 1}')
        self.assertEqual(c.load_records(self.root, "a/b.json"), [{"x": 1}])

    def test_jsonl_and_list(self):
        self.put("r.jsonl", '{"a": 1}\n\n{"a": 2}\n')
        self.put("l.json", '[{"a": 1}]')
        self.assertEqual(len(c.load_records(self.root, "r.jsonl")), 2)
        self.assertEqual(len(c.load_records(self.root, "l.json")), 1)

    def test_refuses_traversal_and_absolute(self):
        self.put("x.json", "{}")
        for rel in ("../x.json", "a/../../x.json", "/etc/passwd", "", "a\x00b"):
            with self.subTest(rel=rel), self.assertRaises(c.BenchError):
                c.safe_read(self.root, rel)

    def test_refuses_symlinked_file(self):
        outside = Path(self._td.name) / "secret.txt"
        outside.write_text("secret")
        os.symlink(outside, self.root / "link.json")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            c.safe_read(self.root, "link.json")

    def test_refuses_symlinked_directory_in_chain(self):
        real = Path(self._td.name) / "real"
        real.mkdir()
        (real / "f.json").write_text("{}")
        os.symlink(real, self.root / "d")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            c.safe_read(self.root, "d/f.json")

    def test_refuses_symlinked_root(self):
        os.symlink(self.root, Path(self._td.name) / "rootlink")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            c.safe_read(Path(self._td.name) / "rootlink", "x")

    def test_size_cap_and_non_regular(self):
        self.put("big.txt", "x" * 100)
        with self.assertRaisesRegex(c.BenchError, "too large"):
            c.safe_read(self.root, "big.txt", max_bytes=10)
        (self.root / "dir").mkdir()
        with self.assertRaises(c.BenchError):
            c.safe_read(self.root, "dir")
        os.mkfifo(self.root / "fifo")
        with self.assertRaises(c.BenchError):
            c.safe_read(self.root, "fifo")

    def test_bad_json_and_non_object(self):
        self.put("bad.json", "{nope")
        self.put("arr.json", "[1, 2]")
        for rel in ("bad.json", "arr.json"):
            with self.subTest(rel=rel), self.assertRaises(c.BenchError):
                c.load_records(self.root, rel)

    def test_walk_tree_refuses_symlink_inside(self):
        self.put("task/a.txt", "a")
        os.symlink("/etc/passwd", self.root / "task" / "p")
        with self.assertRaisesRegex(c.BenchError, "symlink"):
            c.walk_tree(self.root, "task")

    def test_require(self):
        with self.assertRaisesRegex(c.BenchError, "missing"):
            c.require({"a": "x"}, {"a": str, "b": str}, "t")
        with self.assertRaisesRegex(c.BenchError, "type"):
            c.require({"a": 3}, {"a": str}, "t")

    def test_instance_id(self):
        for bad in ("../x", "a/b", "", "a..b", 5, "-x"):
            with self.subTest(bad=bad), self.assertRaises(c.BenchError):
                c.check_instance_id(bad)
        self.assertEqual(c.check_instance_id("org__repo-123"), "org__repo-123")


class TestImagesAndPlans(unittest.TestCase):
    def test_image_ref_needs_digest(self):
        for bad in ("ubuntu:22.04", "ghcr.io/x/y:latest", "x@sha256:abc", f"X/Y@{DIG}", "", None,
                    f"x:tag@{DIG}\n", "docker://x@" + DIG):
            with self.subTest(bad=bad), self.assertRaises(c.BenchError):
                c.check_image_ref(bad)
        for ok in (IMG, f"swebench/sweb.eval.x86_64.a_1776_b-1@{DIG}", f"localhost:5000/x@{DIG}"):
            self.assertEqual(c.check_image_ref(ok), ok)

    def base(self, **kw):
        args = dict(benchmark="b", instance_id="t1", phase="grade", image=IMG, sif_dir="/scratch/sif",
                    inner_argv=["/bin/true"], mounts=[("/scratch/run/t1", "/work", "ro")])
        args.update(kw)
        return c.build_plan(**args)

    def test_network_off_by_default(self):
        p = self.base()
        self.assertEqual(p.network, "none")
        i = p.argv.index("--network")
        self.assertEqual(p.argv[i + 1], "none")
        self.assertFalse(p.login_node_ok)
        self.assertEqual(p.build_argv, ("apptainer", "build", p.sif, f"docker://{IMG}"))
        self.assertIn("--containall", p.argv)
        self.assertIn("--no-privs", p.argv)
        self.assertIsNone(p.excluded)

    def test_task_network_without_permission_is_excluded_and_off(self):
        p = self.base(task_network="public")
        self.assertEqual(p.network, "none")
        self.assertIn("network", p.excluded)
        self.assertIn("--network", p.argv)

    def test_network_with_permission_needs_approval(self):
        p = self.base(task_network="public", allow_network=True)
        self.assertEqual(p.network, "public")
        self.assertIn("network", p.needs_owner_approval)
        self.assertNotIn("--network", p.argv)

    def test_gpu(self):
        p = self.base(gpus=1)
        self.assertEqual(p.gpus, 0)
        self.assertNotIn("--nv", p.argv)
        self.assertIn("GPU", p.excluded)
        p = self.base(gpus=1, allow_gpu=True)
        self.assertIn("--nv", p.argv)
        self.assertIn("gpu", p.needs_owner_approval)

    def test_refusals(self):
        with self.assertRaises(c.BenchError):
            self.base(image="ubuntu:22.04")
        with self.assertRaises(c.BenchError):
            self.base(mounts=[("relative", "/work", "ro")])
        with self.assertRaises(c.BenchError):
            self.base(mounts=[("/a:b", "/work", "ro")])
        with self.assertRaises(c.BenchError):
            self.base(mounts=[("/a", "/work", "rwx")])
        with self.assertRaises(c.BenchError):
            self.base(env={"bad-key": "1"})
        with self.assertRaises(c.BenchError):
            self.base(sif_dir="rel")
        p = self.base()
        with self.assertRaises(c.BenchError):
            c.ExecutionPlan(**{**p.__dict__, "login_node_ok": True})
        with self.assertRaises(c.BenchError):
            c.ExecutionPlan(**{**p.__dict__, "network": "public"})

    def test_overlay_replaces_tmpfs(self):
        p = self.base(overlay="/scratch/run/ov.img")
        self.assertIn("--overlay", p.argv)
        self.assertNotIn("--writable-tmpfs", p.argv)
        self.assertIsInstance(p.to_json()["argv"], list)


class TestOutcomes(unittest.TestCase):
    def test_infra_and_answer_text(self):
        o = c.infra_outcome(c.RunRecord(infra_error="image_missing"))
        self.assertEqual(o.terminal, "infra_error")
        self.assertFalse(o.success)
        self.assertIsNone(c.infra_outcome(c.RunRecord()))
        self.assertEqual(c.answer_text("<think>x</think>ans"), "ans")
        self.assertEqual(c.answer_text("<think>never closed BEGIN PATCH"), "")


if __name__ == "__main__":
    unittest.main()
