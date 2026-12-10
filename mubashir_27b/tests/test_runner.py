"""Runner: resumability, interruption recovery, duplicate prevention, corruption handling,
configuration/dataset mismatch, locking, sharding and failure handling."""
import json
import os
import socket
import subprocess
import sys
import unittest
from unittest import mock

from ultron_eval import runner
from ultron_eval.backends import Generation
from ultron_eval.backends.fake import FakeBackend
from ultron_eval.runner import RunError, all_records, run
from ultron_eval.store import StoreError, append_records, read_records
from ultron_eval.suite import SuiteError

from .fixtures import ALL_OUTCOMES_MODEL, REPO, load_cfg, mini_suite, outcome_view, tmpdir

QUIET = {"log": lambda *_: None}


def go(out, model=None, gen=None, suite=None, **kw):
    kw.setdefault("split", "dev")
    kw.setdefault("batch_size", 4)
    return run(suite or mini_suite(), out, model or ALL_OUTCOMES_MODEL, gen or load_cfg("gen", "N"),
               **kw, **QUIET)


def shard_file(out):
    gdir = os.path.join(out, "generations")
    return os.path.join(gdir, sorted(os.listdir(gdir))[0])


class TestRunnerBasics(unittest.TestCase):
    def test_complete_run_then_noop_resume(self):
        out = os.path.join(tmpdir(), "run")
        s1 = go(out)
        self.assertEqual(s1["planned_in_shard"], 30)
        self.assertIn(s1["status"], ("complete", "complete_with_errors"))
        before = open(shard_file(out), "rb").read()
        calls = []
        with mock.patch.object(FakeBackend, "generate", lambda self, reqs: calls.append(reqs)):
            s2 = go(out)
        self.assertEqual(calls, [])                       # nothing re-generated
        self.assertEqual(s2["generated"], 0)
        self.assertEqual(open(shard_file(out), "rb").read(), before)

    def test_every_item_has_exactly_one_terminal_or_exhausted_errors(self):
        out = os.path.join(tmpdir(), "run")
        go(out, max_attempts=3)
        recs, _ = all_records(out)
        by = {}
        for r in recs:
            by.setdefault(r["item_id"], []).append(r)
        self.assertEqual(len(by), 30)
        for iid, rs in by.items():
            terminal = [r for r in rs if r["status"] != "error"]
            self.assertLessEqual(len(terminal), 1, iid)
            if not terminal:
                self.assertEqual(len(rs), 3, iid)       # persistent error: max_attempts records
            self.assertEqual([r["attempt"] for r in rs], list(range(1, len(rs) + 1)))

    def test_transient_errors_are_retried_in_the_same_session(self):
        out = os.path.join(tmpdir(), "run")
        go(out)
        fb = FakeBackend(ALL_OUTCOMES_MODEL, load_cfg("gen", "N"), {
            "suite": runner.Suite(mini_suite()), "split": "dev", "variants": True,
            "items": runner.Suite(mini_suite()).items("dev")})
        recs, _ = all_records(out)
        transient = [r for r in recs if fb.planned_outcome(r["item_id"]) == "error_transient"]
        self.assertTrue(transient)
        for iid in {r["item_id"] for r in transient}:
            rs = sorted((r for r in transient if r["item_id"] == iid), key=lambda r: r["attempt"])
            self.assertEqual([r["status"] for r in rs], ["error", "completed"])

    def test_batch_size_does_not_change_outcomes_but_is_part_of_identity(self):
        a, b = os.path.join(tmpdir(), "a"), os.path.join(tmpdir(), "b")
        sa, sb = go(a, batch_size=1), go(b, batch_size=7)
        self.assertNotEqual(sa["config_hash"], sb["config_hash"])
        self.assertEqual(outcome_view(all_records(a)[0]), outcome_view(all_records(b)[0]))

    def test_seeds_are_per_item_and_stable(self):
        out = os.path.join(tmpdir(), "run")
        go(out)
        recs, _ = all_records(out)
        gen = load_cfg("gen", "N")
        for r in recs:
            self.assertEqual(r["seed"], runner.item_seed(gen, r["item_id"]))
        self.assertNotEqual(runner.item_seed(gen, "x"), runner.item_seed(dict(gen, arm="T"), "x"))


class TestInterruption(unittest.TestCase):
    def reference(self):
        out = os.path.join(tmpdir(), "ref")
        go(out)
        return outcome_view(all_records(out)[0])

    def test_hard_kill_mid_run_then_resume_matches_uninterrupted(self):
        out = os.path.join(tmpdir(), "run")
        model = os.path.join(tmpdir(), "model.json")
        with open(model, "w") as f:
            json.dump(ALL_OUTCOMES_MODEL, f)
        items = runner.Suite(mini_suite()).items("dev")
        cmd = [sys.executable, "-B", "-m", "ultron_eval.runner", "--suite", mini_suite(),
               "--model", model, "--gen", os.path.join(REPO, "configs", "gen", "N.json"),
               "--split", "dev", "--out", out, "--batch-size", "4"]
        env = dict(os.environ, ULTRON_FAKE_CRASH_AT=items[13]["item_id"])   # inside batch 4
        p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 137, p.stderr)
        partial, _ = all_records(out)
        self.assertTrue(0 < len({r["item_id"] for r in partial}) < 30)
        lock_dir = os.path.join(out, "locks")
        self.assertEqual(len(os.listdir(lock_dir)), 1)      # stale lock left by the killed process
        env.pop("ULTRON_FAKE_CRASH_AT")
        p = subprocess.run([sys.executable, "-B", "-m", "ultron_eval.runner", "--suite",
                            mini_suite(), "--resume", out], cwd=REPO, env=env,
                           capture_output=True, text=True)
        self.assertIn(p.returncode, (0, 75), p.stderr)
        self.assertEqual(os.listdir(lock_dir), [])
        self.assertEqual(outcome_view(all_records(out)[0]), self.reference())
        with open(os.path.join(out, "sessions.jsonl")) as f:
            events = [json.loads(l) for l in f]
        self.assertEqual([e["event"] for e in events], ["start", "start", "end"])
        self.assertIsNotNone(events[1]["lock_broken"])

    def test_keyboard_interrupt_keeps_completed_batches(self):
        out = os.path.join(tmpdir(), "run")
        iid = runner.Suite(mini_suite()).items("dev")[9]["item_id"]
        with mock.patch.dict(os.environ, {"ULTRON_FAKE_INTERRUPT_AT": iid}):
            s = go(out)
        self.assertTrue(s["interrupted"])
        self.assertEqual(s["status"], "interrupted")
        done = {r["item_id"] for r in all_records(out)[0]}
        self.assertEqual(len(done), 8)                       # batches 0 and 1 persisted
        go(out)
        self.assertEqual(outcome_view(all_records(out)[0]), self.reference())

    def test_graceful_stop_signal(self):
        out = os.path.join(tmpdir(), "run")
        calls = {"n": 0}

        def stop():
            calls["n"] += 1
            return calls["n"] > 2
        s = go(out, should_stop=stop)
        self.assertEqual(s["status"], "stopped")
        go(out)
        self.assertEqual(outcome_view(all_records(out)[0]), self.reference())

    def test_torn_final_line_is_moved_aside_and_redone(self):
        out = os.path.join(tmpdir(), "run")
        go(out)
        path = shard_file(out)
        data = open(path, "rb").read()
        lines = data.split(b"\n")[:-1]
        torn = lines[-1][: len(lines[-1]) // 2]
        with open(path, "wb") as f:
            f.write(b"\n".join(lines[:-1]) + b"\n" + torn)
        self.assertEqual(read_records(path)[1], torn)
        go(out)
        self.assertEqual(open(path + ".torn-1", "rb").read(), torn)
        self.assertEqual(outcome_view(all_records(out)[0]), self.reference())


class TestCorruptionAndDuplicates(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(tmpdir(), "run")
        go(self.out)
        self.path = shard_file(self.out)

    def edit_line(self, n, fn):
        lines = open(self.path, encoding="utf-8").read().splitlines()
        lines[n] = fn(lines[n])
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def test_modified_record_detected(self):
        self.edit_line(3, lambda l: l.replace('"status":"completed"', '"status":"timeout"')
                       if '"completed"' in l else l.replace('"attempt":1', '"attempt":2'))
        with self.assertRaisesRegex(StoreError, "checksum"):
            go(self.out)

    def test_garbage_line_in_the_middle_is_fatal(self):
        self.edit_line(2, lambda l: l[:20])
        with self.assertRaisesRegex(StoreError, "unparseable"):
            go(self.out)

    def test_duplicate_terminal_record_is_fatal(self):
        recs, _ = read_records(self.path)
        dup = next(r for r in recs if r["status"] == "completed")
        append_records(self.path, [dict({k: v for k, v in dup.items() if k != "crc"}, session="x")])
        with self.assertRaisesRegex(StoreError, "duplicate outcome"):
            go(self.out)

    def test_record_for_foreign_item_is_fatal(self):
        recs, _ = read_records(self.path)
        foreign = dict({k: v for k, v in recs[0].items() if k != "crc"}, item_id="logic.zebra/dev/L7/000")
        append_records(self.path, [foreign])
        with self.assertRaisesRegex(StoreError, "unplanned"):
            go(self.out)


class TestMismatch(unittest.TestCase):
    def setUp(self):
        self.out = os.path.join(tmpdir(), "run")
        go(self.out)

    def test_generation_config_change(self):
        gen = dict(load_cfg("gen", "N"), max_new_tokens=4096)
        with self.assertRaisesRegex(RunError, r"generation\.max_new_tokens"):
            go(self.out, gen=gen)

    def test_model_revision_change(self):
        with self.assertRaisesRegex(RunError, r"model\.revision"):
            go(self.out, model=dict(ALL_OUTCOMES_MODEL, revision="t2"))

    def test_execution_and_selection_change(self):
        with self.assertRaisesRegex(RunError, r"execution\.batch_size"):
            go(self.out, batch_size=2)
        with self.assertRaisesRegex(RunError, r"suite\.variants"):
            go(self.out, variants=False)
        with self.assertRaisesRegex(RunError, r"suite\.tasks"):
            go(self.out, tasks=["logic.zebra"])

    def test_generation_code_change(self):
        with mock.patch.object(runner, "code_sha256", lambda parts: "f" * 64):
            with self.assertRaisesRegex(RunError, r"code\.generation_code_sha256"):
                go(self.out)

    def test_different_suite_is_a_dataset_mismatch(self):
        with self.assertRaisesRegex(SuiteError, "dataset mismatch"):
            go(self.out, suite=mini_suite(2))

    def test_resume_cli_rejects_wrong_suite(self):
        p = subprocess.run([sys.executable, "-B", "-m", "ultron_eval.runner", "--suite",
                            mini_suite(2), "--resume", self.out], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("dataset mismatch", p.stderr)

    def test_nonempty_foreign_directory_refused(self):
        d = tmpdir()
        open(os.path.join(d, "notes.txt"), "w").close()
        with self.assertRaisesRegex(RunError, "no run.json"):
            go(d)


class TestPolicyAndGuards(unittest.TestCase):
    def test_test_split_requires_approval(self):
        with self.assertRaisesRegex(RunError, "held-out"):
            go(os.path.join(tmpdir(), "r"), split="test")
        s = go(os.path.join(tmpdir(), "r"), split="test", heldout_approval="unit-test fixture")
        self.assertEqual(s["planned_in_shard"], 60)

    def test_invalid_configs(self):
        with self.assertRaisesRegex(RunError, "'revision'"):
            go(os.path.join(tmpdir(), "r"), model={k: v for k, v in ALL_OUTCOMES_MODEL.items() if k != "revision"})
        with self.assertRaisesRegex(RunError, "sampling"):
            go(os.path.join(tmpdir(), "r"), gen=dict(load_cfg("gen", "N"), do_sample=True))
        with self.assertRaisesRegex(RunError, "positive"):
            go(os.path.join(tmpdir(), "r"), batch_size=0)

    def test_unimplemented_gpu_backend(self):
        with self.assertRaisesRegex(NotImplementedError, "not implemented"):
            go(os.path.join(tmpdir(), "r"), model=dict(load_cfg("models", "qwen3.8-27b-nf4"), backend="vllm"))

    def test_real_qwen_config_refused_on_login_node_before_loading(self):
        env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        out = os.path.join(tmpdir(), "r")
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("ultron_eval.backends.hf.HFBackend.__init__", side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(RunError, "Slurm"):
                go(out, model=load_cfg("models", "qwen3.8-27b-nf4"))
        self.assertFalse(os.path.exists(out))             # nothing created, nothing loaded

    def test_gpu_backend_refuses_login_node(self):
        class GpuFake(FakeBackend):
            requires_slurm = True
        env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        with mock.patch.object(runner, "backend_class", lambda kind: GpuFake), \
                mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(RunError, "Slurm"):
                go(os.path.join(tmpdir(), "r"))

    def test_live_lock_blocks_second_writer(self):
        out = os.path.join(tmpdir(), "run")
        go(out)
        lock = os.path.join(out, "locks", "shard-00-of-01.jsonl.lock")
        for holder, should_block in [({"host": socket.gethostname(), "pid": os.getpid()}, True),
                                     ({"host": "<gpu-node>", "pid": 1}, True),
                                     ({"host": socket.gethostname(), "pid": 2 ** 22 + 7}, False)]:
            with open(lock, "w") as f:
                json.dump(holder, f)
            if should_block:
                with self.assertRaisesRegex(RunError, "locked"):
                    go(out)
            else:
                go(out)
                self.assertFalse(os.path.exists(lock))
        with open(lock, "w") as f:
            json.dump({"host": "<gpu-node>", "pid": 1}, f)
        go(out, break_lock=True)


class TestShardsAndBackendFailures(unittest.TestCase):
    def test_shards_partition_and_union_equals_single_run(self):
        single, sharded = os.path.join(tmpdir(), "s"), os.path.join(tmpdir(), "m")
        go(single, batch_size=2)
        a = go(sharded, batch_size=2, shards=2, shard=0)
        b = go(sharded, batch_size=2, shards=2, shard=1)
        self.assertEqual(a["planned_in_shard"] + b["planned_in_shard"], 30)
        self.assertEqual(outcome_view(all_records(single)[0]), outcome_view(all_records(sharded)[0]))
        with self.assertRaisesRegex(RunError, "out of range"):
            go(sharded, batch_size=2, shards=2, shard=2)

    def test_concurrent_shard_launch_on_a_new_run(self):
        out = os.path.join(tmpdir(), "run")
        model = os.path.join(tmpdir(), "model.json")
        with open(model, "w") as f:
            json.dump(ALL_OUTCOMES_MODEL, f)
        cmd = [sys.executable, "-B", "-m", "ultron_eval.runner", "--suite", mini_suite(),
               "--model", model, "--gen", os.path.join(REPO, "configs", "gen", "N.json"),
               "--split", "dev", "--out", out, "--batch-size", "2", "--shards", "2", "--shard"]
        procs = [subprocess.Popen(cmd + [str(i)], cwd=REPO, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for i in (0, 1)]
        for p in procs:
            _, err = p.communicate()
            self.assertIn(p.returncode, (0, 75), err)
        single = os.path.join(tmpdir(), "single")
        go(single, batch_size=2)
        self.assertEqual(outcome_view(all_records(out)[0]), outcome_view(all_records(single)[0]))

    def test_backend_exception_becomes_error_records_then_recovers(self):
        out = os.path.join(tmpdir(), "run")
        real = FakeBackend.generate
        state = {"n": 0}

        def flaky(self, reqs):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("CUDA error: an illegal memory access")
            return real(self, reqs)
        with mock.patch.object(FakeBackend, "generate", flaky):
            go(out, model=load_cfg("models", "fake-oracle70"))
        recs, _ = all_records(out)
        errs = [r for r in recs if r["status"] == "error"]
        self.assertEqual(len(errs), 4)
        self.assertTrue(all("illegal memory access" in r["error"] for r in errs))
        terminal = {r["item_id"] for r in recs if r["status"] != "error"}
        self.assertEqual(len(terminal), 30)

    def test_contract_violation_is_recorded_not_trusted(self):
        out = os.path.join(tmpdir(), "run")
        bad = [lambda self, reqs: reqs and [],                                  # too few results
               lambda self, reqs: [Generation("wrong-id", "stop", "x") for _ in reqs],
               lambda self, reqs: [Generation(r.item_id, "stop", None) for r in reqs],
               lambda self, reqs: [Generation(r.item_id, "finished", "x") for r in reqs]]
        for fn in bad:
            with mock.patch.object(FakeBackend, "generate", fn):
                s = go(os.path.join(tmpdir(), "r"), max_attempts=1)
            self.assertEqual(s["errors_exhausted"], 30)
            self.assertEqual(s["status"], "complete_with_errors")
        go(out)


if __name__ == "__main__":
    unittest.main()
