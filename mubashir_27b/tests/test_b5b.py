"""B5B on CPU: the frozen protocol's plan (integrity + budget), runner arguments, an end-to-end dry
run of slurm/b5b_shard.sbatch (fake model, mini suite, dev) including crash + resume with the same
command, the memory watchdog and the refusals, and the post-evaluation analysis on fake runs."""
import copy
import json
import os
import shutil
import subprocess
import sys
import unittest

from ultron_eval import evaluate, runner
from ultron_eval.provenance import EVALUATOR_CODE, GENERATION_CODE, code_sha256
from ultron_eval.store import read_records
from ultron_eval.suite import Suite

from .fixtures import REPO, mini_suite, tmpdir
from .test_b5a import _exe, deploy_copy

sys.path.insert(0, os.path.join(REPO, "tools"))
try:
    import b5b
finally:
    sys.path.pop(0)

REAL_SUITE = os.environ.get("ULTRON_SUITE_DIR")
B5B_PROTOCOL = os.path.join(REPO, "configs", "b5b", "protocol.json")   # explicit: ignore ULTRON_PROTOCOL


def jload(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


def text(*parts):
    with open(os.path.join(*parts)) as f:
        return f.read()

# GNU-timeout stand-in that forwards SIGTERM to the child (as GNU timeout does) and returns 124
# when the budget expires.
TIMEOUT_FWD = '''#!{python}
import signal, subprocess, sys
a = sys.argv[1:]
while a[0].startswith("--"):
    a = a[1:]
secs = int(a[0].rstrip("s"))
p = subprocess.Popen(a[1:])
signal.signal(signal.SIGTERM, lambda *_: p.send_signal(signal.SIGTERM))
try:
    sys.exit(p.wait(timeout=secs))
except subprocess.TimeoutExpired:
    p.send_signal(signal.SIGTERM)
    p.wait()
    sys.exit(124)
'''

# GPU-venv python stand-in; ULTRON_FAKE_SLOW keeps the runner alive long enough for the watchdog.
PY_GPU = '''#!{python}
import os, sys, time
if os.environ.get("ULTRON_FAKE_SLOW"):
    time.sleep(8)
os.execv(sys.executable, [sys.executable] + sys.argv[1:])
'''

NVSMI = '''#!/bin/sh
case "$*" in
  *noheader*) echo "${FAKE_MIB:-1000}" ;;
  *) echo "name, uuid, memory.total [MiB], memory.used [MiB], driver_version"
     echo "Dry Run GPU, GPU-0, 24576 MiB, 0 MiB, 0.0" ;;
esac
'''


def current_protocol():
    """The real B5B protocol with the CURRENT code hashes. The frozen file pins B5B's own code
    (41b804c7 / ca21bd8b); later milestones change the code, so tests of the machinery use a copy."""
    p = copy.deepcopy(b5b.load_protocol(B5B_PROTOCOL))
    p["generation_code_sha256"] = code_sha256(GENERATION_CODE)
    p["evaluator_code_sha256"] = code_sha256(EVALUATOR_CODE)
    return p


def mini_protocol(suite_dir, model="configs/models/fake-mixed.json"):
    """The real protocol re-targeted at the mini suite and a fake model (structure unchanged)."""
    p = current_protocol()
    p["suite"]["sha256"] = Suite(suite_dir).sha256
    p["model_config"] = model
    p["runs"]["n"]["expected_items"] = p["runs"]["t"]["expected_items"] = 28
    p["runs"]["nv"]["expected_items"] = 48
    return p


class TestProtocol(unittest.TestCase):
    def test_frozen_settings(self):
        p = b5b.load_protocol(B5B_PROTOCOL)
        n, t = (jload(REPO, p["runs"][k]["gen"]) for k in ("n", "t"))
        self.assertEqual((n["enable_thinking"], n["do_sample"], n["max_new_tokens"]), (False, False, 4096))
        self.assertEqual((t["enable_thinking"], t["do_sample"], t["max_new_tokens"]), (True, True, 4096))
        self.assertEqual((p["runs"]["n"]["batch_size"], p["runs"]["t"]["batch_size"], p["runs"]["nv"]["batch_size"]),
                         (4, 1, 4))
        self.assertEqual(p["execution"]["max_attempts"], 1)
        # T-v2 differs from the B5A-validated T v1 only in the cap (and its version number)
        t1 = jload(REPO, "configs/gen/T.json")
        self.assertEqual({k for k in t if t[k] != t1[k]}, {"version", "max_new_tokens"})
        self.assertIn("--nodelist=<gpu-node>", text(REPO, "slurm/b5b_shard.sbatch"))
        self.assertEqual(p["execution"]["slurm"]["nodelist"], "<gpu-node>")

    def test_runargs(self):
        p = b5b.load_protocol(B5B_PROTOCOL)
        a = b5b.runargs(p, "t", 3, "/S", "/R")
        self.assertEqual(a[a.index("--gen") + 1], "configs/gen/T-v2.json")
        self.assertEqual((a[a.index("--batch-size") + 1], a[a.index("--shards") + 1], a[a.index("--shard") + 1]),
                         ("1", "4", "3"))
        self.assertIn("--no-variants", a)
        self.assertEqual(a[a.index("--split") + 1], "test")
        v = b5b.runargs(p, "nv", 1, "/S", "/R")
        self.assertNotIn("--no-variants", v)
        self.assertEqual(v[v.index("--tasks") + 1:], ["logic.knights", "logic.zebra"])
        with self.assertRaises(b5b.B5BError):
            b5b.runargs(p, "n", 2, "/S", "/R")

    def test_plan_on_mini_suite_and_budget_violations(self):
        s = mini_suite()
        res = b5b.plan(s, mini_protocol(s))
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual(res["integrity"]["structural_overlap_with_other_split"], 0)
        self.assertEqual([x["items"] for x in res["runs"]["t"]["shards"]], [7, 7, 7, 7])
        p = mini_protocol(s)
        p["runs"]["n"]["runner_budget_s"] = 100            # worst case 2 batches x 600 s > 100 s
        p["runs"]["t"]["time_limit"] = "00:10:00"          # setup + budget + grace > limit
        p["runs"]["nv"]["batch_size"] = 8
        probs = " ".join(b5b.plan(s, p)["problems"])
        self.assertIn("n/0: worst case", probs)
        self.assertIn("t: setup + budget + grace", probs)
        self.assertIn("batch size 8 is forbidden", probs)
        p = mini_protocol(s)
        p["suite"]["sha256"] = "0" * 64
        with self.assertRaises(Exception):
            b5b.plan(s, p)

    @unittest.skipUnless(REAL_SUITE, "set ULTRON_SUITE_DIR to the real suite")
    def test_frozen_b5b_protocol_refuses_drifted_code(self):
        frozen = b5b.load_protocol(B5B_PROTOCOL)
        if frozen["generation_code_sha256"] == code_sha256(GENERATION_CODE):
            self.skipTest("code is still B5B's")
        probs = " ".join(b5b.plan(REAL_SUITE, frozen)["problems"])
        self.assertIn("generation code", probs)

    @unittest.skipUnless(REAL_SUITE, "set ULTRON_SUITE_DIR to the real suite")
    def test_plan_on_the_real_suite(self):
        res = b5b.plan(REAL_SUITE, current_protocol())
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual((res["runs"]["n"]["n_items"], res["runs"]["t"]["n_items"], res["runs"]["nv"]["n_items"]),
                         (210, 210, 300))
        self.assertEqual(res["runs"]["n"]["item_set_sha256"], res["runs"]["t"]["item_set_sha256"])
        self.assertLessEqual(res["primary_time_limit_gpu_h"], 42)


@unittest.skipUnless(shutil.which("bash"), "bash required")
class TestShardJobDryRun(unittest.TestCase):
    def setUp(self):
        self.root, self.code = deploy_copy()
        bin_ = os.path.join(self.root, "bin")
        _exe(os.path.join(bin_, "timeout"), TIMEOUT_FWD.format(python=sys.executable))
        _exe(os.path.join(bin_, "nvidia-smi"), NVSMI)
        _exe(os.path.join(bin_, "python-gpu"), PY_GPU.format(python=sys.executable))
        self.runs = os.path.join(tmpdir(), "b5b")
        self.n_jobs = 0
        with open(os.path.join(self.code, "configs", "b5b", "protocol-test.json"), "w") as f:
            json.dump(current_protocol(), f)

    def job(self, run, shard, **env):
        self.n_jobs += 1
        e = dict(os.environ, PATH=os.path.join(self.root, "bin") + os.pathsep + os.environ["PATH"],
                 ULTRON_CODE=self.code, B5B_PY=os.path.join(self.root, "bin", "python-gpu"),
                 B5B_SPY=sys.executable, B5B_SUITE=mini_suite(), B5B_RUNS_ROOT=self.runs,
                 B5B_RUN=run, B5B_SHARD=str(shard), B5B_DRYRUN="1",
                 ULTRON_PROTOCOL="configs/b5b/protocol-test.json",
                 B5B_MODEL_CFG="configs/models/fake-oracle70.json",
                 ULTRON_MODEL_ROOT=os.path.join(self.root, "models"), CUDA_VISIBLE_DEVICES="dry-run",
                 SLURM_JOB_ID=f"dry{self.n_jobs}")
        e.update(env)
        return subprocess.run(["bash", os.path.join(self.code, "slurm", "b5b_shard.sbatch")], env=e,
                              capture_output=True, text=True, timeout=600)

    def records(self, run):
        out = []
        gdir = os.path.join(self.runs, run, "generations")
        for name in sorted(os.listdir(gdir)):
            out += read_records(os.path.join(gdir, name))[0]
        return out

    def side(self, pattern):
        jobs = os.path.join(self.runs, "jobs")
        return [os.path.join(jobs, d) for d in sorted(os.listdir(jobs)) if pattern in d]

    def test_all_shards_complete_and_crash_resume_never_duplicates(self):
        crash_id = Suite(mini_suite()).items("dev", variants=False)[2]["item_id"]   # shard 0, batch 0
        r = self.job("n", 0, ULTRON_FAKE_CRASH_AT=crash_id, B5B_TAG="a")
        self.assertNotEqual(r.returncode, 0, r.stdout[-2000:])
        r = self.job("n", 0, B5B_TAG="b")                         # same command resumes
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        r = self.job("n", 1)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        for s in range(4):
            r = self.job("t", s)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        for run_name, want in (("n", 14), ("t", 14)):
            recs = self.records(run_name)
            ids = [x["item_id"] for x in recs]
            self.assertEqual(len(ids), len(set(ids)), "an item was generated twice")
            self.assertEqual(len(ids), want)
            spec = jload(self.runs, run_name, "run.json")["spec"]
            self.assertEqual(spec["suite"]["split"], "dev")
        sides = self.side("-n-s0")
        self.assertEqual(len(sides), 2)
        res = jload(sides[-1], "result.json")
        self.assertEqual((res["rc"], res["watchdog_fired"]), (0, False))
        self.assertEqual(res["runner_summary"]["status"], "complete")
        hashes = jload(sides[-1], "model-hashes.json")
        self.assertEqual(hashes["n_match"], 32)
        self.assertIn("configs/b5b/protocol-test.json", text(sides[-1], "inputs.sha256"))

    def test_watchdog_stops_the_shard_gracefully(self):
        r = self.job("t", 0, FAKE_MIB="23000", ULTRON_FAKE_SLOW="1")
        side = self.side("-t-s0")[0]
        res = jload(side, "result.json")
        self.assertTrue(res["watchdog_fired"], r.stdout[-2000:])
        self.assertNotEqual(res["rc"], 0)
        self.assertIn("SIGTERM", text(side, "watchdog.txt"))

    def test_refusals(self):
        r = self.job("n", 0, B5B_DRYRUN="0", SLURM_JOB_ID="x1")          # model override outside dry run
        self.assertEqual(r.returncode, 2)
        self.assertIn("dry-run-only", r.stdout)
        r = self.job("zz", 0)
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown run", r.stdout)
        r = self.job("n", 5)
        self.assertEqual(r.returncode, 2)
        with open(os.path.join(self.code, "ultron_eval", "backends", "hf.py"), "a") as f:
            f.write("\n# drift\n")
        r = self.job("n", 0)
        self.assertEqual(r.returncode, 2)
        self.assertIn("generation code", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.runs, "n")))

    def test_time_limit_must_match_the_protocol(self):
        stub = os.path.join(self.root, "bin", "scontrol")
        _exe(stub, "#!/bin/sh\necho 'JobId=1 TimeLimit=08:00:00 Partition=<partition>'\n")
        r = self.job("n", 0, B5B_DRYRUN="0", B5B_MODEL_CFG="")
        self.assertEqual(r.returncode, 2)
        self.assertIn("time limit '08:00:00' != protocol 04:55:00", r.stdout)


class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = mini_suite()
        cls.proto = mini_protocol(cls.suite)
        cls.root = os.path.join(tmpdir(), "b5b")
        model = jload(REPO, "configs/models/fake-mixed.json")
        for name in ("n", "t", "nv"):
            r = cls.proto["runs"][name]
            gen = jload(REPO, r["gen"])
            for s in range(r["shards"]):
                runner.run(cls.suite, os.path.join(cls.root, name), model, gen, "test", tasks=r["tasks"],
                           variants=r["variants"], batch_size=r["batch_size"], shards=r["shards"], shard=s,
                           max_attempts=1, heldout_approval=cls.proto["approval"], log=lambda *_: None)
            evaluate.evaluate(os.path.join(cls.root, name), cls.suite, b=200, log=lambda *_: None)
        cls.a = b5b.analyze(cls.root, cls.suite, proto=cls.proto, bootstrap=200)

    def test_no_problems_and_status_taxonomy_accounts_for_every_item(self):
        self.assertEqual(self.a["problems"], [])
        for name, want in (("n", 28), ("t", 28), ("nv", 48)):
            sc = self.a["runs"][name]["status_counts"]
            self.assertEqual(sum(sc.values()), want, sc)
            self.assertTrue(set(sc) <= {"COMPLETED", "TRUNCATED", "FAILED", "SKIPPED"})
        self.assertIn("FAILED", self.a["runs"]["n"]["status_counts"])      # fake-mixed errors/timeouts

    def test_truncation_and_paired_tables(self):
        for t, b in self.a["runs"]["n"]["tasks"].items():
            tr = b["truncation"]
            self.assertEqual(tr["truncated"], round(b["truncation_rate"] * b["n"]))
            self.assertLessEqual(tr["accuracy_if_truncation_fails"], b["accuracy"])
            self.assertEqual(sum(c["n"] for c in b["by_level"].values()), b["n"])
        p = self.a["paired_t_vs_n"]
        self.assertEqual(set(p["tasks"]), set(self.a["runs"]["n"]["tasks"]))
        cells = p["by_level"]
        self.assertEqual(sum(sum(c.values()) for c in cells.values()), 28)
        self.assertIn("truncated_inside_thinking", self.a["thinking"])

    def test_nv_consistency_and_batch_composition(self):
        bc = self.a["batch_composition_n_vs_nv"]
        self.assertEqual(bc["shared_items"], 16)
        # the fake model is batch-invariant, so every shared item must agree
        self.assertEqual(bc["same_correctness"], 16)
        cons = self.a["consistency_nv"]
        self.assertEqual(set(cons), {"logic.knights", "logic.zebra"})
        for c in cons.values():
            self.assertLessEqual(c["complete_groups"], c["groups_total"])

    def test_tampered_or_duplicated_runs_are_reported(self):
        root = os.path.join(tmpdir(), "copy")
        shutil.copytree(self.root, root)
        g = os.path.join(root, "t", "generations")
        f = os.path.join(g, sorted(os.listdir(g))[0])
        with open(f) as fh:
            first = fh.readline()
        with open(f, "a") as fh:                                   # a duplicated attempt record
            fh.write(first)
        p = copy.deepcopy(self.proto)
        p["runs"]["n"]["batch_size"] = 2                           # n no longer matches the protocol
        a = b5b.analyze(root, self.suite, proto=p, bootstrap=50)
        joined = " ".join(a["problems"])
        self.assertIn("t: duplicate outcome", joined)
        self.assertIn("n: config hash", joined)


if __name__ == "__main__":
    unittest.main()
