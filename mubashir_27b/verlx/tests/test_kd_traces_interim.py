"""Phase 5.9 defect S8: opt-in INTERIM trace ledger over declared slices (tools/kd_traces.py ledger --interim-slices).
CPU only, no network: `transformers` is stubbed through sys.modules (no real tokenizer), the fixtures are tiny temp
files in the shapes cmd_inputs / drivers.generate / kd_grade / kd_pool write, and nothing is executed."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import kd_traces  # noqa: E402
from verlx_harness.kd import student_traces as ST  # noqa: E402

NL = 6
CUE = [11, 12]
N_SLICES = 4            # 2 problems per slice: 8 problems; the interim subset is slices 0 and 1 (as SG-2 S1)
POLICY = {"frozen": True, "think_budget": 10240}


def gen_row(pid, rep=1, *, nat=True, forced=False, think=12, error=None):
    out = [7, NL] * (think // 2) + ([5] if nat else CUE if forced else []) + [8, 9, 3]
    return {"item_id": pid, "repeat": rep, "n_prompt_tokens": 4, "prompt_sha256": "p" + pid, "error": error,
            "meta": {"seed": 100 + rep, "output_token_ids": out,
                     "sdgen": {"closed_naturally": nat, "forced": forced, "think_tokens": think, "answer_tokens": 3,
                               "finish": "stop"}}}


def pool_row(r):
    out = r["meta"]["output_token_ids"]
    t = r["meta"]["sdgen"]["think_tokens"]
    return {"example_id": ST.rollout_id(r), "problem_id": r["item_id"], "ids": [1, 2, 3, 4] + list(out),
            "prompt_len": 4, "think_start": 4, "score_from": 4, "verified_stop": 4 + t, "close_pos": 4 + t,
            "stop_kind": "natural", "answer_ids": [8, 9, 3]}


def verdict(r, passed=True):
    return {"candidate_id": ST.rollout_id(r), "problem_id": r["item_id"], "passed": passed,
            "verdict": "success" if passed else "failure", "tests_sha256": "t", "sandbox_record_sha256": "rec",
            "answer_sha256": "a", "evidence_sha256": "e"}


class FakeTok:
    def __len__(self):
        return 16

    def decode(self, ids):
        return "\n" if list(ids) == [NL] else "x"


class FakeAuto:
    @classmethod
    def from_pretrained(cls, path, **kw):
        return FakeTok()


def identity(prompts, seed=7, policy=POLICY):
    return {"kind": "rollout", "arm": "T0", "policy": policy, "seed": seed, "repeats": [1], "adapter": None,
            "synthetic": False, "evaluation": None,
            "prompts_sha256": kd_traces.sha(json.dumps([[p["item_id"], p["prompt_sha256"]] for p in prompts]))}


class Fixture:
    """W (as cmd_inputs writes it, digests included), one generation dir per slice, and a verdicts + pool pair
    restricted to any set of slices (the grade job builds the pool from exactly the merged generation dirs)."""

    def __init__(self, root, n_slices=N_SLICES, per_slice=2):
        self.root = Path(root)
        self.w = self.root / "W"
        self.w.mkdir()
        pids = [f"p{i}" for i in range(n_slices * per_slice)]
        prompts = [{"item_id": p, "prompt": f"solve {p}", "prompt_sha256": "p" + p} for p in pids]
        kd_traces.wj(self.w / "prompts.jsonl", prompts)
        self.slices = {i: prompts[i::n_slices] for i in range(n_slices)}
        for i, ps in self.slices.items():
            kd_traces.wj(self.w / f"prompts-{i}.jsonl", ps)
        (self.w / "lcb_problems.jsonl").write_text('{"question_id": "none"}\n')
        files = sorted(f.name for f in self.w.iterdir() if f.is_file())
        self.meta = {"kind": "kd-trace-inputs-v1", "slices": n_slices, "n_problems": len(pids),
                     "template_sha256": "tmpl", "isolation_self_digest": "iso",
                     "roles": {p: ("val" if p == "p1" else "train") for p in pids},
                     "files": {f: kd_traces.sha_file(self.w / f) for f in files}}
        (self.w / "TRACE_INPUTS.json").write_text(json.dumps(self.meta, indent=1, sort_keys=True))
        self.rows, self.gens = {}, {}
        for i, ps in self.slices.items():
            g = self.root / f"gen-{i}"
            g.mkdir()
            self.rows[i] = [gen_row(p["item_id"]) for p in ps]
            kd_traces.wj(g / "generations-r1.jsonl", self.rows[i])
            self.write_run(g, identity(ps), job=1000 + i)
            self.gens[i] = g
        self.n_out = 0

    @staticmethod
    def write_run(g, ident, job=1):
        (Path(g) / "run.json").write_text(json.dumps({"identity": ident, "job": job, "finished_at": 1.0,
                                                      "stats": {"errors": 0, "memory_stop": None}}))

    def grade(self, slice_ids):
        rows = [r for i in slice_ids for r in self.rows[i]]
        kd_traces.wj(self.root / "verdicts.jsonl", [verdict(r) for r in rows])
        kd_traces.wj(self.root / "pool.jsonl", [pool_row(r) for r in rows])

    def argv(self, gen_dirs, out=None, interim=None):
        self.n_out += 1
        out = out or (self.root / f"out{self.n_out}")
        argv = ["ledger", "--work", str(self.w), "--gen", ",".join(str(g) for g in gen_dirs),
                "--verdicts", str(self.root / "verdicts.jsonl"), "--pool", str(self.root / "pool.jsonl"),
                "--tokenizer", "stub-tokenizer", "--sandbox-record-sha", "rec", "--code-commit", "abc",
                "--out", str(out)]
        if interim is not None:
            argv += ["--interim-slices", interim]
        return argv, Path(out)

    def run(self, gen_dirs, out=None, interim=None):
        """(rc, out dir, stdout line)."""
        argv, out = self.argv(gen_dirs, out, interim)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = kd_traces.main(argv)
        return rc, out, json.loads(buf.getvalue().strip().splitlines()[-1])


class HelperTests(unittest.TestCase):
    """The pure helpers, directly."""

    def test_parse_interim_slices(self):
        P = kd_traces.parse_interim_slices
        self.assertIsNone(P(None, 8))
        self.assertEqual(P("0,1", 8), [0, 1])
        self.assertEqual(P("1, 0", 8), [0, 1])
        self.assertEqual(P("7", 8), [7])
        for spec, n, msg in (("", 8, "comma-separated"), ("0,", 8, "comma-separated"), ("a", 8, "integers"),
                             ("0,0", 8, "more than once"), ("0,8", 8, "outside range"), ("-1", 8, "outside range"),
                             ("0,1,2,3,4,5,6,7", 8, "every slice"), ("3,1,2,0", 4, "every slice")):
            with self.assertRaisesRegex(SystemExit, msg):
                P(spec, n)

    def test_bind_final_msgs(self):
        B = kd_traces.bind_slices
        self.assertEqual(B([1, 0], 2), [1, 0])
        with self.assertRaises(SystemExit) as c:
            B([0, 1], 8)
        self.assertEqual(str(c.exception), "refusing: 2 generation dir(s) for 8 slice(s)")
        with self.assertRaises(SystemExit) as c:
            B([0, None], 2)
        self.assertEqual(str(c.exception),
                         "refusing: generation dirs do not match the prompt slices one to one ([0, None])")
        with self.assertRaises(SystemExit) as c:
            B([0, 0], 2)
        self.assertEqual(str(c.exception), "refusing: generation dirs do not match the prompt slices one to one ([0, 0])")

    def test_bind_interim(self):
        B = kd_traces.bind_slices
        self.assertEqual(B([1, 0], 8, [0, 1]), [1, 0])
        self.assertEqual(B([5], 8, [5]), [5])
        with self.assertRaisesRegex(SystemExit, "undeclared slice"):
            B([0, 2], 8, [0, 1])
        with self.assertRaisesRegex(SystemExit, "undeclared slice"):
            B([0, 1, 2], 8, [0, 1])
        with self.assertRaisesRegex(SystemExit, "no prompt slice"):
            B([0, None], 8, [0, 1])
        with self.assertRaisesRegex(SystemExit, "1 generation dir\\(s\\) for 2 declared"):
            B([0], 8, [0, 1])
        with self.assertRaisesRegex(SystemExit, "one to one"):
            B([0, 0], 8, [0, 1])
        with self.assertRaisesRegex(SystemExit, "3 generation dir\\(s\\) for 2 declared"):
            B([0, 1, 1], 8, [0, 1])


class LedgerEndToEnd(unittest.TestCase):
    """cmd_ledger with stubbed transformers and tiny fixtures."""

    def setUp(self):
        self._saved = sys.modules.get("transformers")
        sys.modules["transformers"] = types.SimpleNamespace(AutoTokenizer=FakeAuto)
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self._tmp.name)

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = self._saved
        self._tmp.cleanup()

    def gens(self, *ids):
        return [self.fx.gens[i] for i in ids]

    def test_default_partial(self):
        self.fx.grade([0, 1])
        with self.assertRaises(SystemExit) as c:
            self.fx.run(self.gens(0, 1))
        self.assertEqual(str(c.exception), "refusing: 2 generation dir(s) for 4 slice(s)")
        argv, out = self.fx.argv(self.gens(0, 1))
        self.assertFalse(out.exists())

    def test_interim_subset_labels(self):
        self.fx.grade([0, 1])
        rc, out, line = self.fx.run(self.gens(1, 0), interim="1,0")
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(f.name for f in out.iterdir()),
                         ["INTERIM.candidates.jsonl", "INTERIM.json", "INTERIM.trace_ledger.jsonl",
                          "INTERIM.trace_summary.json"])
        for f in kd_traces.FINAL_OUTPUTS:
            self.assertFalse((out / f).exists())
        s = json.loads((out / "INTERIM.trace_summary.json").read_text())
        led = kd_traces.rj(out / "INTERIM.trace_ledger.jsonl")
        cands = kd_traces.rj(out / "INTERIM.candidates.jsonl")
        ST.verify_summary(s, led)                                   # sealed after relabelling
        self.assertEqual((s["interim"], s["interim_slices"]), (True, [0, 1]))
        self.assertEqual(s["kind"], ST.LEDGER_KIND + "-INTERIM")
        self.assertEqual((s["provenance"]["interim"], s["provenance"]["interim_slices"],
                          s["provenance"]["slices_total"]), (True, [0, 1], 4))
        self.assertEqual(sorted(s["provenance"]["interim_prompt_files"]), ["prompts-0.jsonl", "prompts-1.jsonl"])
        self.assertEqual(s["candidates_sha256"], kd_traces.sha_file(out / "INTERIM.candidates.jsonl"))
        # planned = the declared slices only: 4 of the 8 problems, none unstarted
        self.assertEqual((s["planned_problems"], s["unstarted_or_censored"], s["rollouts"]), (4, [], 4))
        self.assertEqual((line["interim"], line["interim_slices"], line["planned_problems"]), (True, [0, 1], 4))
        self.assertEqual(len(led), 4)
        self.assertEqual(len(cands), 4)
        for r in led + cands:
            self.assertEqual((r["interim"], r["interim_slices"]), (True, [0, 1]))
        self.assertEqual(ST.check_student_rows(cands, led), [])
        self.assertEqual({c["problem_id"]: c["role"] for c in cands}["p1"], "val")
        m = json.loads((out / "INTERIM.json").read_text())
        self.assertEqual((m["interim"], m["interim_slices"], m["slices_total"]), (True, [0, 1], 4))
        self.assertEqual(m["summary_self_digest"], s["self_digest"])
        for f, h in m["files"].items():
            self.assertEqual(kd_traces.sha_file(out / f), h)
        # a tampered summary no longer verifies: the label is inside the seal
        with self.assertRaisesRegex(ST.TraceError, "self_digest"):
            ST.verify_summary(dict(s, interim_slices=[0, 1, 2]), led)
        with self.assertRaisesRegex(ST.TraceError, "self_digest"):
            ST.verify_summary(dict(s, interim=False), led)

    def test_interim_undeclared(self):
        self.fx.grade([0, 1, 2])
        with self.assertRaisesRegex(SystemExit, "undeclared slice\\(s\\) \\[2\\]"):
            self.fx.run(self.gens(0, 1, 2), interim="0,1")
        with self.assertRaisesRegex(SystemExit, "undeclared slice\\(s\\) \\[2\\]"):
            self.fx.run(self.gens(0, 2), interim="0,1")
        self.fx.grade([0, 1])
        with self.assertRaisesRegex(SystemExit, "2 generation dir\\(s\\) for 3 declared"):
            self.fx.run(self.gens(0, 1), interim="0,1,2")
        with self.assertRaisesRegex(SystemExit, "1 generation dir\\(s\\) for 2 declared"):
            self.fx.run(self.gens(0), interim="0,1")
        # a dir whose prompts_sha256 binds to no slice (foreign or edited prompts)
        alien = self.fx.root / "gen-alien"
        shutil.copytree(self.fx.gens[1], alien)
        self.fx.write_run(alien, dict(identity(self.fx.slices[1]), prompts_sha256="f" * 64), job=1)
        with self.assertRaisesRegex(SystemExit, "no prompt slice"):
            self.fx.run([self.fx.gens[0], alien], interim="0,1")
        # the same slice twice is not one to one
        twin = self.fx.root / "gen-twin"
        shutil.copytree(self.fx.gens[0], twin)
        with self.assertRaisesRegex(SystemExit, "one to one"):
            self.fx.run([self.fx.gens[0], twin], interim="0,1")

    def test_interim_bad_lists(self):
        self.fx.grade([0, 1])
        for spec, msg in (("0,0", "more than once"), ("0,4", "outside range"), ("", "comma-separated"),
                          ("x", "integers"), ("0,1,2,3", "every slice")):
            with self.assertRaisesRegex(SystemExit, msg):
                self.fx.run(self.gens(0, 1), interim=spec)

    def test_interim_policy_seed(self):
        self.fx.grade([0, 1])
        g = self.fx.gens[1]
        self.fx.write_run(g, identity(self.fx.slices[1], seed=8), job=1001)
        with self.assertRaisesRegex(SystemExit, "different policies or seeds"):
            self.fx.run(self.gens(0, 1), interim="0,1")
        self.fx.write_run(g, identity(self.fx.slices[1], policy=dict(POLICY, think_budget=1)), job=1001)
        with self.assertRaisesRegex(SystemExit, "different policies or seeds"):
            self.fx.run(self.gens(0, 1), interim="0,1")

    def test_interim_out_dir(self):
        self.fx.grade([0, 1])
        out = self.fx.root / "ledger"
        out.mkdir()
        (out / "trace_summary.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "final ledger output"):
            self.fx.run(self.gens(0, 1), out=out, interim="0,1")
        self.assertFalse((out / "INTERIM.json").exists())

    def test_final_path_unchanged(self):
        self.fx.grade([0, 1, 2, 3])
        rc, out, line = self.fx.run(self.gens(0, 1, 2, 3))
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(f.name for f in out.iterdir()), sorted(kd_traces.FINAL_OUTPUTS))
        s = json.loads((out / "trace_summary.json").read_text())
        led = kd_traces.rj(out / "trace_ledger.jsonl")
        cands = kd_traces.rj(out / "candidates.jsonl")
        ST.verify_summary(s, led)
        self.assertEqual(s["kind"], ST.LEDGER_KIND)
        for d in [s, s["provenance"], line] + led + cands:
            self.assertNotIn("interim", d)
            self.assertNotIn("interim_slices", d)
        self.assertEqual(list(line), ["planned_problems", "rollouts", "termination", "graded", "passed", "eligible",
                                      "by_termination", "verdicts", "reasons", "unstarted_or_censored"])
        self.assertEqual((s["planned_problems"], s["rollouts"], s["unstarted_or_censored"]), (8, 8, []))
        self.assertEqual(s["provenance"]["prompts_sha256"], self.fx.meta["files"]["prompts.jsonl"])
        # final-mode refusals keep their messages
        with self.assertRaises(SystemExit) as c:
            self.fx.run(self.gens(0, 1, 2))
        self.assertEqual(str(c.exception), "refusing: 3 generation dir(s) for 4 slice(s)")
        twin = self.fx.root / "gen-twin"
        shutil.copytree(self.fx.gens[0], twin)
        with self.assertRaises(SystemExit) as c:
            self.fx.run([self.fx.gens[0], twin, self.fx.gens[2], self.fx.gens[3]])
        self.assertEqual(str(c.exception),
                         "refusing: generation dirs do not match the prompt slices one to one ([0, 0, 2, 3])")
        self.fx.write_run(self.fx.gens[3], identity(self.fx.slices[3], seed=8), job=1003)
        with self.assertRaises(SystemExit) as c:
            self.fx.run(self.gens(0, 1, 2, 3))
        self.assertEqual(str(c.exception), "refusing: the rollout slices used different policies or seeds")

    def test_interim_planned(self):
        """planned covers the declared slices only, so undeclared slices never count as unstarted."""
        self.fx.grade([0, 1])
        # a final ledger cannot be built from 2 of 4 slices at all; the same subset in interim mode plans 4, not 8
        _, out, line = self.fx.run(self.gens(0, 1), interim="0,1")
        self.assertEqual(line["unstarted_or_censored"], [])
        self.assertEqual(line["planned_problems"], 4)
        self.assertEqual(len(kd_traces.rj(self.fx.w / "prompts.jsonl")), 8)


if __name__ == "__main__":
    unittest.main()
