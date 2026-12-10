"""tools/kd_sg2_plan.py (SG-2 trace-generation plan, B-4) and kd_traces.py inputs --statements (public-only preview).
Synthetic ids / statements only; the SG-1 reproduction runs only where the real data is present."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import kd_sg2_plan as P  # noqa: E402


def row(i, role, contest):
    return {"example_id": f"cc:train:{i}#nat0", "problem_id": f"cc:train:{i}", "role": role, "ids": [1, 2, 3],
            "score_from": 1, "_c": str(contest)}


class Planning(unittest.TestCase):
    def setUp(self):
        self.rows = ([row(i, "val", 100 + i) for i in range(6)] + [row(10 + i, "train", 200 + i // 2) for i in range(20)]
                     + [row(40, "train", 100), row(41, "train", 900)])          # 40 shares a dev contest (maybe)
        self.pool = {r["problem_id"]: {"contest_id": r["_c"], "canon_key": f"cf:{r['_c']}/{r['problem_id'][-2:]}"}
                     for r in self.rows}

    def elig(self, covers=lambda p, ids: True):
        return P.eligible_problems(self.rows, self.pool, covers)

    def test_sets_are_contest_disjoint_and_exclude_sg1(self):
        ok, _ = self.elig()
        attempted = {"cc:train:10", "cc:train:11"}
        sg1_c = {"200", "900"}
        pick, short = P.plan(ok, attempted, sg1_c, {"fit": 6, "dev": 3, "sentinel": 3})
        self.assertEqual(short, {})
        c = {s: {r["contest_id"] for r in v} for s, v in pick.items()}
        self.assertFalse(c["fit"] & c["dev"] or c["fit"] & c["sentinel"] or c["dev"] & c["sentinel"])
        self.assertFalse(sg1_c & (c["dev"] | c["sentinel"]))
        used = [r["problem_id"] for v in pick.values() for r in v]
        self.assertFalse(set(used) & attempted)
        self.assertEqual(len(used), len(set(used)))
        self.assertTrue(all(r["role"] == "val" for r in pick["dev"]))
        for v in pick.values():                                                 # rank order inside each set
            self.assertEqual([r["rank"] for r in v], sorted(r["rank"] for r in v))
        again, _ = P.plan(dict(reversed(list(ok.items()))), attempted, sg1_c, {"fit": 6, "dev": 3, "sentinel": 3})
        self.assertEqual(again, pick)

    def test_shortfall_is_reported_not_relaxed(self):
        ok, _ = self.elig()
        _, short = P.plan(ok, set(), set(), {"fit": 5, "dev": 10, "sentinel": 2})
        self.assertEqual(short, {"dev": 4})

    def test_problem_rules(self):
        self.pool["cc:train:12"]["canon_key"] = self.pool["cc:train:13"]["canon_key"]      # same Codeforces key
        self.pool["cc:train:14"]["contest_id"] = ""
        ok, why = self.elig(covers=lambda p, ids: p != "cc:train:15")
        self.assertEqual(why["cc:train:12#nat0"], "duplicate_statement")
        self.assertEqual(why["cc:train:13#nat0"], "duplicate_statement")
        self.assertEqual(why["cc:train:14#nat0"], "no_contest")
        self.assertEqual(why["cc:train:15#nat0"], "not_cleared")
        self.assertNotIn("cc:train:12", ok)


class PublicOnlyInputs(unittest.TestCase):
    def build(self, d, mode):
        import kd_traces
        split = d / "split"
        split.mkdir(exist_ok=True)
        ids = [f"code_contests:train:{i}" for i in range(5)]
        for name, sl in (("fit", ids[:3]), ("dev", ids[3:4]), ("sentinel", ids[4:])):
            (split / f"{name}.jsonl").write_text("".join(json.dumps({"problem_id": p}) + "\n" for p in sl))
        probs = [{"problem_id": p, "statement": f"Statement {p}", "public_tests": [{"input": "1\n", "output": "1\n"}],
                  "tests": [{"input": "HIDDEN-IN\n", "output": "HIDDEN-OUT\n"}]} for p in ids]
        (d / "problems.jsonl").write_text("".join(json.dumps(p) + "\n" for p in probs))
        (d / "st.jsonl").write_text("".join(json.dumps({"problem_id": p["problem_id"], "statement": p["statement"]})
                                            + "\n" for p in probs))
        (d / "pool.jsonl").write_text("".join(json.dumps({"item_id": p, "contest_id": str(1000 + i)}) + "\n"
                                              for i, p in enumerate(ids)))
        (d / "proc.json").write_text(json.dumps({"candidate_pool": {"items": [
            {"item_id": "cf-test:1", "content_sha256": "c" * 64, "contest_id": "9"}]}}))
        src = ["--problems", str(d / "problems.jsonl")] if mode == "full" else ["--statements", str(d / "st.jsonl")]
        return kd_traces.main(["inputs", *src, "--pool", str(d / "pool.jsonl"), "--split", str(split), "--sets",
                               "fit,dev,sentinel", "--slices", "2", "--procedure", str(d / "proc.json"),
                               "--out", str(d / mode)])

    def test_preview_equals_full_public_files_and_has_no_grader(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(self.build(d, "full"), 0)
            self.assertEqual(self.build(d, "preview"), 0)
            self.assertFalse((d / "preview" / "lcb_problems.jsonl").exists())
            for f in (d / "preview").iterdir():
                self.assertNotIn("HIDDEN", f.read_text())
            meta = json.loads((d / "preview" / "TRACE_INPUTS.json").read_text())
            self.assertTrue(meta["public_only"])
            self.assertEqual(P.cmd_compare(type("A", (), {"preview": d / "preview", "full": d / "full"})()), 0)
            (d / "full" / "train_ids.txt").write_text("other\n")
            self.assertEqual(P.cmd_compare(type("A", (), {"preview": d / "preview", "full": d / "full"})()), 1)

    def test_statements_file_must_be_public_only_and_exclusive(self):
        import kd_traces
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.build(d, "full")
            (d / "bad.jsonl").write_text(json.dumps({"problem_id": "code_contests:train:0", "statement": "s",
                                                     "tests": []}) + "\n")
            base = ["inputs", "--pool", str(d / "pool.jsonl"), "--split", str(d / "split"), "--sets", "fit",
                    "--procedure", str(d / "proc.json")]
            with self.assertRaises(SystemExit):
                kd_traces.main(base + ["--statements", str(d / "bad.jsonl"), "--out", str(d / "x")])
            with self.assertRaises(SystemExit):
                kd_traces.main(base + ["--out", str(d / "y")])
            with self.assertRaises(SystemExit):
                kd_traces.main(base + ["--statements", str(d / "st.jsonl"), "--problems", str(d / "problems.jsonl"),
                                       "--out", str(d / "z")])


class Statements(unittest.TestCase):
    def test_reads_only_public_columns_and_binds_keys(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except Exception:  # noqa: BLE001
            self.skipTest("pyarrow not installed")
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t = pa.table({"description": ["stmt zero", "stmt one"], "cf_contest_id": [11, 12], "cf_index": ["A", "B"],
                          "private_tests": [{"input": ["HIDDEN"], "output": ["HIDDEN"]}] * 2})
            shard = d / "train-00000-of-00039-test.parquet"
            pq.write_table(t, shard)
            (d / "pool.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
                {"item_id": "code_contests:train:0", "cf_id": "11/A",
                 "statement_sha256": hashlib.sha256(b"stmt zero").hexdigest()},
                {"item_id": "code_contests:train:1", "cf_id": "99/Z"})))
            (d / "split").mkdir()
            (d / "split" / "fit.jsonl").write_text(json.dumps({"problem_id": "code_contests:train:0"}) + "\n")
            sha = P.sha_file(shard)
            args = ["statements", "--shard", str(shard), "--shard-sha256", sha, "--pool", str(d / "pool.jsonl"),
                    "--split", str(d / "split"), "--out", str(d / "st.jsonl")]
            self.assertEqual(P.main(args), 0)
            out = (d / "st.jsonl").read_text()
            self.assertNotIn("HIDDEN", out)
            self.assertEqual(json.loads(out), {"problem_id": "code_contests:train:0", "statement": "stmt zero"})
            (d / "split" / "dev.jsonl").write_text(json.dumps({"problem_id": "code_contests:train:1"}) + "\n")
            with self.assertRaises(SystemExit):                                  # key mismatch with the pool
                P.main(args)
            with self.assertRaises(SystemExit):
                P.main(args[:4] + ["0" * 64] + args[5:])


if __name__ == "__main__":
    unittest.main()
