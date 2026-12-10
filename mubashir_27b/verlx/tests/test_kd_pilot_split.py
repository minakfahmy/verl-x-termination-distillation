"""tools/kd_pilot_split.py on a synthetic screen directory: digests enforced, sets disjoint by problem and contest,
deterministic, eligibility reasons recorded, and a set that cannot be filled stops instead of relaxing a rule."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kd_pilot_split as SP  # noqa: E402
from verlx_harness.kd import clearance as CL  # noqa: E402


def row(i, role, contest, n=100, close=1, statement=None):
    ids = [7] * 40 + [9] * (n - 40 - close) + [i % 5] + [SP.CLOSE_ID] * close
    return {"example_id": f"cc:{i}#nat0", "problem_id": f"cc:{i}", "role": role, "split": "train", "ids": ids,
            "score_from": 40}, {"item_id": f"cc:{i}", "contest_id": contest, "canon_key": f"cf:{contest}/{i}",
                                "rating_band": "800-1200", "statement_sha256": statement or f"s{i}"}


def clearance(rows, policy="keep", skip=()):
    return CL.sign({"schema": 2, "checked": len(rows), "hits": [], "problems_without_hidden_material": [],
                    "cleared": sorted(CL.entry(r["problem_id"], r["ids"]) for r, _ in rows if r["example_id"] not in skip),
                    "tokenizer_sha256": "t" * 64, "hidden_sha256": "h" * 64, "declared_no_hidden_material": [],
                    "public_example_policy": policy, "public_examples_removed": {}, "emptied_by_public_examples": 0,
                    "screened_hidden_sha256": "h" * 64, "public_sha256": "p" * 64})


class PilotSplit(unittest.TestCase):
    def build(self, rows, policy="keep", skip=()):
        d = Path(tempfile.mkdtemp(prefix="kd-split-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "screen").mkdir()
        acc = "".join(json.dumps(r) + "\n" for r, _ in rows)
        (d / "screen" / "accepted.jsonl").write_text(acc)
        (d / "screen" / "clearance.json").write_text(json.dumps(clearance(rows, policy, skip)))
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        (d / "screen" / "screen_report.json").write_text(json.dumps(
            {"accepted_sha256": sha(d / "screen" / "accepted.jsonl"),
             "clearance_sha256": sha(d / "screen" / "clearance.json"), "counts": {}, "policy": policy}))
        (d / "pool.jsonl").write_text("".join(json.dumps(p) + "\n" for _, p in rows))
        return d, ["--screen-dir", str(d / "screen"), "--pool", str(d / "pool.jsonl"),
                   "--pool-sha256", sha(d / "pool.jsonl")]

    def rows(self):
        r = [row(i, "val", f"v{i}") for i in range(14)]
        r += [row(100 + i, "train", f"t{i}") for i in range(40)]
        r += [row(200, "train", "v0"), row(201, "train", "t99", n=SP.MAX_TOKENS + 1), row(202, "train", "t98", close=0)]
        r += [row(203, "train", "t97", statement="s1"), row(204, "train", "")]   # mirror of cc:1 (val); no contest
        return r

    def test_split_is_disjoint_deterministic_and_explains_exclusions(self):
        d, args = self.build(self.rows())
        SP.main(args + ["--out", str(d / "a")])
        SP.main(args + ["--out", str(d / "b")])
        a = (d / "a" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text()
        self.assertEqual(a, (d / "b" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text())
        m = json.loads(a)
        self.assertEqual([len(m["sets"][k]["example_ids"]) for k in ("fit", "dev", "sentinel")], [24, 12, 6])
        self.assertTrue(all(v for x in m["disjoint"].values() for v in x.values()))
        ex = m["excluded"]["by_example"]
        self.assertEqual(ex["cc:201#nat0"], f"length>{SP.MAX_TOKENS}")
        self.assertEqual(ex["cc:202#nat0"], "close_token_count!=1")
        self.assertEqual(ex["cc:203#nat0"], "duplicate_statement")
        self.assertEqual(ex["cc:1#nat0"], "duplicate_statement")               # both sides of the mirror excluded
        self.assertEqual(ex["cc:204#nat0"], "no_contest")
        self.assertEqual(len(ex) + 42, m["accepted"])

    def test_tampered_input_or_unfillable_set_refuses(self):
        d, args = self.build(self.rows())
        with open(d / "screen" / "accepted.jsonl", "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(SystemExit, "does not match"):
            SP.main(args + ["--out", str(d / "x")])
        d, args = self.build([row(i, "val", "same") for i in range(14)] + [row(100 + i, "train", "same")
                                                                          for i in range(40)])
        with self.assertRaisesRegex(SystemExit, "BLOCKED"):
            SP.main(args + ["--out", str(d / "x")])
        d, args = self.build(self.rows(), policy="strip")
        with self.assertRaisesRegex(SystemExit, "keep-policy"):
            SP.main(args + ["--out", str(d / "x")])
        rows = self.rows()
        d, args = self.build(rows, skip={"cc:100#nat0"})
        SP.main(args + ["--out", str(d / "x")])
        m = json.loads((d / "x" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text())
        self.assertEqual(m["excluded"]["by_example"]["cc:100#nat0"], "not_cleared")


if __name__ == "__main__":
    unittest.main()


class StudentRowSplit(PilotSplit):
    """Fable f78b73a1 T5: Option B rows are verified against their sealed trace ledger; nothing is written otherwise."""
    def student_rows(self):
        from verlx_harness.kd import termination as TM
        out, ledger = [], []
        for r, p in self.rows():
            r = dict(r, row_provenance="student_rollout", trace_id=r["example_id"], label_source="observed",
                     observed_termination="natural_close", prompt_len=40, think_start=40,
                     verified_stop=len(r["ids"]) - 1, stop_kind="natural")
            out.append((r, p))
            ledger.append({"trace_id": r["example_id"], "problem_id": r["problem_id"], "eligible": True, "reasons": [],
                           "observed_termination": "natural_close", "seq_ids_sha256": TM.ids_sha(r["ids"]),
                           "labels": [{"source": "observed", "kind": "natural_close",
                                       "position": r["verified_stop"], "think_start": 40}]})
        return out, ledger

    def write_ledger(self, d, ledger):
        from verlx_harness.kd import student_traces as ST
        (d / "led.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ledger))
        (d / "sum.json").write_text(json.dumps(ST.seal_summary({"ledger_sha256": ST.ledger_sha256(ledger)})))
        return ["--trace-ledger", str(d / "led.jsonl"), "--trace-summary", str(d / "sum.json")]

    def test_split_needs_and_checks_the_ledger(self):
        rows, ledger = self.student_rows()
        d, args = self.build(rows)
        with self.assertRaisesRegex(SystemExit, "need --trace-ledger"):
            SP.main(args + ["--out", str(d / "x")])
        self.assertFalse((d / "x").exists())
        ok = self.write_ledger(d, ledger)
        SP.main(args + ok + ["--out", str(d / "a")])
        m = json.loads((d / "a" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text())
        self.assertIn("student_rollout", m["rules"]["row_provenance"])
        self.assertIn("ledger_sha256", m["trace_ledger"])
        bad = [dict(x, labels=[dict(x["labels"][0], position=x["labels"][0]["position"] - 1)]) for x in ledger]
        tampered = self.write_ledger(d, bad)
        with self.assertRaisesRegex(SystemExit, "disagree with the trace ledger"):
            SP.main(args + tampered + ["--out", str(d / "y")])
        self.assertFalse((d / "y").exists())

    test_split_is_disjoint_deterministic_and_explains_exclusions = None
    test_tampered_input_or_unfillable_set_refuses = None


class PinnedRoles(unittest.TestCase):
    """--pin-roles SG2_PLAN.json: each row takes its problem's plan set (unplanned -> fit); sizes and disjointness are
    still enforced; a tampered plan refuses; the plan digest is bound into the manifest."""
    build = PilotSplit.build
    rows = PilotSplit.rows

    def plan(self, d, fit, dev, sentinel, tamper=False):
        import kd_sg2_plan as P2
        p = {"kind": "kd-sg2-plan-v1", "sets": {n: {"problem_ids": v} for n, v in
                                                (("fit", fit), ("dev", dev), ("sentinel", sentinel))}}
        p["self_digest"] = P2.digest(p)
        if tamper:
            p["sets"]["sentinel"]["problem_ids"] = p["sets"]["sentinel"]["problem_ids"][:-1]
        f = d / "SG2_PLAN.json"
        f.write_text(json.dumps(p))
        return ["--pin-roles", str(f), "--sentinel", str(len(sentinel))]

    def test_pinned_roles_are_honoured_and_bound(self):
        d, args = self.build(self.rows())
        # sentinel pinned to rank-EARLY train problems: unpinned, fit would take them first
        early = [r["problem_id"] for r, _ in sorted(self.rows()[14:54], key=lambda x: SP.rank(x[0]["example_id"]))][:6]
        dev = [f"cc:{i}" for i in range(2, 14)]
        pin = self.plan(d, [], dev, early)
        SP.main(args + pin + ["--out", str(d / "a")])
        m = json.loads((d / "a" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text())
        self.assertEqual(sorted(m["sets"]["sentinel"]["problem_ids"]), sorted(early))
        self.assertEqual(sorted(m["sets"]["dev"]["problem_ids"]), sorted(dev))
        self.assertFalse(set(early) & set(m["sets"]["fit"]["problem_ids"]))
        self.assertEqual(len(m["sets"]["fit"]["problem_ids"]), 24)                # unplanned train problems -> fit
        self.assertTrue(all(v for x in m["disjoint"].values() for v in x.values()))
        self.assertEqual(m["pinned_roles"]["plan_self_digest"],
                         json.loads((d / "SG2_PLAN.json").read_text())["self_digest"])
        SP.main(args + ["--out", str(d / "u")])                                   # unpinned: the early rows go to fit
        u = json.loads((d / "u" / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").read_text())
        self.assertTrue(set(early) & set(u["sets"]["fit"]["problem_ids"]))
        self.assertNotIn("pinned_roles", u)

    def test_short_sentinel_tampered_plan_and_role_mismatch_refuse(self):
        d, args = self.build(self.rows())
        dev = [f"cc:{i}" for i in range(2, 14)]
        pin = self.plan(d, [], dev, ["cc:100", "cc:101"])
        with self.assertRaisesRegex(SystemExit, "BLOCKED"):
            SP.main(args + pin[:2] + ["--sentinel", "6", "--out", str(d / "x")])
        with self.assertRaisesRegex(SystemExit, "not an intact SG-2 plan"):
            SP.main(args + self.plan(d, [], dev, ["cc:100", "cc:101"], tamper=True) + ["--out", str(d / "y")])
        with self.assertRaisesRegex(SystemExit, "disagrees with the row role"):
            SP.main(args + self.plan(d, [], [x for x in dev if x != "cc:3"], ["cc:3"]) + ["--out", str(d / "z")])
        self.assertFalse((d / "x").exists() or (d / "y").exists() or (d / "z").exists())
