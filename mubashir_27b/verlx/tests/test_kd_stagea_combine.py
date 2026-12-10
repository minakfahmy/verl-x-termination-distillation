"""tools/kd_stagea_combine.py: one strict screen over several rollout waves (Stage A2, p59). Inputs are combined
byte for byte with every id unique; family maps merge only without conflict; the pass-1 subset reuses only exact
store bytes and refuses an id the store holds for other bytes."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kd_stagea_combine as C  # noqa: E402


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


class Combine(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-combine-"))
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_screen_inputs_concatenate_and_refuse_duplicates_or_missing_hidden(self):
        d = self.d
        wj(d / "p0.jsonl", [{"problem_id": "cc:1", "tests": []}, {"problem_id": "cc:2", "tests": []}])
        wj(d / "p1.jsonl", [{"problem_id": "cc:343", "tests": []}])
        wj(d / "c0.jsonl", [{"example_id": "cc:1#r", "problem_id": "cc:1", "ids": [1]}])
        wj(d / "c1.jsonl", [{"example_id": "cc:343#r", "problem_id": "cc:343", "ids": [2]}])
        m = C.screen_inputs([d / "c0.jsonl", d / "c1.jsonl"], [d / "p0.jsonl", d / "p1.jsonl"], d / "o")
        self.assertEqual((d / "o" / "candidates.jsonl").read_bytes(),
                         (d / "c0.jsonl").read_bytes() + (d / "c1.jsonl").read_bytes())
        self.assertEqual((d / "o" / "problems.jsonl").read_bytes(),
                         (d / "p0.jsonl").read_bytes() + (d / "p1.jsonl").read_bytes())
        self.assertEqual(m["counts"], {"candidates": 2, "candidate_problems": 2, "problems": 3})
        with self.assertRaisesRegex(C.CombineError, "not empty"):
            C.screen_inputs([d / "c0.jsonl"], [d / "p0.jsonl"], d / "o")
        with self.assertRaisesRegex(C.CombineError, "example id cc:1#r"):
            C.screen_inputs([d / "c0.jsonl", d / "c0.jsonl"], [d / "p0.jsonl"], d / "x1")
        with self.assertRaisesRegex(C.CombineError, "problem cc:1 is in"):
            C.screen_inputs([d / "c0.jsonl"], [d / "p0.jsonl", d / "p0.jsonl"], d / "x2")
        with self.assertRaisesRegex(C.CombineError, "no row in any --problems"):
            C.screen_inputs([d / "c0.jsonl", d / "c1.jsonl"], [d / "p0.jsonl"], d / "x3")
        (d / "cut.jsonl").write_bytes((d / "c1.jsonl").read_bytes()[:-1])
        with self.assertRaisesRegex(C.CombineError, "no newline"):
            C.screen_inputs([d / "cut.jsonl"], [d / "p1.jsonl"], d / "x4")
        self.assertFalse(any((d / f"x{i}").exists() and any((d / f"x{i}").iterdir()) for i in range(1, 5)))

    def test_families_merge_without_conflict(self):
        d = self.d
        (d / "f0.json").write_text(json.dumps({"h:1": "cf:1", "cc:1": "cf:10"}))
        (d / "f1.json").write_text(json.dumps({"h:1": "cf:1", "cc:343": "cf:900"}))
        (d / "t0.txt").write_text("cc:1\n")
        (d / "t1.txt").write_text("cc:343\n")
        m = C.families([d / "f0.json", d / "f1.json"], [d / "t0.txt", d / "t1.txt"], d / "o")
        self.assertEqual(json.loads((d / "o" / "families.json").read_text()),
                         {"cc:1": "cf:10", "cc:343": "cf:900", "h:1": "cf:1"})
        self.assertEqual((d / "o" / "train_ids.txt").read_text(), "cc:1\ncc:343\n")
        self.assertEqual(m["counts"], {"families_entries": 3, "train_ids": 2})
        (d / "f2.json").write_text(json.dumps({"h:1": "cf:2"}))
        with self.assertRaisesRegex(C.CombineError, "family 'cf:1'"):
            C.families([d / "f0.json", d / "f2.json"], [d / "t0.txt"], d / "x")
        with self.assertRaisesRegex(C.CombineError, "without a family"):
            C.families([d / "f0.json"], [d / "t0.txt", d / "t1.txt"], d / "y")

    # store: removed in the portfolio export (needs material not exported; see PROVENANCE.md)

    def seqs(self):
        return [{"id": f"cc:{i}#r", "problem_id": f"cc:{i}", "ids": list(range(1, 9 + i)), "score_from": 3,
                 "role": "fit" if i < 3 else "dev"} for i in range(5)]

    # test_seqs_subset_reuses_exact_bytes_only: removed in the portfolio export (needs material not exported; see PROVENANCE.md)

    def test_cli_exit_codes(self):
        wj(self.d / "c.jsonl", [{"example_id": "x#r", "problem_id": "x"}])
        wj(self.d / "p.jsonl", [{"problem_id": "y"}])
        self.assertEqual(C.main(["screen-inputs", "--candidates", str(self.d / "c.jsonl"), "--problems",
                                 str(self.d / "p.jsonl"), "--out", str(self.d / "o")]), 2)
        wj(self.d / "p2.jsonl", [{"problem_id": "x"}])
        self.assertEqual(C.main(["screen-inputs", "--candidates", str(self.d / "c.jsonl"), "--problems",
                                 str(self.d / "p2.jsonl"), "--out", str(self.d / "o2")]), 0)


if __name__ == "__main__":
    unittest.main()
