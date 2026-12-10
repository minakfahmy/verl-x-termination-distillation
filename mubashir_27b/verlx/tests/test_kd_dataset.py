"""verlx_harness/kd/dataset.py: provenance, licences, forbidden sources, duplicates, families, family-disjoint
splits, contamination screening, matched S/D1/D2 arms and immutable evaluation manifests (synthetic items)."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from verlx_harness.kd import dataset as D
from verlx_harness.kd.termination import StopRecord


def prov(**kw):
    base = dict(source_id="src1", name="Synthetic coding set", url="https://example.org/data", revision="abc123",
                license="MIT", license_evidence_sha256="0" * 64, retrieved="2026-10-25")
    base.update(kw)
    return D.ProvenanceRecord(**base)


STATEMENTS = [
    "Given an array of integers return the length of the longest strictly increasing subsequence in it",
    "Given an array of integers, return the length of the longest strictly increasing subsequence in it!",
    "Given an array of integers return the length of the longest strictly increasing subsequence within it",
    "Compute the number of distinct paths from the top left to the bottom right of a grid with obstacles",
    "Find the minimum number of coins needed to make change for an amount using given denominations",
    "Reverse the words in a sentence while preserving the whitespace between them exactly as given",
]


def items():
    out = [{"item_id": f"i{j}", "statement": s, "solution": f"def f():\n    return {j}\n"}
           for j, s in enumerate(STATEMENTS)]
    out[4]["family_keys"] = ["contest-7/B"]
    out[5]["family_keys"] = ["contest-7/B"]                                  # declared variants of one problem
    return out


class Sources(unittest.TestCase):
    def test_licences(self):
        self.assertEqual(D.check_license(prov()), "allowed")
        with self.assertRaisesRegex(D.DataError, "non-commercial"):
            D.check_license(prov(license="CC-BY-NC-4.0"))
        self.assertEqual(D.check_license(prov(license="CC-BY-NC-4.0"), allow_noncommercial=True), "allowed_noncommercial")
        with self.assertRaisesRegex(D.DataError, "allow-list"):
            D.check_license(prov(license="proprietary"))

    def test_forbidden_benchmarks(self):
        for name in ("SWE-bench Pro", "terminal_bench tasks", "AgentDyn", "HumanEval", "livecodebench test v6"):
            with self.assertRaises(D.DataError, msg=name):
                D.check_not_forbidden(prov(name=name))
        D.check_not_forbidden(prov(name="APPS train split"))

    def test_provenance_hash_changes_with_revision(self):
        self.assertNotEqual(prov().sha256(), prov(revision="def456").sha256())


class Dedup(unittest.TestCase):
    def test_exact_and_near_duplicates(self):
        d = D.find_duplicates(items(), threshold=0.7)
        self.assertIn(["i0", "i1"], d["exact"])                               # differ only by punctuation
        pairs = {(a, b) for a, b, _ in d["near"]}
        self.assertTrue({("i0", "i2"), ("i1", "i2")} & pairs)
        self.assertFalse(any("i3" in p for p in pairs))

    def test_minhash_is_deterministic(self):
        a, b = D.MinHash(), D.MinHash()
        sh = D.shingles(STATEMENTS[3])
        self.assertEqual(a.signature(sh), b.signature(sh))


class Splits(unittest.TestCase):
    def test_families_merge_duplicates_and_declared_keys(self):
        its = items()
        fam = D.assign_families(its, D.find_duplicates(its, threshold=0.7))
        self.assertEqual(len({fam["i0"], fam["i1"], fam["i2"]}), 1)
        self.assertEqual(fam["i4"], fam["i5"])
        self.assertNotEqual(fam["i3"], fam["i0"])

    def test_family_disjoint_and_deterministic(self):
        its = items()
        fam = D.assign_families(its, D.find_duplicates(its, threshold=0.7))
        s1 = D.family_split(fam, {"train": 0.6, "dev": 0.2, "test": 0.2}, salt="cs541")
        s2 = D.family_split(fam, {"train": 0.6, "dev": 0.2, "test": 0.2}, salt="cs541")
        self.assertEqual(s1, s2)
        D.check_family_disjoint(fam, s1)
        broken = dict(s1, i1="test" if s1["i0"] != "test" else "train")
        with self.assertRaises(D.DataError):
            D.check_family_disjoint(fam, broken)
        with self.assertRaises(D.DataError):
            D.family_split(fam, {"train": 0.5}, salt="x")


class Contamination(unittest.TestCase):
    def test_screen_flags_13gram_overlap(self):
        its = items()
        ref = {"p3-item-9": "Background. " + STATEMENTS[3] + " Output one integer.", "other": "unrelated text " * 5}
        flagged = D.contamination_screen(its, ref)
        self.assertEqual(flagged, {"i3": ["p3-item-9"]})


class Arms(unittest.TestCase):
    def pool(self):
        return [{"example_id": f"e{j}", "problem_id": f"p{j // 3}", "split": "train", "ids": [1, 2, 3, 4, 5, 6, 7, 8],
                 "score_from": 2, "seq_ids_sha256": f"h{j}"} for j in range(12)]

    def test_selection_caps_per_problem_and_is_seeded(self):
        a = D.select_examples(self.pool(), n=6, per_problem=2, seed=1)
        b = D.select_examples(self.pool(), n=6, per_problem=2, seed=1)
        self.assertEqual([e["example_id"] for e in a], [e["example_id"] for e in b])
        counts = {}
        for e in a:
            counts[e["problem_id"]] = counts.get(e["problem_id"], 0) + 1
        self.assertLessEqual(max(counts.values()), 2)
        with self.assertRaises(D.DataError):
            D.select_examples(self.pool(), n=9, per_problem=2)
        bad = self.pool()
        bad[0]["split"] = "test"
        with self.assertRaises(D.DataError):
            D.select_examples(bad, n=2)

    def test_matched_arms(self):
        pool = self.pool()
        sel = D.select_examples(pool, n=4, per_problem=2, seed=0)
        d2, recs = {}, {}
        for k, e in enumerate(sel):
            if k % 2 == 0:
                x = dict(e, ids=e["ids"][:5] + [9, 10], stop_label_source="teacher_selected_verified")
                r = StopRecord(e["example_id"], e["problem_id"], "", "", 7, "natural", [4], {"4": 0.3}, [4], t_star=4,
                               unshortened=False).seal()
            else:
                x = dict(e)
                r = StopRecord(e["example_id"], e["problem_id"], "", "", 7, "natural", [], {}, []).seal()
            d2[e["example_id"]], recs[e["example_id"]] = x, r
        arms = D.build_matched_arms(sel, pool, d2, recs)
        ids = [arms[a][1]["example_ids"] for a in ("S", "D1", "D2")]
        self.assertTrue(ids[0] == ids[1] == ids[2])
        self.assertEqual(arms["S"][1]["examples_sha256"], arms["D1"][1]["examples_sha256"])
        self.assertLess(arms["D2"][1]["tokens"], arms["D1"][1]["tokens"])
        self.assertEqual(arms["D2"][1]["shortened"], 2)
        e0 = sel[0]["example_id"]
        bad = dict(d2, **{e0: dict(d2[e0], ids=[99] + d2[e0]["ids"][1:])})
        with self.assertRaisesRegex(D.DataError, "shortening"):
            D.build_matched_arms(sel, pool, bad, recs)


class EvalManifest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="kd-man-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.items = [{"item_id": "t1", "statement": "a"}, {"item_id": "t2", "statement": "b"}]

    def test_write_once_read_only_verified(self):
        p = self.dir / "eval.json"
        D.write_eval_manifest(p, self.items, {"split": "test", "custodian": "synthetic"})
        self.assertFalse(os.access(p, os.W_OK) and os.stat(p).st_mode & 0o222)
        body = D.verify_eval_manifest(p, self.items)
        self.assertEqual(len(body["items"]), 2)
        with self.assertRaises(FileExistsError):
            D.write_eval_manifest(p, self.items, {})
        with self.assertRaisesRegex(D.DataError, "differs"):
            D.verify_eval_manifest(p, [self.items[0], {"item_id": "t2", "statement": "changed"}])

    def test_tamper_detected(self):
        p = self.dir / "eval.json"
        D.write_eval_manifest(p, self.items, {})
        os.chmod(p, 0o644)
        p.write_text(p.read_text().replace("t2", "t3"))
        os.chmod(p, 0o444)
        with self.assertRaisesRegex(D.DataError, "changed"):
            D.verify_eval_manifest(p)

    def test_published_digest_catches_body_and_sidecar_replacement(self):
        p = self.dir / "eval.json"
        digest = D.write_eval_manifest(p, self.items, {})
        D.verify_eval_manifest(p, expected_sha256=digest)
        side = p.with_suffix(".json.sha256")
        for f in (p, side):
            os.chmod(f, 0o644)
        p.write_text(p.read_text().replace("t2", "t9"))
        side.write_text(D.sha256_bytes(p.read_bytes()) + "  eval.json\n")
        for f in (p, side):
            os.chmod(f, 0o444)
        D.verify_eval_manifest(p)                                         # the sidecar alone is fooled
        with self.assertRaisesRegex(D.DataError, "published digest"):
            D.verify_eval_manifest(p, expected_sha256=digest)

    def test_train_eval_disjoint(self):
        p = self.dir / "eval.json"
        D.write_eval_manifest(p, self.items, {})
        body = D.verify_eval_manifest(p)
        fam = {"t1": "fam:a", "t2": "fam:b", "x1": "fam:c", "x2": "fam:a"}
        D.check_train_eval_disjoint([{"item_id": "x1"}], body, fam)
        with self.assertRaisesRegex(D.DataError, "shares family"):
            D.check_train_eval_disjoint([{"item_id": "x2"}], body, fam)
        with self.assertRaisesRegex(D.DataError, "is an evaluation item"):
            D.check_train_eval_disjoint([{"item_id": "t1"}], body, fam)


if __name__ == "__main__":
    unittest.main()
