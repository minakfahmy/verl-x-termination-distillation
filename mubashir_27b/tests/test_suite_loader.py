"""Suite loading: integrity, schema, versions and gold validation reject malformed inputs."""
import json
import os
import unittest

from ultron_eval.suite import Suite, SuiteError

from .fixtures import mini_suite, reseal, rewrite_jsonl, writable_copy

ZEBRA_ITEMS = "dev/logic.zebra.items.jsonl"
ZEBRA_GOLD = "dev/logic.zebra.gold.jsonl"


class TestSuiteLoader(unittest.TestCase):
    def tamper(self, rel, fn, manifest_fn=None):
        d = writable_copy(mini_suite())
        if rel:
            rewrite_jsonl(os.path.join(d, rel), fn)
        reseal(d, manifest_fn)
        return d

    def assertRejected(self, d, pattern, gold=False):
        with self.assertRaisesRegex(SuiteError, pattern):
            s = Suite(d)
            items = s.items("dev")
            if gold:
                s.gold("dev", items)

    def test_valid_suite_loads_in_deterministic_order(self):
        s = Suite(mini_suite())
        items = s.items("dev")
        self.assertEqual(len(items), 30)                    # 14 canonical + 16 variants
        self.assertEqual([i["item_id"] for i in items], sorted(i["item_id"] for i in items))
        self.assertEqual(len(s.items("dev", variants=False)), 14)
        self.assertEqual(len(s.gold("dev", items)), 30)
        self.assertEqual(s.items("dev"), items)

    def test_expected_hash_mismatch_is_a_dataset_mismatch(self):
        with self.assertRaisesRegex(SuiteError, "dataset mismatch"):
            Suite(mini_suite(), expected_sha256="0" * 64)
        with self.assertRaisesRegex(SuiteError, "dataset mismatch"):
            Suite(mini_suite(2), expected_sha256=Suite(mini_suite()).sha256)

    def test_modified_file_is_rejected(self):
        d = writable_copy(mini_suite())
        rewrite_jsonl(os.path.join(d, ZEBRA_GOLD), lambda rs: rs[:-1])
        with self.assertRaisesRegex(SuiteError, "hash mismatch"):
            Suite(d).gold("dev", Suite(d).items("dev"))

    def test_manifest_self_hash(self):
        d = writable_copy(mini_suite())
        m = os.path.join(d, "manifest.json")
        with open(m) as f:
            man = json.load(f)
        man["config"]["global_seed"] = 99
        with open(m, "w") as f:
            json.dump(man, f)
        with self.assertRaisesRegex(SuiteError, "does not match its own content"):
            Suite(d)

    def test_missing_field(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: [{k: v for k, v in r.items() if k != "level"}
                                                 for r in rs])
        self.assertRejected(d, "field 'level'")

    def test_wrong_type(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: [dict(r, level=str(r["level"])) for r in rs])
        self.assertRejected(d, "field 'level'")

    def test_duplicate_item(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: rs + rs[:1])
        self.assertRejected(d, "duplicate item_id")

    def test_item_in_wrong_split(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: [dict(rs[0], split="test")] + rs[1:])
        self.assertRejected(d, "split")

    def test_prompt_edited_without_version_bump(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: [dict(rs[0], prompt=rs[0]["prompt"] + " ")] + rs[1:])
        self.assertRejected(d, "render")

    def test_item_version_mismatch(self):
        d = self.tamper(ZEBRA_ITEMS, lambda rs: [dict(r, prompt_version="zebra-prompt-0") for r in rs])
        self.assertRejected(d, "versions")

    def test_manifest_version_mismatch(self):
        def fn(m):
            m["versions"]["logic.zebra"]["prompt"] = "zebra-prompt-2"
        d = self.tamper(None, None, fn)
        self.assertRejected(d, "version mismatch")

    def test_unknown_task(self):
        def fn(m):
            m["config"]["tasks"]["math.unknown"] = {}
        self.assertRejected(self.tamper(None, None, fn), "unknown to this code")

    def test_broken_variant_linkage(self):
        def fn(rs):
            return [dict(r, group_id="logic.zebra/dev/L0/999") for r in rs]
        d = self.tamper("dev/logic.zebra.variants.items.jsonl", fn)
        self.assertRejected(d, "variant linkage")

    def test_missing_gold(self):
        d = self.tamper(ZEBRA_GOLD, lambda rs: rs[1:])
        self.assertRejected(d, "no gold", gold=True)

    def test_orphan_gold(self):
        d = self.tamper(ZEBRA_GOLD, lambda rs: rs + [dict(rs[0], item_id="logic.zebra/dev/L9/000")])
        self.assertRejected(d, "without an item", gold=True)

    def test_malformed_gold_value(self):
        def fn(rs):
            g = json.loads(json.dumps(rs[0]))
            row = g["gold"]["grid"]["1"]
            row[sorted(row)[0]] = "not-in-the-attribute-pool"
            return [g] + rs[1:]
        self.assertRejected(self.tamper(ZEBRA_GOLD, fn), "wrong format", gold=True)

    def test_inconsistent_plan_gold(self):
        rel = "dev/planning.blocksworld.gold.jsonl"
        d = self.tamper(rel, lambda rs: [dict(rs[0], gold=dict(rs[0]["gold"], optimal_length=1))] + rs[1:])
        self.assertRejected(d, "wrong format", gold=True)

    def test_gold_that_does_not_score_one_is_rejected(self):
        # Well-formed but invalid plan: same length, actions reversed -> fails the simulator.
        rel = "dev/planning.blocksworld.gold.jsonl"
        def fn(rs):
            g = rs[0]["gold"]
            return [dict(rs[0], gold=dict(g, reference_plan=g["reference_plan"][::-1]))] + rs[1:]
        self.assertRejected(self.tamper(rel, fn), "does not score 1.0", gold=True)

    def test_unknown_split_and_task(self):
        s = Suite(mini_suite())
        with self.assertRaisesRegex(SuiteError, "unknown split"):
            s.items("train")
        with self.assertRaisesRegex(SuiteError, "not in suite"):
            s.items("dev", ["logic.sudoku"])


if __name__ == "__main__":
    unittest.main()
