"""Suite-level checks on a reduced config (fast) and, optionally, on a real built suite.

Set ULTRON_SUITE_DIR to a built suite directory to run the same checks on it.
"""
import json
import os
import shutil
import stat
import tempfile
import unittest

from ultron_eval.build import build
from ultron_eval.common import canonical_json, read_jsonl, sha256_hex
from ultron_eval.tasks import TASKS, score_item

MINI = {
    "suite": "test-mini",
    "global_seed": 1,
    "tasks": {
        "logic.zebra": {"levels": [{"houses": 3, "attributes": 3}, {"houses": 4, "attributes": 4}],
                        "per_level": {"dev": 2, "test": 4}},
        "logic.knights": {"levels": [{"people": 2}, {"people": 4}], "per_level": {"dev": 2, "test": 4}},
        "planning.blocksworld": {"levels": [{"blocks": 3}, {"blocks": 5}], "per_level": {"dev": 2, "test": 4}},
        "planning.blocksworld_recovery": {"levels": [{"blocks": 4}], "per_level": {"dev": 2, "test": 4}},
    },
    "variants": {"logic.zebra": 2, "logic.knights": 2},
}

ANSWER_KEYS = {"grid", "roles", "reference_plan", "optimal_length"}


def load(suite_dir):
    out = {}
    for split in ("dev", "test"):
        for f in sorted(os.listdir(os.path.join(suite_dir, split))):
            out[(split, f)] = read_jsonl(os.path.join(suite_dir, split, f))
    return out


def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_keys(v)


class SuiteChecks:
    suite_dir = None

    def setUp(self):
        self.files = load(self.suite_dir)
        with open(os.path.join(self.suite_dir, "manifest.json")) as f:
            self.manifest = json.load(f)

    def pairs(self, split=None, variants=True):
        for (sp, f), recs in self.files.items():
            if not f.endswith(".items.jsonl") or (split and sp != split):
                continue
            if not variants and ".variants." in f:
                continue
            gold = {g["item_id"]: g for g in self.files[(sp, f.replace(".items.", ".gold."))]}
            for item in recs:
                yield item, gold[item["item_id"]]

    def test_manifest_hashes_match_files(self):
        for entry in self.manifest["files"]:
            with open(os.path.join(self.suite_dir, entry["path"]), "rb") as f:
                self.assertEqual(sha256_hex(f.read()), entry["sha256"], entry["path"])
        core = {k: self.manifest[k] for k in ("suite", "config", "files")}
        self.assertEqual(sha256_hex(canonical_json(core)), self.manifest["suite_sha256"])

    def test_gold_self_consistency(self):
        n = 0
        for item, gold in self.pairs():
            task = TASKS[item["task"]]
            r = score_item(item, gold, task.gold_response(item["problem"], gold["gold"]))
            self.assertEqual(r["score"], 1.0, item["item_id"])
            n += 1
        self.assertGreater(n, 0)

    def test_fixed_wrong_answer_scores_zero(self):
        for item, gold in self.pairs():
            self.assertEqual(score_item(item, gold, "FINAL ANSWER:\n{}")["score"], 0.0)

    def test_dev_test_disjoint(self):
        def keys(split):
            ids, probs, prompts = set(), set(), set()
            for item, _ in self.pairs(split, variants=False):
                ids.add(item["item_id"])
                probs.add(canonical_json([item["task"], TASKS[item["task"]].structure_key(item["problem"])]))
                prompts.add(" ".join(item["prompt"].lower().split()))
            return ids, probs, prompts
        for a, b in zip(keys("dev"), keys("test")):
            self.assertFalse(a & b)

    def test_no_duplicate_items_within_split(self):
        for split in ("dev", "test"):
            items = [i for i, _ in self.pairs(split, variants=False)]
            structures = [canonical_json([i["task"], TASKS[i["task"]].structure_key(i["problem"])]) for i in items]
            self.assertEqual(len(structures), len(set(structures)))

    def test_item_files_contain_no_answers(self):
        for (split, f), recs in self.files.items():
            if f.endswith(".items.jsonl"):
                for item in recs:
                    self.assertFalse(ANSWER_KEYS & set(walk_keys(item)), item["item_id"])

    def test_variants_link_to_canonical_items(self):
        for item, gold in self.pairs():
            if item["variant"]:
                self.assertEqual(item["item_id"].split("#")[0], item["group_id"])

    def test_files_read_only(self):
        for entry in self.manifest["files"]:
            mode = os.stat(os.path.join(self.suite_dir, entry["path"])).st_mode
            self.assertFalse(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), entry["path"])


class TestMiniSuite(SuiteChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.suite_dir = os.path.join(cls.tmp, "a")
        cls.m1 = build(MINI, cls.suite_dir, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        for root, dirs, files in os.walk(cls.tmp):
            for f in files:
                os.chmod(os.path.join(root, f), stat.S_IWUSR | stat.S_IRUSR)
        shutil.rmtree(cls.tmp)

    def test_rebuild_is_byte_identical(self):
        m2 = build(MINI, os.path.join(self.tmp, "b"), log=lambda *_: None)
        self.assertEqual(self.m1["suite_sha256"], m2["suite_sha256"])
        self.assertEqual(self.m1["files"], m2["files"])

    def test_refuses_to_overwrite(self):
        with self.assertRaises(FileExistsError):
            build(MINI, self.suite_dir, log=lambda *_: None)

    def test_counts(self):
        self.assertEqual(self.m1["counts"]["logic.zebra"], {"dev": 4, "test": 8})
        self.assertEqual(len(self.files[("test", "logic.zebra.variants.items.jsonl")]), 16)


@unittest.skipUnless(os.environ.get("ULTRON_SUITE_DIR"), "set ULTRON_SUITE_DIR to check a built suite")
class TestBuiltSuite(SuiteChecks, unittest.TestCase):
    suite_dir = os.environ.get("ULTRON_SUITE_DIR")


if __name__ == "__main__":
    unittest.main()
