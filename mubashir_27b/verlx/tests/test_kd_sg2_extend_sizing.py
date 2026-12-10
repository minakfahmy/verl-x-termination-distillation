"""Phase 5.8: kd_sg2_plan.py extend (S3 option: grow a plan without changing it), kd_sg2_sizing.py odds, and the
dev-eval item key rule. Synthetic ids only; nothing executed."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import kd_sg2_plan as P  # noqa: E402


def setup_pool():
    # problem i: role, contest; rank = zero-padded i so the rank order is the numeric order
    spec = {1: ("train", "10"), 2: ("train", "11"),                         # SG-1 (contest 10, 11)
            3: ("val", "20"), 4: ("train", "30"), 5: ("train", "40"),       # base dev / fit / sentinel
            6: ("val", "21"), 7: ("val", "30"), 8: ("val", "10"),           # 7: fit contest, 8: SG-1 contest
            9: ("train", "20"), 10: ("train", "31"), 11: ("train", "40"),   # 9: dev contest; 11: sentinel contest
            12: ("train", "41"), 13: ("train", "42"), 14: ("val", "22")}
    pool, ok = {}, {}
    for i, (role, c) in spec.items():
        pid = f"cc:train:{i}"
        pool[pid] = {"contest_id": c, "cf_id": f"{c}/{chr(64 + i)}", "canon_key": f"cf:{c}/{chr(64 + i)}",
                     "statement_sha256": f"s{i}", "content_sha256": f"h{i}", "alias_keys": []}
        ok[pid] = {"problem_id": pid, "example_id": pid + "#nat0", "role": role, "contest_id": c, "rank": f"{i:04d}"}
    base = {"dev": ["cc:train:3"], "fit": ["cc:train:4"], "sentinel": ["cc:train:5"]}
    return pool, ok, base, {"cc:train:1", "cc:train:2"}


class Extend(unittest.TestCase):
    def test_base_kept_next_in_rank_order_and_contest_bans(self):
        pool, ok, base, sg1 = setup_pool()
        picked, short = P.extend(ok, pool, base, sg1, {"dev": 2, "fit": 2, "sentinel": 1})
        self.assertEqual(short, {})
        ids = {s: [r["problem_id"] for r in v] for s, v in picked.items()}
        # dev: 6 (21) ok, 7 banned (fit contest 30), 8 banned (SG-1 contest 10), 14 ok
        self.assertEqual(ids["dev"], ["cc:train:6", "cc:train:14"])
        # fit: 9 banned (dev contest 20), 10 ok, 11 banned (sentinel contest 40), 12 ok
        self.assertEqual(ids["fit"], ["cc:train:10", "cc:train:12"])
        # sentinel: 11 shares contest 40 with its OWN set only (allowed, as in plan); bans are across sets
        self.assertEqual(ids["sentinel"], ["cc:train:11"])
        used = {p for v in ids.values() for p in v}
        self.assertFalse(used & sg1 or used & {p for v in base.values() for p in v})

    def test_shortfall_stops_and_duplicate_keys_are_refused(self):
        pool, ok, base, sg1 = setup_pool()
        _, short = P.extend(ok, pool, base, sg1, {"dev": 5})
        self.assertEqual(short, {"dev": 3})
        pool["cc:train:6"]["alias_keys"] = ["cf:10/A"]             # an alias of SG-1 problem 1's Codeforces id
        picked, _ = P.extend(ok, pool, base, sg1, {"dev": 1})
        self.assertEqual([r["problem_id"] for r in picked["dev"]], ["cc:train:14"])
        pool["cc:train:14"]["statement_sha256"] = "s3"            # same statement as a base problem
        _, short = P.extend(ok, pool, base, sg1, {"dev": 1})
        self.assertEqual(short, {"dev": 1})


class Odds(unittest.TestCase):
    def test_reproduces_the_phase57_table_and_is_monotone(self):
        import kd_sg2_sizing as Z
        base = {"fit": 20, "dev": 16, "sentinel": 11}
        self.assertAlmostEqual(Z.joint(base, "fixed"), 0.2774, places=3)       # SG2_EXECUTION_PLAN 0.28
        self.assertAlmostEqual(Z.joint(base, "beta"), 0.3036, places=3)        # SG2_EXECUTION_PLAN 0.30
        self.assertAlmostEqual(Z.joint(Z._single("fit", 20), "fixed"), 0.6172, places=3)
        big = {"fit": 23, "dev": 19, "sentinel": 13}
        for m in ("fixed", "beta", "stratified"):
            self.assertGreater(Z.joint(big, m), Z.joint(base, m))
        # positive correlation: under uncertain p the joint exceeds the product of the marginals
        prod = 1.0
        for s in Z.SETS:
            prod *= Z.joint(Z._single(s, base[s]), "beta")
        self.assertGreater(Z.joint(base, "beta"), prod)

    def test_allocation_respects_floor_and_train_total(self):
        import kd_sg2_sizing as Z
        al = Z.best_allocation(55, {"fit": 20, "dev": 16, "sentinel": 11}, {"fit": 43, "dev": 22, "sentinel": 43}, 43)
        self.assertEqual(sum(al.values()), 55)
        self.assertTrue(al["fit"] >= 20 and al["dev"] >= 16 and al["sentinel"] >= 11 and al["dev"] <= 22)
        self.assertIsNone(Z.best_allocation(70, {}, {"fit": 43, "dev": 22, "sentinel": 43}, 43))


class DevEvalKeys(unittest.TestCase):
    def test_alias_and_cf_id_normalise_to_one_key_space(self):
        import kd_dev_eval_items as E
        a = {"cf_id": "188/D", "alias_keys": [], "canon_key": "cf:188/D"}
        b = {"cf_id": "999/A", "alias_keys": ["cf:188/D"], "canon_key": "cf:999/A"}
        self.assertTrue(E.keyset(a) & E.keyset(b))


if __name__ == "__main__":
    unittest.main()
