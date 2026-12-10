"""verlx_harness/kd/audit.py: memorisation screening signals and flags (CPU). A scripted scorer "memorises" one
statement; the tiny synthetic teacher checks the scorer plumbing end to end."""
import unittest

from verlx_harness.kd import audit as AU

CONTROLS = {f"c{i}": f"Given {i + 3} boxes with {2 * i + 5} coins each. Find the total. Print one number."
            for i in range(8)}
MEMO = "Alice has 12 apples and buys 7 more. How many apples does she have now? Output the count."


def encode(text):
    return [ord(c) % 150 + 3 for c in text]


class ScriptedScorer:
    """Per-token log-prob -3 normally; the memorised statement scores -0.05 per token on its exact text."""

    def __init__(self, memorised):
        self.memo = encode(memorised)

    def __call__(self, ids):
        return [-0.05] * len(ids) if ids == self.memo else [-3.0 - 0.001 * (i % 5) for i in range(len(ids))]


class Audit(unittest.TestCase):
    def test_perturbation_changes_numbers_and_order_deterministically(self):
        p = AU.perturb_text(MEMO, seed=1)
        self.assertNotEqual(p, MEMO)
        self.assertEqual(p, AU.perturb_text(MEMO, seed=1))
        self.assertNotIn("12", p.split()[:3])
        self.assertTrue(p.startswith("How many"))                      # sentences rotated
        self.assertEqual(sorted(len(x) for x in AU._INT.findall(p)), sorted(len(x) for x in AU._INT.findall(MEMO)))

    def test_memorised_item_is_flagged_and_clean_item_is_not(self):
        rep = AU.audit(ScriptedScorer(MEMO), encode, {"memo": MEMO, "clean": "Bob has 3 pears. Count them."},
                       CONTROLS)
        self.assertEqual(rep["flagged"], ["memo"])
        self.assertGreater(rep["items"]["memo"]["gap"], 2.0)

    def test_needs_controls(self):
        with self.assertRaises(ValueError):
            AU.audit(ScriptedScorer(MEMO), encode, {"m": MEMO}, {"c": "x"})

    def test_min_k(self):
        self.assertAlmostEqual(AU.min_k_prob([-1, -2, -3, -4, -5, -6, -7, -8, -9, -10], k=0.2), -9.5)

    def test_with_streamed_teacher_scorer(self):
        try:
            import torch
            from verlx_harness.kd import teacher as T
            from tests import kd_fixtures as FX
            root, _, _ = FX.teacher_ckpt()
        except Exception:  # noqa: BLE001
            self.skipTest("transformers with qwen4_exp not installed")
        st = T.StreamedTeacher(root, dtype=torch.float32)

        def scorer(ids):
            ids = [FX.BOS] + [3 + i % (FX.VOCAB - 3) for i in ids]
            return st.score([{"id": "a", "ids": ids, "score_from": 1}], close_id=FX.CLOSE, k=4)[0]["target_logp"].tolist()
        rep = AU.audit(scorer, encode, {"x": MEMO}, dict(list(CONTROLS.items())[:5]))
        self.assertIn("z_gap", rep["items"]["x"])


if __name__ == "__main__":
    unittest.main()
