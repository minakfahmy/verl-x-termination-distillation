"""End-to-end CPU pilot of the paired S / D1 / D2 pipeline (verlx_harness/kd/pipeline.py): synthetic Flash-Next
layout teacher -> verified pool -> matched selection -> teacher pass 1 -> D2 stops -> pass 2 with causal prefix
consistency -> matched arms -> three adapters trained. Nothing is executed (predicate verifier)."""
import shutil
import tempfile
import unittest

_WHY = None
try:
    import torch  # noqa: F401
    import peft  # noqa: F401
    from transformers import Qwen4ExpTextConfig  # noqa: F401
    from verlx_harness.kd import pipeline as P
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


@unittest.skipUnless(HAVE, "torch / transformers with qwen4_exp / peft not installed: " + str(_WHY))
class Pilot(unittest.TestCase):
    def test_synthetic_pilot(self):
        d = tempfile.mkdtemp(prefix="kd-pilot-")
        self.addCleanup(shutil.rmtree, d, True)
        rep = P.run_synthetic_pilot(d, log=lambda *_: None)
        st = rep["stages"]
        self.assertEqual(st["pool"]["pool"], 14)                         # 12 natural + 2 budget closures of 16
        self.assertEqual(st["select"]["selected"], 8)
        self.assertEqual(st["score1"]["scored"], 8)
        self.assertEqual(st["stops"]["examples"], 8)
        self.assertGreater(st["stops"]["probes"], 0)
        self.assertEqual(st["arms"]["n_examples"], 8)
        self.assertLessEqual(st["arms"]["tokens"]["D2"], st["arms"]["tokens"]["D1"])
        self.assertEqual(st["arms"]["tokens"]["S"], st["arms"]["tokens"]["D1"])
        self.assertLess(st["score2"]["prefix_consistency_max_abs_diff"], 1e-4)
        self.assertGreater(rep["teacher_signal"]["kl_per_token"], 0.0)
        for a in ("S", "D1", "D2"):
            self.assertEqual(st["train"][a]["steps"], 4)
            self.assertGreater(st["train"][a]["first"]["grad_norm"], 0.0)
        self.assertEqual(st["train"]["S"]["first"]["kd"], 0.0)
        self.assertGreater(st["train"]["D1"]["first"]["kd"], 0.0)
        # resuming the pilot directory reuses the stored teacher scores (no rescoring)
        rep2 = P.run_synthetic_pilot(d, log=lambda *_: None)
        self.assertEqual(rep2["stages"]["score1"]["skipped_done"], 8)


try:
    from verlx_harness.kd import pipeline as P2
    HAVE_LIGHT, LIGHT_ERR = True, None
except ImportError as e:                                 # the adapter needs only torch (review 9e1c3a35 N9)
    HAVE_LIGHT, LIGHT_ERR = False, repr(e)


@unittest.skipUnless(HAVE_LIGHT, f"needs torch: {LIGHT_ERR}")
class SdgenAdapter(unittest.TestCase):
    def row(self, out, natural, forced, think):
        return {"item_id": "lcb-1", "repeat": 1, "n_prompt_tokens": 4,
                "meta": {"seed": 7, "output_token_ids": out,
                         "sdgen": {"closed_naturally": natural, "forced": forced, "think_tokens": think}}}

    def test_natural_and_budget_rows(self):
        CL, CUE, END = 99, [50, 51, 99, 52], [3]
        prompt = [1, 2, 4, 6]
        nat = P2.example_from_sdgen(self.row([10, 11, 6, 12, CL, 6, 20, 21, 3], True, False, 4), prompt,
                                   close_id=CL, cue_ids=CUE, closure_ids=[CL, 6], end_ids=END,
                                   verdict_natural=True, verdict_budget=False)
        self.assertEqual((nat["verified_stop"], nat["stop_kind"]), (8, "natural"))
        self.assertEqual(nat["ids"][nat["close_pos"]], CL)
        bud = P2.example_from_sdgen(self.row([10, 11, 12, 13] + CUE + [20, 3], False, True, 4), prompt,
                                   close_id=CL, cue_ids=CUE, closure_ids=[CL, 6], end_ids=END,
                                   verdict_natural=False, verdict_budget=True)
        self.assertEqual(bud["ids"], prompt + [10, 11, 12, 13, CL, 6, 20, 3])      # cue replaced by plain close
        self.assertEqual(bud["ids"][bud["close_pos"]], CL)
        self.assertIsNone(P2.example_from_sdgen(self.row([10, CL, 3], True, False, 1), prompt, close_id=CL,
                                               cue_ids=CUE, closure_ids=[CL, 6], end_ids=END,
                                               verdict_natural=False, verdict_budget=False))
        with self.assertRaises(ValueError):
            P2.example_from_sdgen(self.row([10, 11, 12, 13, 7, 7, 7, 7, 3], False, True, 4), prompt, close_id=CL,
                                 cue_ids=CUE, closure_ids=[CL, 6], end_ids=END, verdict_natural=False,
                                 verdict_budget=True)


if __name__ == "__main__":
    unittest.main()
