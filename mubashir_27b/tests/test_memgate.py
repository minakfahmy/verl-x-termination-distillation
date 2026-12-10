"""B5A memory gate: decision rules, simulated memory failures, and the B4-fitted memory model."""
import json
import os
import unittest
from unittest import mock

from ultron_eval import memgate
from ultron_eval.memgate import GIB, MIB, decide, predict

from .fixtures import tmpdir

# Measured in B4 (job <job-id>, probe.json): bs -> (peak_allocated, peak_reserved), padded 594, 256 new.
B4_WEIGHTS = 17653780480
B4_PROBE = {1: (18111420416, 18285068288), 2: (18532346880, 18708692992),
            4: (19402386944, 19683868672), 8: (21142465024, 21613248512)}
A30_TOTAL = 25338052608


def row(bs=8, new=4096, padded=768, reserved=21 * GIB, allocated=None, total=A30_TOTAL, **over):
    r = {"batch_size": bs, "new_tokens_per_row": new, "output_tokens": bs * new, "padded_prompt_len": padded,
         "peak_reserved_bytes": reserved, "peak_allocated_bytes": allocated or reserved - 300 * MIB,
         "total_bytes": total, "wall_s": 700.0}
    r.update(over)
    return r


def probe(*rows):
    return {"backend": {"load": {"allocated_after_load_bytes": B4_WEIGHTS}}, "sweep": list(rows)}


class TestMemoryModel(unittest.TestCase):
    def test_reproduces_every_b4_probe_peak_within_one_percent(self):
        for bs, (alloc, _) in B4_PROBE.items():
            p = predict(B4_WEIGHTS, bs, 594, 256)
            self.assertEqual(p["phase"], "prefill")       # short decode: prefill transients dominate
            self.assertLess(abs(p["peak_bytes"] / alloc - 1), 0.01, bs)

    def test_b5a_worst_case_expectation_fits_with_margin(self):
        p = predict(B4_WEIGHTS, 8, 768, 4096)
        self.assertEqual(p["phase"], "decode")           # long decode: the KV cache dominates
        # B4 report's 21.6 GiB adds KV growth on top of the prefill peak; prefill transients are
        # freed before decoding, so the model predicts less (documented in the B5A report).
        self.assertLess(p["peak_bytes"], 21.6 * GIB)
        reserved_gap = B4_PROBE[8][1] - B4_PROBE[8][0]
        headroom = A30_TOTAL - (p["peak_bytes"] + reserved_gap) - GIB // 2
        self.assertGreater(headroom, GIB)

    def test_kv_cache_grows_linearly_in_rows_and_length(self):
        a, b = predict(B4_WEIGHTS, 8, 768, 2048), predict(B4_WEIGHTS, 8, 768, 4096)
        self.assertEqual(b["decode_end_bytes"] - a["decode_end_bytes"], 8 * 2048 * 64 * 1024)


class TestGate(unittest.TestCase):
    def test_pass_with_headroom_and_prediction_attached(self):
        d = decide(probe(row(reserved=21 * GIB, allocated=20 * GIB)), 8, 4096, 768)
        self.assertTrue(d["pass"], d["reasons"])
        self.assertAlmostEqual(d["headroom_bytes"] / GIB, A30_TOTAL / GIB - 21.5, places=3)
        self.assertIn("measured_over_predicted", d["prediction"])

    def test_simulated_oom_fails(self):
        r = {"batch_size": 8, "padded_prompt_len": 768, "error_kind": "oom", "error": "CUDA out of memory"}
        d = decide(probe(r), 8, 4096, 768)
        self.assertFalse(d["pass"])
        self.assertIn("oom", d["reasons"][0])

    def test_tight_memory_fails_even_without_oom(self):
        d = decide(probe(row(reserved=int(22.5 * GIB))), 8, 4096, 768)   # 23.6 - 22.5 - 0.5 = 0.6 < 1.0
        self.assertFalse(d["pass"])
        self.assertTrue(any("headroom" in x for x in d["reasons"]))

    def test_margin_and_nontorch_are_parameters(self):
        r = probe(row(reserved=int(22.5 * GIB)))
        self.assertTrue(decide(r, 8, 4096, 768, margin_bytes=GIB // 2, nontorch_bytes=0)["pass"])

    def test_a_short_or_unpadded_probe_cannot_certify_the_worst_case(self):
        self.assertFalse(decide(probe(row(output_tokens=8 * 4000)), 8, 4096, 768)["pass"])
        self.assertFalse(decide(probe(row(new=256, output_tokens=8 * 256)), 8, 4096, 768)["pass"])
        self.assertFalse(decide(probe(row(padded=594)), 8, 4096, 768)["pass"])

    def test_missing_duplicate_or_cpu_rows_fail(self):
        self.assertFalse(decide(probe(row(bs=4)), 8, 4096, 768)["pass"])
        self.assertFalse(decide(probe(row(), row()), 8, 4096, 768)["pass"])
        self.assertFalse(decide(probe(row(total=None, reserved=None, allocated=1)), 8, 4096, 768)["pass"])
        self.assertFalse(decide({}, 8, 4096, 768)["pass"])

    def test_cli_exit_codes_and_frozen_output(self):
        d = tmpdir()
        good, bad = os.path.join(d, "good.json"), os.path.join(d, "bad.json")
        with open(good, "w") as f:
            json.dump(probe(row()), f)
        with open(bad, "w") as f:
            json.dump(probe(row(reserved=int(23 * GIB))), f)
        args = ["--batch-size", "8", "--new-tokens", "4096", "--min-padded-len", "768"]
        with mock.patch("sys.stdout"):
            self.assertEqual(memgate.main([good, *args, "--out", os.path.join(d, "g.json")]), 0)
            self.assertEqual(memgate.main([bad, *args]), 1)
            with mock.patch("sys.stderr"):
                self.assertEqual(memgate.main([os.path.join(d, "missing.json"), *args]), 2)
            with self.assertRaises(FileExistsError):
                memgate.main([good, *args, "--out", os.path.join(d, "g.json")])


if __name__ == "__main__":
    unittest.main()
