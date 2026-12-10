"""verlx_harness/kd/fp8.py: block-FP8 dequantisation and the per-tensor FP8 n-gram lookup (CPU)."""
import unittest

_WHY = None
try:
    import torch
    from verlx_harness.kd import fp8 as F8
    HAVE = hasattr(torch, "float8_e4m3fn")
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


@unittest.skipUnless(HAVE, "torch with float8 not installed: " + str(_WHY))
class Dequant(unittest.TestCase):
    def test_multiply_convention_on_hand_built_blocks(self):
        w = torch.ones(256, 128).to(F8.FP8)
        s = torch.tensor([[2.0], [0.5]], dtype=torch.bfloat16)          # grid (2, 1)
        out = F8.dequant_block(w, s, out_dtype=torch.float32)
        self.assertTrue(torch.all(out[:128] == 2.0))                     # multiplied, not divided
        self.assertTrue(torch.all(out[128:] == 0.5))

    def test_partial_edge_blocks(self):
        torch.manual_seed(0)
        w = torch.randn(160, 200) * 0.05
        q, s = F8.quant_block(w)
        self.assertEqual(tuple(s.shape), (2, 2))
        r = F8.dequant_block(q, s, out_dtype=torch.float32)
        self.assertEqual(r.shape, w.shape)
        rel = (r - w).abs().max() / w.abs().max()
        self.assertLess(float(rel), 0.08)                                # E4M3 has a 3-bit mantissa

    def test_grid_mismatch_refused(self):
        q = torch.zeros(256, 256).to(F8.FP8)
        with self.assertRaises(F8.FP8FormatError):
            F8.dequant_block(q, torch.ones(1, 2, dtype=torch.bfloat16))
        with self.assertRaises(F8.FP8FormatError):
            F8.dequant_block(torch.zeros(4, 4), torch.ones(1, 1))       # not FP8

    def test_matches_transformers_dequant_on_block_aligned_shapes(self):
        """The real expert shapes (640 x 2560, 2560 x 640) are 128-aligned; there our convention and
        transformers' Fp8Dequantize must agree exactly."""
        try:
            from transformers.integrations.finegrained_fp8 import Fp8Dequantize
        except Exception:  # noqa: BLE001
            self.skipTest("transformers without finegrained_fp8")
        torch.manual_seed(1)
        w = torch.randn(256, 384) * 0.1
        q, s = F8.quant_block(w)
        ours = F8.dequant_block(q, s, out_dtype=torch.float32)
        theirs = Fp8Dequantize(None)._dequantize_one(q, s.float(), output_dtype=torch.float32)
        self.assertTrue(torch.equal(ours, theirs))

    def test_stacked_expert_dims(self):
        w = torch.randn(3, 128, 256)
        q = torch.stack([F8.quant_block(x)[0] for x in w])
        s = torch.stack([F8.quant_block(x)[1] for x in w])
        self.assertEqual(F8.dequant_block(q, s).shape, (3, 128, 256))


@unittest.skipUnless(HAVE, "torch with float8 not installed: " + str(_WHY))
class NgramRows(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.table = torch.randn(40, 16)
        self.q, self.s = F8.quant_tensor(self.table)
        self.shards = list(self.q.view(torch.uint8).chunk(4, 0))
        self.shards = [x.contiguous().view(F8.FP8) for x in self.shards]

    def test_equals_concat_then_fp8embedding(self):
        rows = F8.ShardedFP8Rows(self.shards, self.s)
        ids = torch.tensor([[0, 9, 10, 39], [20, 20, 5, 31]])
        got = rows.lookup(ids, out_dtype=torch.float32)
        want = (self.q.to(torch.bfloat16)[ids] * self.s).float()        # FP8Embedding.forward order
        self.assertTrue(torch.equal(got, want))

    def test_equals_transformers_fp8embedding(self):
        """Separate, explicitly skipped test (review 9e1c3a35 N9): no silent pass when the upstream class is absent."""
        try:
            from transformers.integrations.finegrained_fp8 import FP8Embedding
        except ImportError as e:
            self.skipTest(f"transformers without FP8Embedding: {e!r}")
        rows = F8.ShardedFP8Rows(self.shards, self.s)
        ids = torch.tensor([[0, 9, 10, 39], [20, 20, 5, 31]])
        e = FP8Embedding(40, 16)
        e.weight = torch.nn.Parameter(self.q, requires_grad=False)
        e.weight_scale = torch.nn.Parameter(self.s, requires_grad=False)
        self.assertTrue(torch.equal(rows.lookup(ids, out_dtype=torch.float32), e(ids).float()))

    def test_unequal_last_shard_and_bounds(self):
        rows = F8.ShardedFP8Rows([self.q[:30], self.q[30:]], self.s)
        self.assertEqual(rows.rows, 40)
        self.assertTrue(torch.equal(rows.lookup(torch.tensor([35])), (self.q[35:36].to(torch.bfloat16) * self.s)))
        with self.assertRaises(IndexError):
            rows.lookup(torch.tensor([40]))

    def test_shard_validation(self):
        with self.assertRaises(F8.FP8FormatError):
            F8.ShardedFP8Rows([self.q[:10], self.q[10:15], self.q[15:]], self.s)   # middle shard shorter
        with self.assertRaises(F8.FP8FormatError):
            F8.ShardedFP8Rows(self.shards, torch.ones(2, dtype=torch.bfloat16))     # not per-tensor
        with self.assertRaises(F8.FP8FormatError):
            F8.ShardedFP8Rows([self.table], self.s)                                  # not FP8


if __name__ == "__main__":
    unittest.main()
