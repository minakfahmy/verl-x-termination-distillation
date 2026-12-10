"""Chunked prefill and KV-cache carry (verlx_harness/backends/hf_prefill.py) against the reference path.

CPU only, with a tiny randomly initialised Qwen3.5 text model built from transformers' own
Qwen3_5TextConfig (same layer mix as ULTRON: three Gated DeltaNet layers per full-attention layer).
Reference = what ULTRON-Core's TorchRuntime.generate does: model.generate on the whole sequence,
no cache passed in. Skipped when torch or a transformers with qwen3_5 is not installed; the GPU probe
(tools/p3inf_probe.py) repeats the comparison on the real model.
"""
import unittest

try:
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from verlx_harness.backends import hf_prefill as hp
    HAVE = True
except Exception:  # noqa: BLE001 - any import problem means the environment cannot run these tests
    HAVE = False

CPU = None if not HAVE else torch.device("cpu")


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, full_attention_interval=4, max_position_embeddings=4096,
        layer_types=["linear_attention"] * 3 + ["full_attention"], dtype="float32",
        bos_token_id=1, eos_token_id=2, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    m = Qwen3_5ForCausalLM(cfg).eval()
    # random init gives near-uniform logits; sharpen them so greedy/sampled paths are informative
    with torch.no_grad():
        m.lm_head.weight.mul_(8.0)
    return m


def ids_of(n, seed=1, vocab=97):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, vocab, (n,), generator=g).tolist()


def reference_generate(model, ids, settings, seed):
    """ULTRON-Core TorchRuntime.generate, minus the device bookkeeping."""
    from transformers import GenerationConfig, MaxTimeCriteria, StoppingCriteriaList
    model.generation_config = GenerationConfig(**settings)
    torch.manual_seed(seed)
    x = torch.tensor([ids])
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                             stopping_criteria=StoppingCriteriaList([MaxTimeCriteria(max_time=60.0)]))
    return out[0].tolist()


GREEDY = {"do_sample": False, "max_new_tokens": 40, "eos_token_id": [2], "pad_token_id": 0}
SAMPLED = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 40,
           "eos_token_id": [2], "pad_token_id": 0}


@unittest.skipUnless(HAVE, "needs torch and transformers with qwen3_5")
class ChunkedPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tiny_model()

    def full_logits(self, ids):
        with torch.inference_mode():
            return self.m(input_ids=torch.tensor([ids])).logits[0].float()

    def test_chunk_must_be_multiple_of_64(self):
        for bad in (0, 32, 100, 4095, "4096", None):
            with self.assertRaises(ValueError):
                hp.check_chunk(bad)
        self.assertEqual(hp.check_chunk(4096), 4096)

    def test_teacher_forced_logits_match_single_pass(self):
        """Every next-token distribution after a chunked prefill + cached single-token steps equals the
        single-pass forward over the same tokens."""
        ids = ids_of(400)
        ref = self.full_logits(ids)
        for chunk in (64, 128, 192):
            cache = hp.new_cache(self.m)
            hp.prefill(self.m, cache, ids, 0, 300, chunk, CPU)
            got = []
            with torch.inference_mode():
                for t in range(300, 400):
                    o = self.m(input_ids=torch.tensor([[ids[t]]]), past_key_values=cache, use_cache=True)
                    got.append(o.logits[0, -1].float())
            got = torch.stack(got)
            diff = (got - ref[300:400]).abs().max().item()
            self.assertLess(diff, 1e-4, f"chunk {chunk}: max |dlogit| {diff}")
            self.assertTrue(torch.equal(got.argmax(-1), ref[300:400].argmax(-1)))

    def test_prefill_tracks_cache_length_and_refuses_misaligned_start(self):
        ids = ids_of(200)
        cache = hp.new_cache(self.m)
        info = hp.prefill(self.m, cache, ids, 0, 199, 64, CPU)
        self.assertEqual((hp.cache_len(cache), info["prefill_chunks"]), (199, 4))
        with self.assertRaises(hp.CacheMismatch):
            hp.prefill(self.m, cache, ids, 150, 199, 64, CPU)      # cache holds 199, not 150

    def test_generate_equals_reference_greedy_and_sampled(self):
        ids = ids_of(333)
        for settings in (GREEDY, SAMPLED):
            for seed in (7, 8):
                ref = reference_generate(self.m, ids, settings, seed)
                rc = hp.RowCache(self.m, CPU, 128, carry=True)
                got, info = rc.run(ids, settings, seed, 60)
                self.assertEqual(got, ref, f"{settings['do_sample']=} {seed=}")
                self.assertEqual(info["prefill_tokens"], 332)
                self.assertGreater(len(got), len(ids))

    def test_generate_refuses_cache_of_wrong_length(self):
        ids = ids_of(100)
        cache = hp.new_cache(self.m)
        hp.prefill(self.m, cache, ids, 0, 98, 64, CPU)
        with self.assertRaises(hp.CacheMismatch):
            hp.generate(self.m, cache, ids, GREEDY, 0, 60, CPU)


@unittest.skipUnless(HAVE, "needs torch and transformers with qwen3_5")
class KVCarry(unittest.TestCase):
    """Phase 1 (think budget) then an injected cue then phase 2, as hf_continue's force path does."""

    @classmethod
    def setUpClass(cls):
        cls.m = tiny_model()

    def two_phase(self, carry, settings, seed=11):
        ids = ids_of(260)
        rc = hp.RowCache(self.m, CPU, 64, carry=carry)
        p1 = dict(settings, max_new_tokens=30, eos_token_id=[2, 5])
        seq, i1 = rc.run(ids, p1, seed, 60)
        cue = [9, 10, 11, 5]
        seq2, i2 = rc.run(seq + cue, settings, seed + 1, 60)
        return seq, seq2, i1, i2, rc

    def test_carry_equals_rebuild_and_reference(self):
        for settings in (GREEDY, SAMPLED):
            a, a2, _, ia2, rca = self.two_phase(True, settings)
            b, b2, _, ib2, rcb = self.two_phase(False, settings)
            self.assertEqual((a, a2), (b, b2))
            # reference for phase 2: a fresh full generate on the same context and seed
            self.assertEqual(a2, reference_generate(self.m, a + [9, 10, 11, 5], settings, 12))
            self.assertEqual(ia2["cache_reused_tokens"], len(a) - 1)  # everything phase 1 fed
            self.assertEqual(ia2["prefill_tokens"], 1 + 3)            # last phase-1 token + cue[:-1]
            self.assertEqual(ib2["cache_reused_tokens"], 0)
            self.assertEqual((rca.stats["rebuilds"], rcb.stats["rebuilds"]), (1, 2))

    def test_non_extending_sequence_rebuilds(self):
        rc = hp.RowCache(self.m, CPU, 64, carry=True)
        ids = ids_of(150)
        seq, _ = rc.run(ids, GREEDY, 1, 60)
        other = ids_of(150, seed=99)
        seq2, info = rc.run(other, GREEDY, 1, 60)
        self.assertEqual(info["cache_reused_tokens"], 0)
        self.assertEqual(seq2, reference_generate(self.m, other, GREEDY, 1))
        self.assertEqual(rc.stats["rebuilds"], 2)

    def test_tampered_cache_is_not_reused(self):
        """If the recorded ids and the cache length disagree, the cache is rebuilt, never trusted."""
        rc = hp.RowCache(self.m, CPU, 64, carry=True)
        ids = ids_of(150)
        seq, _ = rc.run(ids, GREEDY, 1, 60)
        rc.ids = rc.ids[:-3]                                  # bookkeeping no longer matches the cache
        _, info = rc.run(seq + [9], GREEDY, 2, 60)
        self.assertEqual(info["cache_reused_tokens"], 0)


@unittest.skipUnless(HAVE, "needs torch and transformers with qwen3_5")
class GuardTests(unittest.TestCase):
    def test_prediction_refuses_above_ceiling(self):
        g = hp.Guard(CPU, 22.5, {"base_gib": 16.6, "per_token_gib": 64 / (1 << 20), "per_chunk_token_gib": 0.0004})
        self.assertAlmostEqual(g.check(16384, 4096), 16.6 + 1.0 + 1.6384, places=3)
        with self.assertRaises(hp.MemoryGuard):
            g.check(16384, 16384)
        self.assertIsNone(hp.Guard(CPU, 22.5, None).check(10 ** 6, 4096))   # no fit -> no prediction

    def test_rowcache_checks_guard_before_any_compute(self):
        m = tiny_model()
        g = hp.Guard(CPU, 1.0, {"base_gib": 0.9, "per_token_gib": 0.001, "per_chunk_token_gib": 0.0})
        rc = hp.RowCache(m, CPU, 64, carry=True, guard=g)
        with self.assertRaises(hp.MemoryGuard):
            rc.run(ids_of(100), GREEDY, 0, 60)
        self.assertIsNone(rc.cache)                           # nothing was built


if __name__ == "__main__":
    unittest.main()
