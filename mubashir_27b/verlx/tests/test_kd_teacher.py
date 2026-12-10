"""verlx_harness/kd/{ckpt,teacher}.py: the layer-streamed Flash-Next teacher on CPU.

1. Architecture compatibility: the REAL Qwen3.8-Flash-Next-FP8 config builds (176.9B params on meta) and the
   loader's full mapping and shape validation pass on the REAL 131-shard header inventory (no weights).
2. Exactness: on a tiny synthetic checkpoint in the real on-disk layout, the streamed forward equals a fully
   resident transformers model carrying the same (FP8 round-tripped) weights, for every scoring output.
3. Failure handling: missing / truncated / unexpected tensors, wrong n-gram hashing buffers, non-finite weights,
   revision mismatch, and invalid score records are refused with explicit errors.
Skipped without a transformers that has qwen4_exp (5.17+)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

_WHY = None
try:
    import torch
    from transformers import Qwen4ExpTextConfig  # noqa: F401
    from verlx_harness.kd import ckpt as C, teacher as T
    from tests import kd_fixtures as FX
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)

PINS = Path(__file__).resolve().parents[1] / "verlx_harness" / "kd" / "pins"


def seqs(n=3, lens=(37, 50, 23), seed=3):
    g = torch.Generator().manual_seed(seed)
    return [{"id": f"s{i}", "ids": [FX.BOS] + torch.randint(3, FX.VOCAB, (L - 1,), generator=g).tolist(),
             "score_from": L // 3} for i, L in enumerate(lens[:n])]


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a if k != "positions")


@unittest.skipUnless(HAVE, "transformers with qwen4_exp not installed: " + str(_WHY))
class RealArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = T.load_text_config(PINS / "flashnext_fp8_config.json")
        cls.model = T.build_skeleton(cls.cfg)

    def test_real_config_builds(self):
        c = self.cfg
        self.assertEqual((c.num_hidden_layers, c.hidden_size, c.num_experts, c.num_experts_per_tok, c.hc_count,
                          c.vocab_size), (48, 2560, 512, 10, 4, 248320))
        n = sum(p.numel() for p in self.model.parameters())
        self.assertAlmostEqual(n / 1e9, 176.9, delta=0.1)
        self.assertIsNotNone(self.model.model.layers[1].ple)            # n-gram PLE lives in layer 1

    # test_mapping_on_real_inventory: removed in the portfolio export (needs material not exported; see PROVENANCE.md)

    def test_ngram_hash_tables_match_table_size(self):
        b = T.expected_ngram_buffers(self.cfg, 0)
        total = int(b["ngram_heads_offsets"][-1] + b["ngram_heads_vocab_sizes"][-1])
        self.assertEqual(-(-total // 128) * 128, 320_001_536)            # padded to the 128 divisor

    def test_config_derived_hash_buffers_equal_the_real_checkpoint(self):
        """Values read from the real checkpoint (pins/flashnext_ngram_buffers_real.json): the default seed 1234 is
        right, and the real n-gram weight_scale is ~2e-4, so a loader that drops it (transformers' dequantize=True
        path) would inflate every n-gram embedding ~5,000x; multiplying keeps |row| <= 448 * scale ~ 0.09."""
        real = json.loads((PINS / "flashnext_ngram_buffers_real.json").read_text())
        b = T.expected_ngram_buffers(self.cfg, 0)
        for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            self.assertEqual(b[k].tolist(), real[k]["value"], k)
        scale = real["ngram_embedding.weight_scale"]["value"][0]
        self.assertNotAlmostEqual(scale, 1.0, places=2)                 # dropping it is not a no-op
        self.assertLess(448 * scale, 0.1)
        self.assertGreater(1 / scale, 1000)

    def test_memory_plan_fits_a30(self):
        mp = T.memory_plan(self.cfg, 12288)
        self.assertLess(mp["layer_bf16_GiB"] + mp["lm_head_plus_embed_GiB"] + 4 * mp["hidden_per_microbatch_GiB"], 20)


@unittest.skipUnless(HAVE, "transformers with qwen4_exp not installed: " + str(_WHY))
class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root, cls.ref, _ = FX.teacher_ckpt()
        cls.seqs = seqs()
        cls.want = T.reference_scores(cls.ref, cls.seqs, close_id=FX.CLOSE, k=16)

    def test_streamed_equals_resident_fp32(self):
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        for mbt in (10_000, 100, 1):                                      # one batch, mixed, one per sequence
            got = st.score(self.seqs, close_id=FX.CLOSE, k=16, micro_batch_tokens=mbt)
            for g, w in zip(got, self.want):
                self.assertTrue(torch.equal(g["topk_ids"], w["topk_ids"]) or maxdiff(g, w) < 1e-5)
                self.assertLess(maxdiff(g, w), 2e-5, f"micro_batch_tokens={mbt}")
                self.assertTrue(torch.equal(g["positions"], w["positions"]))

    def test_offload_hidden_identical(self):
        a = T.StreamedTeacher(self.root, dtype=torch.float32).score(self.seqs, close_id=FX.CLOSE, k=16)
        b = T.StreamedTeacher(self.root, dtype=torch.float32, offload_hidden=True).score(self.seqs, close_id=FX.CLOSE, k=16)
        for x, y in zip(a, b):
            self.assertEqual(maxdiff(x, y), 0.0)

    def test_bf16_close_to_reference(self):
        got = T.StreamedTeacher(self.root, dtype=torch.bfloat16).score(self.seqs, close_id=FX.CLOSE, k=16)
        for g, w in zip(got, self.want):
            self.assertLess(float((g["target_logp"] - w["target_logp"]).abs().mean()), 0.05)
            self.assertLess(float((g["p_close"] - w["p_close"]).abs().max()), 0.02)

    def test_one_layer_resident_at_a_time(self):
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        seen = []
        orig = st.materialise

        def spy(i):
            r = orig(i)
            seen.append(sum(1 for L in st.layers if not next(L.parameters()).is_meta))
            return r
        st.materialise = spy
        st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)
        self.assertEqual(seen, [1] * st.cfg.num_hidden_layers)
        self.assertTrue(all(next(L.parameters()).is_meta for L in st.layers))
        self.assertEqual([s.layer for s in st.stats], list(range(st.cfg.num_hidden_layers)))

    def test_ngram_table_resident_and_reused_across_passes(self):
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        a = st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]
        rows = st._ngram_cache[1]
        b = st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]
        self.assertIs(st._ngram_cache[1], rows)                       # copied once, reused by later passes
        self.assertEqual(maxdiff(a, b), 0.0)
        mm = T.StreamedTeacher(self.root, dtype=torch.float32, ngram_resident=False)
        self.assertEqual(maxdiff(mm.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0], a), 0.0)
        self.assertEqual(mm._ngram_cache, {})

    def test_prefetch_advises_next_layer_without_changing_results(self):
        import os
        from unittest import mock
        calls = []
        fake = lambda fd, off, ln, adv: calls.append((off, ln))  # noqa: E731
        with mock.patch.object(os, "posix_fadvise", fake, create=True), \
                mock.patch.object(os, "POSIX_FADV_WILLNEED", 3, create=True):
            st = T.StreamedTeacher(self.root, dtype=torch.float32)
            got = st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]
        self.assertGreater(len(calls), 0)
        st.prefetch = False
        self.assertEqual(maxdiff(st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0], got), 0.0)

    def test_failure_mid_pass_leaves_no_layer_resident(self):
        """Review c2ec4a3d M7: the layer being computed is released even when its forward raises."""
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        orig = st.layers[2].forward
        def boom(*a, **k):
            raise RuntimeError("injected")
        st.layers[2].forward = boom
        with self.assertRaisesRegex(RuntimeError, "injected"):
            st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)
        self.assertTrue(all(next(L.parameters()).is_meta for L in st.layers))
        st.layers[2].forward = orig
        self.assertLess(maxdiff(st.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0],
                                T.StreamedTeacher(self.root, dtype=torch.float32).score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]), 1e-6)

    def test_top64_normalisation_and_full_vocab(self):
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        full = st.score(self.seqs[:1], close_id=FX.CLOSE, k=FX.VOCAB)[0]
        self.assertTrue(torch.allclose(full["topk_mass"], torch.ones_like(full["topk_mass"]), atol=1e-5))
        r64 = st.score(self.seqs[:1], close_id=FX.CLOSE, k=64)[0]
        self.assertTrue(((r64["topk_mass"] <= 1 + 1e-5) & (r64["topk_mass"] > 0)).all())
        # p_close is exact even when </think> is outside the top-k
        self.assertTrue(torch.allclose(r64["p_close"], full["p_close"], atol=1e-6))

    def test_vocab_bound_and_score_from_checked(self):
        st = T.StreamedTeacher(self.root, dtype=torch.float32)
        with self.assertRaises(ValueError):
            st.score([{"id": "x", "ids": [1, 2, FX.VOCAB], "score_from": 1}], close_id=FX.CLOSE, k=4)
        with self.assertRaises(ValueError):
            st.score([{"id": "x", "ids": [1, 2, 3], "score_from": 3}], close_id=FX.CLOSE, k=4)


@unittest.skipUnless(HAVE, "transformers with qwen4_exp not installed: " + str(_WHY))
class Failures(unittest.TestCase):
    def copy(self):
        root, _, _ = FX.teacher_ckpt()
        d = tempfile.mkdtemp(prefix="kd-bad-")
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copytree(root, d, dirs_exist_ok=True)
        return Path(d)

    def rewrite(self, d, fn):
        """Apply fn(dict of all tensors) and rewrite every shard of the checkpoint at d."""
        from safetensors.torch import save_file
        ck = C.CheckpointIndex(d)
        tensors = {n: ck.get(n).clone() for n in ck.weight_map}
        fn(tensors)
        files = sorted(set(ck.weight_map.values()))
        wm = {}
        for j, f in enumerate(files):
            part = {n: tensors[n] for n in sorted(tensors)[j::len(files)]}
            save_file(part, str(d / f))
            wm.update({n: f for n in part})
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))

    def score(self, d):
        T.StreamedTeacher(d, dtype=torch.float32).score(seqs(1), close_id=FX.CLOSE, k=4)

    def test_missing_expert(self):
        d = self.copy()
        self.rewrite(d, lambda t: t.pop("model.language_model.layers.2.mlp.experts.5.up_proj.weight"))
        with self.assertRaisesRegex(C.CheckpointError, "up_proj missing for experts \\[5\\]"):
            self.score(d)

    def test_missing_scale(self):
        d = self.copy()
        self.rewrite(d, lambda t: t.pop("model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale_inv"))
        with self.assertRaisesRegex(C.CheckpointError, "weight_scale_inv"):
            self.score(d)

    def test_missing_ngram_shard(self):
        d = self.copy()
        self.rewrite(d, lambda t: t.pop("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight"))
        with self.assertRaisesRegex(C.CheckpointError, "not contiguous"):
            self.score(d)

    def test_unexpected_tensor(self):
        d = self.copy()
        self.rewrite(d, lambda t: t.__setitem__("model.language_model.layers.0.mystery.weight", torch.zeros(2)))
        with self.assertRaisesRegex(C.CheckpointError, "unexpected checkpoint tensor"):
            self.score(d)

    def test_wrong_ngram_hash_buffer(self):
        d = self.copy()
        k = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        self.rewrite(d, lambda t: t.__setitem__(k, t[k] + 2))
        with self.assertRaisesRegex(C.CheckpointError, "config-derived"):
            self.score(d)

    def test_non_finite_weight(self):
        d = self.copy()
        k = "model.language_model.layers.3.self_attn.q_proj.weight"

        def poison(t):
            t[k][0, 0] = float("nan")
        self.rewrite(d, poison)
        with self.assertRaisesRegex(C.CheckpointError, "non-finite"):
            self.score(d)

    def test_shape_mismatch(self):
        d = self.copy()
        k = "model.language_model.layers.0.mlp.shared_expert.up_proj.weight"
        self.rewrite(d, lambda t: t.__setitem__(k, t[k][:-1].clone()))
        with self.assertRaisesRegex(C.CheckpointError, "shape mismatch"):
            self.score(d)

    def test_truncated_and_missing_shard_files(self):
        d = self.copy()
        f = sorted(d.glob("model-*.safetensors"))[0]
        data = f.read_bytes()
        f.write_bytes(data[: len(data) // 2])
        with self.assertRaisesRegex(C.CheckpointError, "truncated"):
            self.score(d)
        f.unlink()
        with self.assertRaisesRegex(C.CheckpointError, "missing shard file"):
            self.score(d)

    def test_revision_and_tokenizer_provenance(self):
        d = self.copy()
        pin = {"repo_id": "Qwen/Qwen3.8-Flash-Next-FP8", "revision": "236dfdf285828023ca3bcd3f37366c58a3469b13"}
        (d / "REVISION").write_text("deadbeef\n")
        with self.assertRaisesRegex(C.CheckpointError, "revision"):
            C.provenance(d, pin)
        (d / "REVISION").write_text(pin["revision"] + "\n")
        student = Path(tempfile.mkdtemp(prefix="kd-stu-"))
        self.addCleanup(shutil.rmtree, student, True)
        for f in C.TOKENIZER_FILES:
            shutil.copy(d / f, student / f)
        rec = C.provenance(d, pin, student)
        self.assertTrue(rec["tokenizer_identical_to_student"])
        self.assertEqual(rec["revision_on_disk"], pin["revision"])
        (student / "merges.txt").write_text("different\n")
        self.assertFalse(C.provenance(d, pin, student)["tokenizer_identical_to_student"])

    def test_verify_files_against_pin(self):
        d = self.copy()
        pin = {"files": {f.name: {"size": f.stat().st_size, "sha256": C.sha256_file(f)} for f in d.iterdir()
                         if f.is_file()}}
        rep = C.verify_files(d, pin, full_hash=True)
        self.assertEqual(rep["missing"], [])
        f = sorted(d.glob("model-*.safetensors"))[0]
        b = bytearray(f.read_bytes())
        b[-1] ^= 1
        f.write_bytes(bytes(b))
        with self.assertRaisesRegex(C.CheckpointError, "sha256 mismatch"):
            C.verify_files(d, pin, full_hash=True)

    def test_pinned_real_manifest(self):
        pins = C.load_pins()
        self.assertEqual(pins["teacher"]["revision"], "236dfdf285828023ca3bcd3f37366c58a3469b13")
        self.assertEqual(pins["teacher"]["total_bytes"], 185_563_783_577)
        self.assertEqual(sum(1 for f in pins["teacher"]["files"] if f.endswith(".safetensors")), 131)
        self.assertEqual(pins["teacher"]["files"]["tokenizer.json"]["sha256"],
                         pins["student"]["files"]["tokenizer.json"]["sha256"])

    def test_validate_scores_rejects_bad_records(self):
        good = {"positions": torch.arange(3).int(), "topk_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]).int(),
                "topk_logp": torch.log(torch.tensor([[0.5, 0.2], [0.6, 0.1], [0.9, 0.05]])),
                "p_close": torch.tensor([0.1, 0.2, 0.0]), "target_logp": torch.log(torch.tensor([0.5, 0.01, 0.9])),
                "topk_mass": torch.tensor([0.7, 0.7, 0.95])}
        T.validate_scores(good, vocab=10, k=2)
        for key, bad in (("topk_logp", torch.tensor([[0.1, -1.0]] * 3)), ("topk_ids", torch.tensor([[1, 1]] * 3).int()),
                         ("p_close", torch.tensor([1.5, 0, 0])), ("topk_mass", torch.tensor([1.2, 0.5, 0.5])),
                         ("target_logp", torch.tensor([0.0, float("nan"), 0.0]))):
            rec = dict(good, **{key: bad})
            with self.assertRaises(T.TeacherNumericsError, msg=key):
                T.validate_scores(rec, vocab=10, k=2)


if __name__ == "__main__":
    unittest.main()
