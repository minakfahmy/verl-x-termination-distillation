"""verlx_harness/bench/sdgen.py: per-row seeded sampling, inline budget forcing, left-padded chunked prefill and
CPU input-embedding offload, on a tiny random Qwen3.5 text model on the CPU (tests/test_hf_prefill.tiny_model).
Skipped when torch or a transformers with qwen3_5 is not installed (the Mac); run in a Turing CPU job."""
import unittest

try:
    import torch
    from transformers import GenerationConfig, LogitsProcessorList
    from verlx_harness.bench import sdgen as sg
    from verlx_harness.backends import hf_prefill as hp
    from tests.test_hf_prefill import tiny_model, ids_of
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

CLOSE, STOP, PAD = 5, 2, 0
CUE = [7, CLOSE, 8]


def proc(seeds, *, think=10, answer=6, sample=True):
    return sg.SDGenProcessor(seeds, think_close_id=CLOSE, cue_ids=CUE, think_budget=think, answer_budget=answer,
                             stop_ids=[STOP], temperature=0.6, top_k=20, top_p=0.95, sample=sample)


def run(model, rows, p, *, chunk=64, pad=True):
    """Prefill (left-padded, chunked) + generate driven by the processor; returns the new tokens per row."""
    ids, mask = sg.left_pad(rows, PAD) if pad else (rows, [[1] * len(r) for r in rows])
    cache = hp.new_cache(model)
    x, m, _ = sg.padded_prefill(model, cache, ids, mask, chunk, torch.device("cpu"))
    model.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=sg.max_new_tokens_for(p.think_budget, len(p.cue), p.answer_budget),
        eos_token_id=[STOP], pad_token_id=PAD, temperature=None, top_p=None, top_k=None)
    with torch.inference_mode():
        o = model.generate(input_ids=x, attention_mask=m, past_key_values=cache,
                           logits_processor=LogitsProcessorList([p]))
    return [o[i, x.shape[1]:].tolist() for i in range(len(rows))]


def strip(seq):
    """Tokens up to and including the first stop (HF pads finished rows)."""
    return seq[:seq.index(STOP) + 1] if STOP in seq else seq


@unittest.skipUnless(HAVE, "torch / transformers qwen3_5 not installed")
class StateMachine(unittest.TestCase):
    def drive(self, p, toks):
        """Feed model-chosen tokens; forced tokens are taken from the processor."""
        out, it = [], iter(toks)
        while not p.all_done() and len(out) < 200:
            f = p.forced_token(0)
            t = f if f is not None else next(it)
            p.observe(0, t)
            out.append(t)
        return out

    def test_forced_cue_then_answer_cap(self):
        p = proc([1], think=4, answer=3, sample=False)
        out = self.drive(p, [30, 31, 32, 33, 40, 41, 42, 43, 44])
        self.assertEqual(out, [30, 31, 32, 33] + CUE + [40, 41, 42, STOP])
        s = p.summary()[0]
        self.assertEqual((s["think_tokens"], s["forced"], s["closed_naturally"], s["answer_tokens"],
                          s["answer_capped"], s["finish"], s["cue_tokens"]), (4, True, False, 3, True, "answer_cap", 3))

    def test_natural_close(self):
        p = proc([1], think=10, answer=5, sample=False)
        out = self.drive(p, [30, 31, CLOSE, 40, STOP])
        self.assertEqual(out, [30, 31, CLOSE, 40, STOP])
        s = p.summary()[0]
        self.assertEqual((s["think_tokens"], s["closed_naturally"], s["forced"], s["answer_tokens"], s["finish"]),
                         (2, True, False, 1, "stop"))

    def test_stop_inside_thinking(self):
        p = proc([1], sample=False)
        self.drive(p, [30, STOP])
        self.assertEqual(p.summary()[0]["finish"], "stop_in_think")

    def test_unfinished_is_length(self):
        p = proc([1], sample=False)
        p.observe(0, 30)
        self.assertEqual(p.summary()[0]["finish"], "length")

    def test_rejects_bad_config(self):
        with self.assertRaises(sg.SDGenError):
            sg.SDGenProcessor([1], think_close_id=CLOSE, cue_ids=[7, 8], think_budget=4, answer_budget=3,
                              stop_ids=[STOP])
        with self.assertRaises(sg.SDGenError):
            proc([], think=4)

    def test_helpers(self):
        self.assertEqual(sg.max_new_tokens_for(10240, 29, 4096), 14366)
        self.assertEqual(sg.left_pad([[1, 2, 3], [4]], 0), ([[1, 2, 3], [0, 0, 4]], [[1, 1, 1], [0, 0, 1]]))
        self.assertAlmostEqual(sg.static_batch_efficiency([10, 5, 5]), 20 / 30)
        self.assertEqual(sg.static_batch_efficiency([]), 0.0)


@unittest.skipUnless(HAVE, "torch / transformers qwen3_5 not installed")
class Sampler(unittest.TestCase):
    def test_inverse_cdf_matches_warped_distribution(self):
        """Empirical frequencies of the per-row sampler match the HF-warped probabilities."""
        torch.manual_seed(0)
        logits = torch.randn(1, 50) * 3
        ws = sg.build_warpers(0.6, 20, 0.95, None)
        s = logits.clone()
        for w in ws:
            s = w(torch.zeros(1, 1, dtype=torch.long), s)
        want = torch.softmax(s, -1)[0]
        n, counts = 4000, torch.zeros(50)
        p = proc([123], think=10 ** 9, answer=10 ** 9)
        for _ in range(n):
            out = p(torch.zeros(1, 1, dtype=torch.long), logits.clone())
            counts[int(torch.argmax(out[0]))] += 1
        freq = counts / n
        self.assertEqual(float(freq[want == 0].sum()), 0.0)          # never outside top-k / top-p
        self.assertLess(float((freq - want).abs().max()), 0.03)

    def test_rows_use_their_own_streams(self):
        """Row 0's draws are the same whether or not another row is in the batch."""
        logits = torch.randn(2, 50) * 2
        a = proc([7], think=10 ** 9, answer=10 ** 9)
        b = proc([7, 99], think=10 ** 9, answer=10 ** 9)
        for _ in range(30):
            ta = int(torch.argmax(a(torch.zeros(1, 1, dtype=torch.long), logits[:1].clone())[0]))
            tb = int(torch.argmax(b(torch.zeros(2, 1, dtype=torch.long), logits.clone())[0]))
            self.assertEqual(ta, tb)


@unittest.skipUnless(HAVE, "torch / transformers qwen3_5 not installed")
class TinyModel(unittest.TestCase):
    def test_left_padded_batch_equals_single_rows_greedy(self):
        """Linear-attention padding: a left-padded batch of unequal prompts gives each row exactly the tokens it
        gets alone (greedy through the processor, chunked prefill crossing the padding boundary)."""
        m = tiny_model()
        rows = [ids_of(150, seed=3), ids_of(97, seed=4), ids_of(41, seed=5)]
        single = [strip(run(m, [r], proc([1], think=12, answer=8, sample=False), pad=False)[0]) for r in rows]
        batched = [strip(s) for s in run(m, rows, proc([1, 1, 1], think=12, answer=8, sample=False), chunk=32)]
        self.assertEqual(batched, single)

    def test_sampled_batch_equals_single_rows(self):
        """Per-row seeds: sampled rows in a padded batch reproduce the same rows run alone (fp32 CPU)."""
        m = tiny_model()
        rows = [ids_of(120, seed=6), ids_of(60, seed=7)]
        single = [strip(run(m, [r], proc([s], think=12, answer=8), pad=False)[0]) for r, s in zip(rows, (11, 12))]
        batched = [strip(s) for s in run(m, rows, proc([11, 12], think=12, answer=8), chunk=48)]
        self.assertEqual(batched, single)

    def test_budget_structure_on_model(self):
        m = tiny_model()
        p = proc([3, 4, 5], think=10, answer=6)
        out = run(m, [ids_of(80, seed=s) for s in (8, 9, 10)], p)
        for seq, s in zip(out, p.summary()):
            seq = strip(seq)
            if s["forced"]:
                self.assertEqual(seq[10:13], CUE)
                self.assertEqual(s["think_tokens"], 10)
            else:
                self.assertTrue(s["closed_naturally"] or s["finish"] == "stop_in_think")
            if s["finish"] in ("stop", "answer_cap"):
                self.assertEqual(seq[-1], STOP)
                self.assertLessEqual(s["answer_tokens"], 6)

    def test_cpu_embedding_offload_is_exact(self):
        m = tiny_model()
        rows = [ids_of(90, seed=12), ids_of(70, seed=13)]
        ref = run(m, rows, proc([1, 2], think=12, answer=8, sample=False))
        n = sg.offload_input_embeddings(m, "cpu")
        self.assertEqual(n, 97 * 64 * 4)
        self.assertIsInstance(m.get_input_embeddings(), sg.CpuEmbedding)
        self.assertFalse(any(t is m.get_input_embeddings().weight for t in m.parameters()))
        self.assertEqual(run(m, rows, proc([1, 2], think=12, answer=8, sample=False)), ref)
        with self.assertRaises(sg.SDGenError):
            sg.offload_input_embeddings(m, "cpu")

    def test_offload_refuses_tied_embeddings(self):
        m = tiny_model()
        m.config.tie_word_embeddings = True
        with self.assertRaises(sg.SDGenError):
            sg.offload_input_embeddings(m, "cpu")


if __name__ == "__main__":
    unittest.main()
