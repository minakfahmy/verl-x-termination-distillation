"""tools/gpuperf_bench.py: batched chunked prefill + batched generate must give the same greedy tokens as the
single-row frozen path (hf_prefill.prefill + generate), on a tiny random Qwen3.5 text model on the CPU.
Skipped when torch or a transformers with qwen3_5 is not installed (the Mac); run in a Turing CPU job."""
import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import torch
    from transformers import DynamicCache, GenerationConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from verlx_harness.backends import hf_prefill as hp
    from tests.test_hf_prefill import tiny_model, ids_of
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

ROOT = Path(__file__).resolve().parents[1]


def load_tool():
    spec = importlib.util.spec_from_file_location("gpuperf_bench", ROOT / "tools" / "gpuperf_bench.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["gpuperf_bench"] = m
    spec.loader.exec_module(m)
    return m


class RowChunk(unittest.TestCase):
    def test_row_chunk(self):
        t = load_tool()
        self.assertEqual([t.row_chunk(4096, b) for b in (1, 2, 4, 8, 16, 128)], [4096, 2048, 1024, 512, 256, 64])


@unittest.skipUnless(HAVE, "torch / transformers qwen3_5 not installed")
class Batched(unittest.TestCase):
    def test_batched_equals_single(self):
        t = load_tool()
        m, dev = tiny_model(), torch.device("cpu")
        rows = [ids_of(300, seed=s) for s in (3, 4, 5)]
        greedy = dict(do_sample=False, num_beams=1, max_new_tokens=12, eos_token_id=None, pad_token_id=0,
                      use_cache=True, temperature=None, top_p=None, top_k=None)
        single = []
        for r in rows:
            c = hp.new_cache(m)
            hp.prefill(m, c, r, 0, len(r) - 1, 128, dev)
            single.append(hp.generate(m, c, r, greedy, 0, 60.0, dev)[len(r):])
        c = DynamicCache(config=m.config.get_text_config(decoder=True))
        x, n = t.batched_prefill_fn(m, c, rows, 64, dev)
        self.assertEqual(n, 5)
        m.generation_config = GenerationConfig(**greedy)
        with torch.inference_mode():
            o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=c)
        self.assertEqual([o[i, 300:].tolist() for i in range(3)], single)

    def test_unequal_rows_refused(self):
        t = load_tool()
        m = tiny_model()
        with self.assertRaises(ValueError):
            t.batched_prefill_fn(m, hp.new_cache(m), [[1] * 10, [1] * 11], 64, torch.device("cpu"))

    def test_kernel_impls_reference(self):
        t = load_tool()
        d = t.kernel_impls(mq)
        self.assertEqual(sorted(d), sorted(t.KERNEL_FUNCS))
        for v in d.values():
            self.assertIn("new", v)


if __name__ == "__main__":
    unittest.main()
