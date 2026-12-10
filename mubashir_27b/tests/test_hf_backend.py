"""B3: the real-model (transformers) backend, validated on CPU with a mock tokenizer and runtime.

The mock tokenizer is character-level but uses Qwen3.8's real special-token ids, and its chat
template reproduces the behaviour that matters (system/user turns, an assistant header, and the
generation prompt "<think>\\n" with thinking on or an empty think block with thinking off). The
mock runtime behaves like transformers' generate(): it returns padded prompt + continuation,
pads finished rows with the pad id, and can raise OOM / fatal CUDA errors or run out the clock.
torch is never imported (tests/test_hf_torch_import.py checks that importing the backend is lazy).
"""
import copy
import json
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

from ultron_eval import runner
from ultron_eval.backends import BackendFatalError, BackendInitError, Request
from ultron_eval.backends import hf
from ultron_eval.backends.hf import (ChatFormatter, HFBackend, generation_settings, left_pad,
                                     resolve_path, split_continuation, validate_gen_cfg,
                                     validate_model_cfg, verify_integrity)
from ultron_eval.common import sha256_hex
from ultron_eval.evaluate import evaluate
from ultron_eval.runner import RunError, all_records, run
from ultron_eval.scorers.extract import strict_answer
from ultron_eval.suite import Suite
from ultron_eval.tasks import TASKS

from .fixtures import REPO, load_cfg, mini_suite, outcome_view, tmpdir

QUIET = {"log": lambda *_: None}
SPECIAL = {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046,
           "<think>": 248068, "</think>": 248069}
IM_END, EOT = 248046, 248044
CHAR_BASE = 300000                     # character ids never collide with special ids


class MockTokenizer:
    chat_template = "mock-qwen-template v1 {% enable_thinking reasoning_effort %}"

    def __init__(self):
        self.template_calls, self.encode_calls = [], []

    def __len__(self):
        return 248077

    def convert_tokens_to_ids(self, t):
        return SPECIAL.get(t)

    def encode(self, text, add_special_tokens=True):
        self.encode_calls.append(add_special_tokens)
        ids, i = [], 0
        while i < len(text):
            for s, v in SPECIAL.items():
                if text.startswith(s, i):
                    ids.append(v)
                    i += len(s)
                    break
            else:
                ids.append(CHAR_BASE + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is False and clean_up_tokenization_spaces is False
        inv = {v: k for k, v in SPECIAL.items()}
        return "".join(inv[i] if i in inv else chr(i - CHAR_BASE) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        assert tokenize is False
        self.template_calls.append(dict(kw))
        thinking = kw.get("enable_thinking", True)
        out = ""
        if thinking:
            out += f"<|im_start|>system\nReasoning effort is set to {kw.get('reasoning_effort', 'xhigh')}.<|im_end|>\n"
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")
        return out


def user_text(tok, ids):
    text = tok.decode(ids)
    return text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


class FakeOOM(Exception):
    pass


class MockRuntime:
    """script(user_prompt, settings, seed) -> (kind, text) with kind in stop/length/timeout/raw."""

    def __init__(self, script=None, memory=True, env_error=None, load_error=None, vocab=248320,
                 fail=None, tamper=None):
        self.tok = MockTokenizer()
        self.script = script or (lambda p, s, seed: ("stop", "FINAL ANSWER:\nnothing"))
        self.mem, self.env_error, self.load_error, self.vocab = memory, env_error, load_error, vocab
        self.fail, self.tamper = fail, tamper
        self.calls, self.loads, self.released, self.after_errors = [], 0, 0, 0
        self._peak = 0

    def environment(self, spec):
        if self.env_error:
            raise BackendInitError(self.env_error)
        return {"mock": True}

    def load_tokenizer(self, path):
        return self.tok

    def load_model(self, path, spec):
        self.loads += 1
        if self.load_error:
            raise BackendInitError(self.load_error)
        return "MODEL", {"seconds": 1.5, "architecture": spec["architecture"], "vocab_size": self.vocab,
                         "max_position_embeddings": 262144, "allocated_after_load_bytes": 17 * 2 ** 30}

    def generate(self, model, ids, mask, settings, seed, timeout_s):
        self.calls.append({"ids": ids, "mask": mask, "settings": settings, "seed": seed})
        if self.fail:
            exc = self.fail(len(self.calls))
            if exc:
                raise exc
        rows, sleep = [], 0.0
        for row, m in zip(ids, mask):
            prompt = [t for t, keep in zip(row, m) if keep]
            kind, text = self.script(user_text(self.tok, prompt), settings, seed)
            gen = self.tok.encode(text) if kind != "raw" else list(text)
            if kind == "stop":
                gen = gen + [IM_END]
            elif kind == "length":
                gen = (gen + [CHAR_BASE + ord("x")] * settings["max_new_tokens"])[:settings["max_new_tokens"]]
            elif kind == "timeout":
                sleep = timeout_s * 1.2
            rows.append(gen)
        time.sleep(sleep)
        steps = max(len(g) for g in rows)
        out = [list(row) + g + [EOT] * (steps - len(g)) for row, g in zip(ids, rows)]
        if self.tamper:
            out = self.tamper(out)
        self._peak = 18 * 2 ** 30 + len(ids) * 2 ** 28
        return out

    def memory(self):
        if not self.mem:
            return None
        return {"allocated": 17 * 2 ** 30, "reserved": 19 * 2 ** 30, "peak_allocated": self._peak,
                "peak_reserved": self._peak + 2 ** 29, "total": 24 * 2 ** 30}

    def reset_peak(self):
        self._peak = 0

    def classify(self, exc):
        if isinstance(exc, FakeOOM):
            return "oom"
        return "fatal" if "CUDA error" in str(exc) else "error"

    def after_error(self):
        self.after_errors += 1

    def hardware(self):
        return {"device": "mock:0", "gpu_name": "Mock A30"}

    def release(self, model):
        self.released += 1


MODEL_ROOT = tmpdir()
os.makedirs(os.path.join(MODEL_ROOT, "Qwen3.8-27B"), exist_ok=True)


def model_cfg(**over):
    cfg = copy.deepcopy(load_cfg("models", "qwen3.8-27b-nf4"))
    sha = sha256_hex(MockTokenizer.chat_template)
    cfg.update(path="${ULTRON_TEST_MODEL_ROOT}/Qwen3.8-27B", integrity_manifest=None, env_lock=None,
               chat_format=f"mock sha256:{sha}")
    cfg["chat"]["template_sha256"] = sha
    cfg.update(over)
    return cfg


def gen_n(**over):
    return dict(load_cfg("gen", "N"), **dict({"timeout_s": 0.3}, **over))


def gen_t(**over):
    return dict(load_cfg("gen", "T"), **dict({"timeout_s": 0.3}, **over))


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


ENV = {"ULTRON_TEST_MODEL_ROOT": MODEL_ROOT, "SLURM_JOB_ID": "999"}


def backend(gen=None, rt=None, items=(), batch_size=1, cfg=None):
    with mock.patch.dict(os.environ, ENV):
        return HFBackend(cfg or model_cfg(), gen or gen_n(), {"items": list(items), "batch_size": batch_size},
                         runtime=rt or MockRuntime())


def req(prompt, item_id="t/0", seed=7):
    return Request(item_id, "logic.knights", prompt, seed, 1)


# ---------------------------------------------------------------- pure logic

class TestPureLogic(unittest.TestCase):
    def test_left_pad(self):
        ids, mask, w = left_pad([[5, 6, 7], [9]], 0)
        self.assertEqual((ids, mask, w), ([[5, 6, 7], [0, 0, 9]], [[1, 1, 1], [0, 0, 1]], 3))

    def test_split_continuation(self):
        stops = [IM_END, EOT]
        self.assertEqual(split_continuation([1, 2, IM_END, EOT, EOT], stops, 10), ([1, 2], IM_END, "stop", 3))
        self.assertEqual(split_continuation([IM_END], stops, 10), ([], IM_END, "stop", 1))
        self.assertEqual(split_continuation([1, 2, 3], stops, 3), ([1, 2, 3], None, "length", 3))
        self.assertEqual(split_continuation([1, 2], stops, 3), ([1, 2], None, "timeout", 2))
        # the stop token produced as the very last allowed token is a stop, not a truncation
        self.assertEqual(split_continuation([1, 2, EOT], stops, 3), ([1, 2], EOT, "stop", 3))

    def test_generation_settings_replace_checkpoint_defaults(self):
        n = generation_settings(gen_n(), [IM_END, EOT], EOT)
        self.assertEqual(n, {"do_sample": False, "num_beams": 1, "max_new_tokens": 2048,
                             "repetition_penalty": 1.0, "eos_token_id": [IM_END, EOT], "pad_token_id": EOT,
                             "use_cache": True, "temperature": None, "top_p": None, "top_k": None,
                             "min_p": None})
        t = generation_settings(gen_t(), [IM_END, EOT], EOT)
        self.assertEqual((t["do_sample"], t["temperature"], t["top_p"], t["top_k"], t["min_p"],
                          t["max_new_tokens"]), (True, 1.0, 0.95, 20, 0.0, 8192))

    def test_real_qwen_config_and_arm_configs_validate(self):
        cfg = load_cfg("models", "qwen3.8-27b-nf4")
        validate_model_cfg(cfg)
        validate_gen_cfg(load_cfg("gen", "N"), cfg, batch_size=8)
        validate_gen_cfg(load_cfg("gen", "T"), cfg, batch_size=1)
        self.assertIn(cfg["chat"]["template_sha256"], cfg["chat_format"])

    def test_invalid_model_configs(self):
        base = load_cfg("models", "qwen3.8-27b-nf4")
        cases = {
            "missing field 'revision'": {k: v for k, v in base.items() if k != "revision"},
            "unknown fields": dict(base, max_memory="20GiB"),
            "unsupported method": dict(base, quantization={"method": "gptq"}),
            "requires a CUDA device": dict(base, device="cpu"),
            "one device": dict(base, device="auto"),
            "attn_implementation": dict(base, attn_implementation="flash_attention_3"),
            "wrong type": dict(base, adapter="adapters/stage4c1"),
            "listed in special_tokens": dict(base, pad_token="<pad>"),
            "lowercase SHA-256": dict(base, chat=dict(base["chat"], template_sha256="abc")),
            "quantization: missing field 'double_quant'": dict(base, quantization={
                "method": "bitsandbytes-nf4", "compute_dtype": "bfloat16", "quant_storage": "uint8"}),
            "not in ('bfloat16'": dict(base, quantization=dict(base["quantization"], compute_dtype="fp8")),
        }
        for msg, cfg in cases.items():
            with self.subTest(msg), self.assertRaisesRegex(BackendInitError, msg.replace("(", r"\(")):
                validate_model_cfg(cfg)
        validate_model_cfg(dict(base, device="cpu", quantization={"method": "none", "dtype": "float32"}))

    def test_invalid_generation_configs_are_refused_not_defaulted(self):
        cfg = load_cfg("models", "qwen3.8-27b-nf4")
        cases = {
            "unknown fields": (gen_n(max_new_token=10), 1),
            "missing fields": ({k: v for k, v in gen_n().items() if k != "system_prompt"}, 1),
            "explicit reasoning_effort": (gen_t(reasoning_effort=None), 1),
            "must be null when thinking is off": (gen_n(reasoning_effort="low"), 1),
            "greedy decoding ignores": (gen_n(temperature=0.7), 1),
            "batch_size > 1": (gen_t(), 4),
            "top_p": (gen_t(top_p=1.5), 1),
            "room for the prompt": (gen_n(max_new_tokens=16384), 1),
            "repetition_penalty": (gen_n(repetition_penalty=0), 1),
        }
        for msg, (gen, bs) in cases.items():
            with self.subTest(msg), self.assertRaisesRegex(BackendInitError, msg):
                validate_gen_cfg(gen, cfg, bs)

    def test_resolve_path(self):
        root = tmpdir()
        self.assertEqual(resolve_path("${R}/", {"R": root}), root + "/")
        with self.assertRaisesRegex(BackendInitError, "not set"):
            resolve_path("${NOPE_ULTRON}/m", {})
        with self.assertRaisesRegex(BackendInitError, "absolute"):
            resolve_path("models/m", {})
        with self.assertRaisesRegex(BackendInitError, "not found"):
            resolve_path("${R}/missing", {"R": root})


class TestIntegrity(unittest.TestCase):
    def setUp(self):
        self.dir = tmpdir()
        files = {"config.json": b'{"a": 1}', "tokenizer.json": b"tok", "model-1.safetensors": b"w" * 100}
        entries = []
        for name, data in files.items():
            with open(os.path.join(self.dir, name), "wb") as f:
                f.write(data)
            entries.append({"path": name, "size": len(data), "sha256": sha256_hex(data)})
        self.manifest = os.path.join(self.dir, "manifest.json")
        with open(self.manifest, "w") as f:
            json.dump({"verified": True, "files": entries}, f)

    def test_ok_and_revision_metadata(self):
        r = verify_integrity(self.dir, self.manifest, "rev1")
        self.assertEqual((r["files"], r["small_files_hashed"], r["download_metadata_revision"]), (3, 3, None))
        meta = os.path.join(self.dir, ".cache", "huggingface", "download")
        os.makedirs(meta)
        with open(os.path.join(meta, "config.json.metadata"), "w") as f:
            f.write("rev1\netag\n")
        self.assertEqual(verify_integrity(self.dir, self.manifest, "rev1")["download_metadata_revision"], "rev1")
        with self.assertRaisesRegex(BackendInitError, "records revision rev1"):
            verify_integrity(self.dir, self.manifest, "rev2")

    def test_failures(self):
        with open(os.path.join(self.dir, "config.json"), "wb") as f:
            f.write(b'{"a": 2}')                    # same size, different content
        with self.assertRaisesRegex(BackendInitError, "config.json: SHA-256"):
            verify_integrity(self.dir, self.manifest, "r")
        os.remove(os.path.join(self.dir, "tokenizer.json"))
        with open(os.path.join(self.dir, "model-1.safetensors"), "ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(BackendInitError, "missing tokenizer.json.*size 101"):
            verify_integrity(self.dir, self.manifest, "r")

    def test_unverified_manifest_refused_and_none_recorded(self):
        with open(self.manifest, "w") as f:
            json.dump({"verified": False, "files": []}, f)
        with self.assertRaisesRegex(BackendInitError, "does not record a verified"):
            verify_integrity(self.dir, self.manifest, "r")
        self.assertEqual(verify_integrity(self.dir, None, "r"), {"status": "unverified"})

    def test_real_manifest_shape(self):
        with open(os.path.join(REPO, "data", "manifests", "model-qwen3.8-27b.json")) as f:
            m = json.load(f)
        self.assertTrue(m["verified"])
        self.assertTrue(all({"path", "size", "sha256"} <= set(e) for e in m["files"]))
        tmpl = [e for e in m["files"] if e["path"] == "chat_template.jinja"][0]
        self.assertEqual(tmpl["sha256"], load_cfg("models", "qwen3.8-27b-nf4")["chat"]["template_sha256"])


# ---------------------------------------------------------------- formatting and tokens

class TestFormatting(unittest.TestCase):
    def test_thinking_off_template_kwargs_prefix_and_tokens(self):
        rt = MockRuntime()
        b = backend(gen_n(), rt)
        f = b.fmt.format("  Who is a knight?\n")
        self.assertEqual(rt.tok.template_calls[-1], {"enable_thinking": False})  # no effort passed
        self.assertEqual(f.assistant_prefix, "<think>\n\n</think>\n\n")
        self.assertTrue(f.text.endswith("<|im_start|>user\nWho is a knight?<|im_end|>\n"
                                        "<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertNotIn("system", f.text)                        # system_prompt null, no thinking
        self.assertEqual(list(f.ids), rt.tok.encode(f.text))
        self.assertEqual(f.ids.count(SPECIAL["<|im_start|>"]), 2)  # specials parsed, not spelled
        self.assertTrue(all(c is False for c in rt.tok.encode_calls[:1]))

    def test_thinking_on_passes_effort_and_prefix_is_open_think(self):
        rt = MockRuntime()
        b = backend(gen_t(), rt)
        f = b.fmt.format("Q")
        self.assertEqual(rt.tok.template_calls[-1], {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertEqual(f.assistant_prefix, "<think>\n")
        self.assertIn("Reasoning effort is set to low", f.text)

    def test_system_prompt_only_when_configured(self):
        b = backend(gen_n(system_prompt="Be terse."))
        f = b.fmt.format("Q")
        self.assertTrue(f.text.startswith("<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nQ"))

    def test_template_hash_mismatch_is_an_incompatible_tokenizer(self):
        cfg = model_cfg()
        cfg["chat"]["template_sha256"] = "0" * 64
        cfg["chat_format"] = "x sha256:" + "0" * 64
        with self.assertRaisesRegex(BackendInitError, "incompatible tokenizer: chat template"):
            backend(cfg=cfg)

    def test_special_token_mismatch(self):
        cfg = model_cfg(special_tokens=dict(model_cfg()["special_tokens"], **{"<|im_end|>": 151645}))
        with self.assertRaisesRegex(BackendInitError, "special token ids"):
            backend(cfg=cfg)

    def test_assistant_header_mismatch(self):
        cfg = model_cfg()
        cfg["chat"]["assistant_header"] = "<|im_start|>model\n"
        with self.assertRaisesRegex(BackendInitError, "assistant header"):
            backend(cfg=cfg).fmt.format("Q")

    def test_model_vocab_smaller_than_tokenizer(self):
        with self.assertRaisesRegex(BackendInitError, "model vocab"):
            backend(rt=MockRuntime(vocab=1000))

    def test_preflight_rejects_long_prompts_before_loading_the_model(self):
        rt = MockRuntime()
        items = [{"item_id": "a", "prompt": "short"}, {"item_id": "b", "prompt": "y" * 15000}]
        with self.assertRaisesRegex(BackendInitError, r"1 prompts exceed the prompt budget of 14336.*'b \("):
            backend(gen_n(), rt, items=items)
        self.assertEqual(rt.loads, 0)                              # failed fast, nothing loaded

    def test_preflight_statistics_recorded(self):
        items = [{"item_id": "a", "prompt": "abc"}, {"item_id": "b", "prompt": "abcdef"}]
        d = backend(gen_n(), items=items).describe()
        self.assertEqual(d["formatting"]["preflight_prompts"], 2)
        self.assertEqual(d["formatting"]["assistant_prefixes"], ["<think>\n\n</think>\n\n"])
        pt = d["formatting"]["prompt_tokens"]
        self.assertEqual(pt["max"] - pt["min"], 3)


# ---------------------------------------------------------------- generation

class TestGeneration(unittest.TestCase):
    def test_batch_separates_prompt_from_continuation_and_counts_tokens(self):
        replies = {"short": ("stop", "FINAL ANSWER:\nA"), "a much longer prompt here": ("stop", "ok")}
        rt = MockRuntime(lambda p, s, seed: replies[p])
        b = backend(gen_n(), rt, batch_size=2)
        out = b.generate([req("short", "i/1"), req("a much longer prompt here", "i/2")])
        call = rt.calls[0]
        self.assertEqual(call["mask"][0][:5], [0] * 5)              # left padding on the short row
        self.assertEqual(len(call["ids"][0]), len(call["ids"][1]))
        for g, (prompt, (_, text)) in zip(out, replies.items()):
            f = b.fmt.format(prompt)
            self.assertEqual(g.finish_reason, "stop")
            self.assertEqual(g.text, "<think>\n\n</think>\n\n" + text)   # no prompt tokens leak in
            self.assertEqual(g.n_prompt_tokens, len(f.ids))
            self.assertEqual(g.n_output_tokens, len(text) + 1)          # + the stop token
            self.assertEqual(g.meta["output_token_ids"][-1], IM_END)
            self.assertEqual(rt.tok.decode(g.meta["output_token_ids"][:-1]), text)
            self.assertEqual(g.meta["stop_token_id"], IM_END)
        # the shorter reply was padded with EOT after its stop; padding is not counted as output
        self.assertEqual(out[0].n_output_tokens, len("FINAL ANSWER:\nA") + 1)
        self.assertEqual(out[0].meta["batch"]["rows"], 2)
        self.assertGreater(out[0].meta["batch"]["peak_allocated_bytes"], 0)

    def test_length_and_empty_reply(self):
        rt = MockRuntime(lambda p, s, seed: ("length", "FINAL ANSWER: maybe") if p == "L" else ("stop", ""))
        b = backend(gen_n(max_new_tokens=50), rt)
        g = b.generate([req("L")])[0]
        self.assertEqual((g.finish_reason, g.n_output_tokens), ("length", 50))
        self.assertEqual(len(g.text), len("<think>\n\n</think>\n\n") + 50)
        e = b.generate([req("E")])[0]
        self.assertEqual((e.finish_reason, e.text, e.n_output_tokens), ("stop", "<think>\n\n</think>\n\n", 1))

    def test_timeout_mixed_batch(self):
        rt = MockRuntime(lambda p, s, seed: ("timeout", "partial FINAL ANSWER") if p == "slow" else ("stop", "fast"))
        b = backend(gen_n(), rt, batch_size=2)
        fast, slow = b.generate([req("fast", "i/1"), req("slow", "i/2")])
        self.assertEqual((fast.finish_reason, fast.text), ("stop", "<think>\n\n</think>\n\nfast"))
        self.assertEqual(slow.finish_reason, "timeout")
        self.assertEqual(slow.text, "<think>\n\n</think>\n\npartial FINAL ANSWER")  # kept, never scored
        self.assertGreaterEqual(slow.meta["batch"]["wall_s"], 0.3)

    def test_early_stop_without_timeout_is_an_error_not_a_timeout(self):
        rt = MockRuntime(lambda p, s, seed: ("raw", [CHAR_BASE + 65] * 3))
        g = backend(gen_n(timeout_s=60), rt).generate([req("Q")])[0]
        self.assertEqual(g.finish_reason, "error")
        self.assertTrue(g.error.startswith("UNEXPLAINED_EARLY_STOP"))

    def test_runtime_returning_a_different_prompt_is_never_trusted(self):
        def tamper(out):
            out[0][0] += 1
            return out
        g = backend(gen_n(), MockRuntime(tamper=tamper)).generate([req("Q")])[0]
        self.assertEqual(g.finish_reason, "error")
        self.assertTrue(g.error.startswith("OUTPUT_PROMPT_MISMATCH"))

    def test_sampling_uses_the_per_item_seed_and_settings(self):
        rt = MockRuntime()
        b = backend(gen_t(), rt)
        b.generate([req("Q", seed=123456789012345)])
        self.assertEqual(rt.calls[0]["seed"], 123456789012345)
        s = rt.calls[0]["settings"]
        self.assertEqual((s["do_sample"], s["temperature"], s["top_k"]), (True, 1.0, 20))
        with self.assertRaisesRegex(ValueError, "exactly one request"):
            b.generate([req("Q"), req("R", "t/1")])

    def test_oom_and_generic_errors_become_retryable_item_errors(self):
        rt = MockRuntime(fail=lambda n: FakeOOM("CUDA out of memory. Tried to allocate 2 GiB") if n == 1
                         else ValueError("bad input") if n == 2 else None)
        b = backend(gen_n(), rt, batch_size=2)
        oom = b.generate([req("Q", "i/1"), req("R", "i/2")])
        self.assertEqual([g.finish_reason for g in oom], ["error", "error"])
        self.assertTrue(oom[0].error.startswith("CUDA_OOM: FakeOOM: CUDA out of memory"))
        self.assertEqual(oom[0].meta["error_kind"], "CUDA_OOM")
        gen_err = b.generate([req("Q", "i/1")])[0]
        self.assertTrue(gen_err.error.startswith("GENERATION_ERROR: ValueError: bad input"))
        ok = b.generate([req("Q", "i/1")])[0]
        self.assertEqual(ok.finish_reason, "stop")
        st = b.stats()
        self.assertEqual((st["oom_batches"], st["error_batches"], st["batches"]), (1, 2, 1))
        self.assertEqual(rt.after_errors, 2)                      # cache freed after each failure

    def test_fatal_cuda_error_raises_backend_fatal(self):
        rt = MockRuntime(fail=lambda n: RuntimeError("CUDA error: an illegal memory access"))
        with self.assertRaisesRegex(BackendFatalError, "CUDA_FATAL"):
            backend(gen_n(), rt).generate([req("Q")])

    def test_no_memory_metrics_are_invented_on_cpu(self):
        b = backend(gen_n(), MockRuntime(memory=False))
        g = b.generate([req("Q")])[0]
        self.assertNotIn("peak_allocated_bytes", g.meta["batch"])
        self.assertIsNone(b.stats()["peak_allocated_bytes"])

    def test_init_failures_surface_with_their_cause(self):
        for rt, msg in ((MockRuntime(env_error="CUDA unavailable"), "CUDA unavailable"),
                        (MockRuntime(load_error="CUDA_OOM while loading"), "CUDA_OOM while loading")):
            with self.subTest(msg), self.assertRaisesRegex(BackendInitError, msg):
                backend(gen_n(), rt)
        with mock.patch.dict(os.environ, {"ULTRON_TEST_MODEL_ROOT": "/nonexistent-ultron"}):
            with self.assertRaisesRegex(BackendInitError, "not found"):
                HFBackend(model_cfg(), gen_n(), {}, runtime=MockRuntime())

    def test_close_releases_the_model_once(self):
        rt = MockRuntime()
        b = backend(gen_n(), rt)
        b.close()
        b.close()
        self.assertEqual(rt.released, 1)


# ---------------------------------------------------------------- scoring interaction

class TestThinkingPrefixProtectsScoring(unittest.TestCase):
    """The hidden risk: with thinking on, Qwen's template writes "<think>\\n" into the PROMPT, so
    the continuation never contains the opening tag. Stored alone, a reply cut off inside its
    reasoning would be scored as if the reasoning were the answer."""

    def test_truncated_thinking_with_a_draft_answer_scores_no_answer(self):
        draft = "Let me try: FINAL ANSWER:\n{\"A\": \"knight\"} wait, check B"
        g = backend(gen_t(max_new_tokens=60), MockRuntime(lambda p, s, seed: ("length", draft))).generate([req("Q")])[0]
        self.assertEqual(g.finish_reason, "length")
        self.assertEqual(strict_answer(g.text), (None, "no_answer"))
        continuation = g.text[len(g.meta["assistant_prefix"]):]
        self.assertEqual(strict_answer(continuation)[1], "ok")   # what a naive backend would score

    def test_closed_thinking_answer_is_scored(self):
        reply = "B lies, so A...</think>\n\nFINAL ANSWER:\n{\"A\": \"knight\"}"
        g = backend(gen_t(), MockRuntime(lambda p, s, seed: ("stop", reply))).generate([req("Q")])[0]
        self.assertEqual(strict_answer(g.text), ('{"A": "knight"}', "ok"))


# ---------------------------------------------------------------- B2 integration

def gold_script(suite_dir, split="dev", wrong=()):
    """Mock 'model' answering from gold (test-only, like the fake backend), with chosen items
    answered wrongly through a truncated thinking draft."""
    s = Suite(suite_dir)
    items = s.items(split, s.tasks, True)
    gold = s.gold(split, items, variants=True, self_check=False)
    by_prompt = {}
    for it in items:
        ans = TASKS[it["task"]].gold_response(it["problem"], gold[it["item_id"]])
        by_prompt[it["prompt"].strip()] = (it["item_id"], ans)

    def script(prompt, settings, seed):
        iid, ans = by_prompt[prompt]
        if iid in wrong:
            return "length", "thinking... " + ans
        return "stop", ("Reasoning.</think>\n\n" if settings["do_sample"] else "") + ans
    return script, items


class MockHF(HFBackend):
    runtime_factory = None

    def __init__(self, model_cfg, gen_cfg, context):
        super().__init__(model_cfg, gen_cfg, context, runtime=MockHF.runtime_factory())


def go(out, gen=None, rt_factory=None, **kw):
    MockHF.runtime_factory = rt_factory or (lambda: MockRuntime(gold_script(mini_suite())[0]))
    kw.setdefault("split", "dev")
    kw.setdefault("batch_size", 4)
    with mock.patch.object(runner, "backend_class", lambda kind: MockHF), mock.patch.dict(os.environ, ENV):
        return run(mini_suite(), out, model_cfg(), gen or gen_n(), **kw, **QUIET)


class TestRunnerIntegration(unittest.TestCase):
    def test_end_to_end_run_evaluate_and_noop_resume(self):
        out = os.path.join(tmpdir(), "run")
        s = go(out)
        self.assertEqual((s["status"], s["terminal"]), ("complete", 30))
        recs, _ = all_records(out)
        self.assertTrue(all(r["backend_meta"]["assistant_prefix"] == "<think>\n\n</think>\n\n" for r in recs))
        quality, perf, scored = evaluate(out, mini_suite())
        self.assertEqual(quality["status"], "complete")
        self.assertTrue(all(r["score"] == 1.0 for r in scored), [r for r in scored if r["score"] != 1.0][:1])
        self.assertTrue(all(r["category"] == "correct" for r in scored))
        sess = quality["provenance"]["sessions"][0]
        self.assertEqual(sess["backend"]["backend_version"], "hf-1")
        self.assertEqual(sess["backend"]["tokenizer"]["stop_token_ids"], [IM_END, EOT])
        self.assertEqual(sess["backend_stats"]["batches"], 8)
        self.assertEqual(sess["hardware"]["gpu_name"], "Mock A30")
        self.assertEqual(perf["sessions"][0]["load_s"], 1.5)
        self.assertGreater(perf["sessions"][0]["peak_allocated_bytes"], 18 * 2 ** 30)
        self.assertEqual(perf["prompt_tokens"], sum(r["n_prompt_tokens"] for r in recs))
        shard = os.path.join(out, "generations", "shard-00-of-01.jsonl")
        before = read_bytes(shard)
        self.assertEqual(go(out)["generated"], 0)
        self.assertEqual(read_bytes(shard), before)

    def test_thinking_arm_scores_truncated_drafts_as_no_answer(self):
        script, items = gold_script(mini_suite(), wrong={"logic.knights/dev/L0/000"})
        out = os.path.join(tmpdir(), "run")
        go(out, gen=gen_t(), batch_size=1, rt_factory=lambda: MockRuntime(script))
        _, _, scored = evaluate(out, mini_suite())
        by = {r["item_id"]: r for r in scored}
        self.assertEqual(by["logic.knights/dev/L0/000"]["category"], "invalid:no_answer")
        self.assertEqual(sum(r["score"] for r in scored), len(scored) - 1)

    def test_sampling_arm_refuses_batching_before_loading(self):
        loads = []

        def factory():
            rt = MockRuntime()
            loads.append(rt)
            return rt
        with self.assertRaisesRegex(RunError, "batch_size > 1"):
            go(os.path.join(tmpdir(), "r"), gen=gen_t(), batch_size=4, rt_factory=factory)
        self.assertTrue(loads and all(rt.loads == 0 for rt in loads))   # refused before loading

    def test_oom_batch_is_retried_in_a_later_pass(self):
        out = os.path.join(tmpdir(), "run")
        script = gold_script(mini_suite())[0]
        s = go(out, rt_factory=lambda: MockRuntime(script, fail=lambda n: FakeOOM("CUDA out of memory") if n == 2 else None))
        self.assertEqual(s["status"], "complete")
        recs, _ = all_records(out)
        errs = [r for r in recs if r["status"] == "error"]
        self.assertEqual(len(errs), 4)
        self.assertTrue(all(r["error"].startswith("CUDA_OOM") and r["backend_meta"]["error_kind"] == "CUDA_OOM"
                            for r in errs))

    def test_fatal_error_stops_the_run_and_resume_completes(self):
        out = os.path.join(tmpdir(), "run")
        script = gold_script(mini_suite())[0]
        s = go(out, rt_factory=lambda: MockRuntime(script, fail=lambda n: RuntimeError("CUDA error: device-side assert") if n == 3 else None))
        self.assertEqual(s["status"], "backend_failed")
        self.assertIn("CUDA_FATAL", s["fatal_error"])
        recs, _ = all_records(out)
        self.assertEqual(len(recs), 12)                   # 2 good batches + the failed one; then stop
        self.assertEqual(sum(r["status"] == "error" for r in recs), 4)
        with open(os.path.join(out, "sessions.jsonl")) as f:
            end = [json.loads(l) for l in f][-1]
        self.assertEqual((end["status"], end["backend_stats"]["batches"]), ("backend_failed", 2))
        s2 = go(out)
        self.assertEqual((s2["status"], s2["terminal"]), ("complete", 30))
        ref = os.path.join(tmpdir(), "ref")
        go(ref)
        final = [r for r in all_records(out)[0] if r["status"] != "error"]
        no_attempt = lambda rows: [r[:3] + r[4:] for r in outcome_view(rows)]   # retried items: attempt 2
        self.assertEqual(no_attempt(final), no_attempt(all_records(ref)[0]))
        self.assertEqual(sorted(r["attempt"] for r in final).count(2), 4)

    def test_interrupt_and_resume_match_uninterrupted(self):
        out, ref = os.path.join(tmpdir(), "run"), os.path.join(tmpdir(), "ref")
        script = gold_script(mini_suite())[0]
        s = go(out, rt_factory=lambda: MockRuntime(script, fail=lambda n: KeyboardInterrupt() if n == 4 else None))
        self.assertTrue(s["interrupted"])
        go(out)
        go(ref)
        strip = lambda rs: [{k: v for k, v in r.items() if k not in ("session", "t_end", "crc", "batch", "backend_meta")}
                            for r in sorted(rs, key=lambda r: r["item_id"])]
        self.assertEqual(strip(all_records(out)[0]), strip(all_records(ref)[0]))

    def test_backend_init_failure_is_recorded_and_has_its_own_exit_code(self):
        out = os.path.join(tmpdir(), "run")
        with self.assertRaisesRegex(runner.BackendInitFailed, "CUDA unavailable"):
            go(out, rt_factory=lambda: MockRuntime(env_error="CUDA unavailable"))
        with open(os.path.join(out, "sessions.jsonl")) as f:
            ev = [json.loads(l) for l in f]
        self.assertEqual([e["event"] for e in ev], ["start", "end"])
        self.assertEqual(ev[1]["status"], "backend_init_failed")
        self.assertIn("CUDA unavailable", ev[1]["error"])
        self.assertEqual(all_records(out)[0], [])
        quality, _, _ = evaluate(out, mini_suite())      # failed session never fakes "mixed hardware"
        self.assertFalse(any("MIXED" in c for c in quality["caveats"]))
        # CLI: exit code 3, distinct from configuration errors (2) and incomplete runs (75)
        MockHF.runtime_factory = lambda: MockRuntime(env_error="CUDA unavailable")
        cfg = os.path.join(tmpdir(), "model.json")
        with open(cfg, "w") as f:
            json.dump(model_cfg(), f)
        gen = os.path.join(tmpdir(), "gen.json")
        with open(gen, "w") as f:
            json.dump(gen_n(), f)
        with mock.patch.object(runner, "backend_class", lambda kind: MockHF), mock.patch.dict(os.environ, ENV), \
                mock.patch("sys.stderr"):
            rc = runner.main(["--suite", mini_suite(), "--model", cfg, "--gen", gen, "--split", "dev",
                              "--out", os.path.join(tmpdir(), "cli")])
        self.assertEqual(rc, runner.EXIT_BACKEND_INIT)


class TestPilotSampling(unittest.TestCase):
    def test_sample_is_deterministic_level_spread_and_evaluable(self):
        from ultron_eval.runner import sample_items
        s = Suite(mini_suite())
        full = s.items("dev", s.tasks, True)
        a, b = sample_items(full, 1), sample_items(list(reversed(full)), 1)
        self.assertEqual(sorted(i["item_id"] for i in a), sorted(i["item_id"] for i in b))
        canon = [i for i in a if i["item_id"] == i["group_id"]]
        self.assertEqual(sorted(i["task"] for i in canon), sorted(s.tasks))
        self.assertTrue(all(i["group_id"] in {c["item_id"] for c in canon} for i in a))  # variants follow
        out = os.path.join(tmpdir(), "run")
        summary = go(out, limit_per_task=1)
        self.assertEqual((summary["status"], summary["planned_in_shard"]), ("complete", len(a)))
        with open(os.path.join(out, "run.json")) as f:
            self.assertEqual(json.load(f)["spec"]["suite"]["sample"]["per_task"], 1)
        quality, _, scored = evaluate(out, mini_suite())
        self.assertEqual((quality["status"], len(scored)), ("complete", len(a)))
        self.assertEqual(go(out, limit_per_task=1)["generated"], 0)        # resumable
        with self.assertRaisesRegex(RunError, "configuration mismatch"):
            go(out, limit_per_task=2)
        with self.assertRaisesRegex(RunError, "positive integer"):
            go(os.path.join(tmpdir(), "r"), limit_per_task=0)

    def test_fake_backend_and_cli_resume_with_a_sample(self):
        out = os.path.join(tmpdir(), "run")
        args = ["--suite", mini_suite(), "--model", os.path.join(REPO, "configs/models/fake-oracle70.json"),
                "--gen", os.path.join(REPO, "configs/gen/N.json"), "--split", "dev", "--out", out,
                "--limit-per-task", "2", "--batch-size", "3"]
        with mock.patch("sys.stdout"):
            self.assertEqual(runner.main(args), 0)
            self.assertEqual(runner.main(["--suite", mini_suite(), "--resume", out]), 0)
        quality, _, _ = evaluate(out, mini_suite())
        self.assertEqual(quality["status"], "complete")


class TestProbe(unittest.TestCase):
    def test_sweep_records_metrics_and_stops_at_oom(self):
        sys.path.insert(0, os.path.join(REPO, "tools"))
        try:
            import hf_probe
        finally:
            sys.path.pop(0)
        rt = MockRuntime(lambda p, s, seed: ("length", ""),
                         fail=lambda n: FakeOOM("CUDA out of memory") if n == 3 else None)
        b = backend(gen_n(), rt)
        rows = hf_probe.probe(b, [tuple(rt.tok.encode("<|im_start|>user\nQ<|im_end|>\n"))], [1, 2, 4, 8], 16,
                              log=lambda *_: None)
        self.assertEqual([r["batch_size"] for r in rows], [1, 2, 4])
        self.assertEqual(rows[1]["output_tokens"], 32)
        self.assertGreater(rows[1]["peak_allocated_bytes"], rows[0]["peak_allocated_bytes"])
        self.assertEqual(rows[2]["error_kind"], "oom")
        s = rt.calls[0]["settings"]
        self.assertEqual((s["min_new_tokens"], s["eos_token_id"], s["do_sample"]), (16, None, False))


class TestLazyTorchImport(unittest.TestCase):
    def test_importing_the_backend_does_not_import_torch(self):
        code = ("import sys; import ultron_eval.backends.hf, ultron_eval.runner, ultron_eval.evaluate; "
                "print(any(m in sys.modules for m in ('torch', 'transformers')))")
        r = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "False", r.stderr)


if __name__ == "__main__":
    unittest.main()
