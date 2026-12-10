#!/usr/bin/env python3
"""Batched inference throughput of the ULTRON 27B student (NF4, frozen C4096 load path) on one A30
(docs/GPU_PERF.md). GPU node only, inside one Slurm job. INFERENCE ONLY: torch.inference_mode throughout, no
backward pass, no optimizer, no weight change. Synthetic prompts only (deterministic pseudo-random lower-case words,
one seed per row, same generator as tools/swepro_decode_speed.py); nothing generated is executed or kept beyond token
ids and counts.

--env frozen  : the frozen P3 environment and the frozen model config, unchanged (HFBackend env-lock guard on).
--env kern    : the separate kernel venv (flash-linear-attention + causal-conv1d). The frozen model config is
                copied IN MEMORY with only env_lock pointed at that venv's own snapshot (--kern-lock), because the
                frozen lock records both packages as absent by design. Everything else (path, NF4, SDPA, template,
                sampling) is the frozen configuration. NOT a frozen-configuration run.

Grid, per prompt length L and batch size B (B distinct prompts of exactly L tokens, so no padding is needed):
  prefill  batched chunked prefill of ids[:, :-1] into one DynamicCache, chunk per row = max(64, 4096 // B) rounded to
           a multiple of 64 (keeps tokens per forward at the frozen 4096)      -> prefill tok/s = B*(L-1)/prefill_s
  decode   HF generate of exactly N new tokens per row (frozen sampling, stop ids disabled)
                                                                               -> aggregate B*N/decode_s, per-seq N/decode_s
  memory   torch peak allocated / reserved for the cell; the frozen 22.5 GiB ceiling is enforced with
           set_per_process_memory_fraction, so OOM means "does not fit under the operational ceiling".
After an OOM at (L, B) larger B at the same L are recorded as skipped.

Correctness (--correctness): 3 synthetic prompts (1024 / 4096 / 8192 tokens), batch 1, frozen chunked prefill, GREEDY
64 new tokens (stop ids disabled); token ids plus per-step top-1/top-2 logit margin are written so two runs (frozen vs
kern) can be compared offline (tools/gpuperf_compare.py).
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from verlx_harness.bench import gpu_wiring as gw  # noqa: E402

SEED = 20261019
CORR_LENGTHS = (1024, 4096, 8192)
CORR_NEW = 64
KERNEL_FUNCS = ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                "torch_recurrent_gated_delta_rule")


def synthetic_text(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = ["".join(rng.choice(letters) for _ in range(rng.randint(3, 9))) for _ in range(2000)]
    return " ".join(rng.choice(vocab) for _ in range(n_words))


def row_chunk(frozen_chunk: int, b: int) -> int:
    return max(64, (frozen_chunk // b) // 64 * 64)


class FallbackLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        m = record.getMessage()
        if "falling back" in m or "fast path" in m.lower():
            self.msgs.append(m[:300])


def kernel_impls(mod) -> dict:
    """Which implementation each hub-fallback wrapper in modeling_qwen3_5 resolved to: BFS over __wrapped__ and
    closure functions for the transformers wrapper whose free variables include `is_new_implementation`."""
    out = {}
    for name in KERNEL_FUNCS:
        todo, seen, found = [getattr(mod, name, None)], set(), None
        while todo and found is None and len(seen) < 50:
            f = todo.pop(0)
            if f is None or id(f) in seen:
                continue
            seen.add(id(f))
            code, cells = getattr(f, "__code__", None), getattr(f, "__closure__", None) or ()
            free = dict(zip(code.co_freevars, cells)) if code is not None else {}
            if "is_new_implementation" in free and "implementation" in free:
                impl = free["implementation"].cell_contents
                found = {"new": bool(free["is_new_implementation"].cell_contents),
                         "impl": f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}"}
                break
            todo.append(getattr(f, "__wrapped__", None))
            for c in cells:
                try:
                    v = c.cell_contents
                except ValueError:
                    continue
                if callable(v):
                    todo.append(v)
        out[name] = found or {"new": None, "impl": "wrapper not found"}
    return out


def batched_prefill_fn(model, cache, ids: list, chunk: int, dev):
    """Chunked prefill of ids[:, :-1] (B equal-length rows, no padding) into `cache`; returns (ids tensor, n chunks)."""
    import torch
    from verlx_harness.backends import hf_prefill as hp
    B, L = len(ids), len(ids[0])
    if any(len(r) != L for r in ids):
        raise ValueError("rows must have equal length (no padding path)")
    hp.check_chunk(chunk)
    x_all = torch.tensor(ids, dtype=torch.long, device=dev)
    s, n = 0, 0
    with torch.inference_mode():
        while s < L - 1:
            e = min(s + chunk, L - 1)
            model(input_ids=x_all[:, s:e], attention_mask=torch.ones((B, e), dtype=torch.long, device=dev),
                  position_ids=torch.arange(s, e, device=dev).unsqueeze(0).expand(B, -1),
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
            n += 1
            s = e
    if hp.cache_len(cache) != L - 1:
        raise hp.CacheMismatch(f"cache holds {hp.cache_len(cache)} != {L - 1}")
    return x_all, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", choices=("frozen", "kern"), required=True)
    ap.add_argument("--kern-lock", default=None)
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--cells", default="", help="extra independent L:B cells after the grid, e.g. 2048:16,16384:3")
    ap.add_argument("--correctness", action="store_true")
    a = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("refusing to load the model outside a Slurm job")
    lengths = [int(x) for x in a.lengths.split(",")]
    batches = [int(x) for x in a.batches.split(",")]
    cells = [tuple(int(v) for v in c.split(":")) for c in a.cells.split(",") if c]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fz, mc = gw.frozen_config(REPO)
    if a.env == "kern":
        if not (a.kern_lock and os.path.isabs(a.kern_lock) and os.path.isfile(a.kern_lock)):
            raise SystemExit("--env kern needs an absolute --kern-lock snapshot of the kernel venv")
        mc = dict(mc, env_lock=a.kern_lock, name=mc["name"] + "-KERNEL-VENV-NOT-FROZEN")
    sys.path.insert(0, str(Path(a.ultron_core).resolve()))
    fb = FallbackLog()
    logging.getLogger("transformers").addHandler(fb)
    import torch
    from transformers import DynamicCache, GenerationConfig, MaxTimeCriteria, StoppingCriteriaList
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from ultron_eval.backends.hf import HFBackend
    from verlx_harness.backends import hf_prefill as hp

    t0 = time.time()
    gen = gw.gen_cfg(fz, seed=SEED, max_new_tokens=a.new_tokens, name="verlx-gpuperf")
    backend = HFBackend(mc, gen, {"items": [], "batch_size": 1})
    enc = gw.Encoder(backend, fz, mc)
    load_s = time.time() - t0
    model, dev = backend.model, backend.rt.device
    inf = gw.inference_block(fz)
    frozen_chunk, ceiling = inf["prefill_chunk"], inf["memory_ceiling_gib"]
    guard = hp.Guard(dev, ceiling)
    cap = guard.cap()
    impls = kernel_impls(mq)
    print("KERNELS", json.dumps(impls), flush=True)
    tail = enc.encode("x")[-6:]
    max_l = max(lengths + list(CORR_LENGTHS) + [c[0] for c in cells])
    max_b = max(batches + [c[1] for c in cells])
    t1 = time.time()
    rows_ids = []
    for r in range(max(max_b, len(CORR_LENGTHS))):
        full = enc.encode(synthetic_text(int(max_l * 0.75) + 2000, SEED + r))
        if len(full) < max_l:
            raise SystemExit(f"synthetic prompt {r} too short: {len(full)} tokens")
        rows_ids.append(full)
    print(f"prompts tokenized in {time.time() - t1:.1f}s", flush=True)

    def prompt(r, L):
        return rows_ids[r][:L - len(tail)] + tail

    def batched_prefill(cache, ids, chunk):
        return batched_prefill_fn(model, cache, ids, chunk, dev)

    def generate(cache, x_all, settings, seed, scores=False):
        model.generation_config = GenerationConfig(**settings)
        torch.manual_seed(seed)
        stop = StoppingCriteriaList([MaxTimeCriteria(max_time=900.0)])
        with torch.inference_mode():
            return model.generate(input_ids=x_all, attention_mask=torch.ones_like(x_all), past_key_values=cache,
                                  stopping_criteria=stop, return_dict_in_generate=True, output_scores=scores)

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    # warm-up (not reported): 512-token prompt, 8 new tokens
    c = DynamicCache(config=model.config.get_text_config(decoder=True))
    x, _ = batched_prefill(c, [prompt(0, 512)], frozen_chunk)
    generate(c, x, dict(backend.settings, max_new_tokens=8, eos_token_id=None), SEED)
    del c, x
    free()

    results = {"job": os.environ.get("SLURM_JOB_ID"), "env": a.env, "sys_prefix": sys.prefix,
               "torch": torch.__version__, "torch_cuda": torch.version.cuda, "kernels": impls,
               "model_cfg_name": mc["name"], "env_lock": mc["env_lock"],
               "backend_env": backend._info.get("env"), "frozen_config_sha256": gw.FROZEN_SHA,
               "settings": {k: backend.settings.get(k) for k in ("do_sample", "temperature", "top_p", "top_k")},
               "frozen_prefill_chunk": frozen_chunk, "ceiling_gib": ceiling, "cap": cap,
               "new_tokens": a.new_tokens, "load_s": round(load_s, 1),
               "gpu": torch.cuda.get_device_name(dev), "grid": [], "correctness": []}

    def dump():
        results["fallback_warnings"] = fb.msgs
        (out / "gpuperf.json").write_text(json.dumps(results, indent=1))

    plan = [[(L, B, "grid") for B in batches] for L in lengths] + [[(L, B, "cell")] for L, B in cells]
    for group in plan:
        oom_at = None
        for L, B, kind in group:
            row = {"prompt_tokens": L, "batch": B, "kind": kind, "chunk_per_row": row_chunk(frozen_chunk, B)}
            if oom_at is not None:
                row.update(status="skipped_after_oom", oom_batch=oom_at)
                results["grid"].append(row)
                print(json.dumps(row), flush=True)
                continue
            if L + a.new_tokens > fz["context"]["max_context_tokens"]:
                raise SystemExit("length exceeds the frozen context")
            free()
            torch.cuda.reset_peak_memory_stats(dev)
            cache, x_all, stage = None, None, "prefill"
            try:
                cache = DynamicCache(config=model.config.get_text_config(decoder=True))
                ids = [prompt(r, L) for r in range(B)]
                torch.cuda.synchronize(dev)
                tp = time.monotonic()
                x_all, nch = batched_prefill(cache, ids, row["chunk_per_row"])
                torch.cuda.synchronize(dev)
                pre_s = time.monotonic() - tp
                row.update(prefill_s=round(pre_s, 2), prefill_chunks=nch, prefill_tok_s=round(B * (L - 1) / pre_s, 1),
                           peak_after_prefill_reserved_gib=round(torch.cuda.max_memory_reserved(dev) / 2**30, 2))
                stage = "decode"
                settings = dict(backend.settings, max_new_tokens=a.new_tokens, eos_token_id=None)
                td = time.monotonic()
                o = generate(cache, x_all, settings, SEED + 1000 * B + L)
                torch.cuda.synchronize(dev)
                dec_s = time.monotonic() - td
                new = o.sequences.shape[1] - L
                row.update(status="ok", new_tokens_per_row=int(new), decode_s=round(dec_s, 2),
                           decode_tok_s_aggregate=round(B * new / dec_s, 2), decode_tok_s_per_seq=round(new / dec_s, 2),
                           ms_per_step=round(1000 * dec_s / max(new, 1), 1))
                del o
            except torch.OutOfMemoryError as e:
                row.update(status="oom", oom_stage=stage, error=str(e)[:200])
                oom_at = B
            row.update(peak_allocated_gib=round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved(dev) / 2**30, 2))
            del cache, x_all
            free()
            results["grid"].append(row)
            print(json.dumps(row), flush=True)
            dump()

    if a.correctness:
        greedy = dict(backend.settings, do_sample=False, temperature=None, top_p=None, top_k=None, min_p=None,
                      max_new_tokens=CORR_NEW, eos_token_id=None)
        for i, L in enumerate(CORR_LENGTHS):
            free()
            ids = prompt(i, L)
            cache = hp.new_cache(model)
            hp.prefill(model, cache, ids, 0, L - 1, frozen_chunk, dev)
            o = generate(cache, torch.tensor([ids], dtype=torch.long, device=dev), greedy, SEED, scores=True)
            new = o.sequences[0, L:].tolist()
            margins, top1 = [], []
            for s in o.scores:
                v, _ = torch.topk(s[0].float(), 2)
                top1.append(round(float(v[0]), 4))
                margins.append(round(float(v[0] - v[1]), 4))
            rec = {"prompt": i, "prompt_tokens": L, "prompt_seed": SEED + i, "new_ids": new, "top1_logit": top1,
                   "top1_top2_margin": margins}
            results["correctness"].append(rec)
            print("CORR", json.dumps({"prompt": i, "L": L, "first8": new[:8], "min_margin": min(margins)}), flush=True)
            del cache, o
            dump()
    dump()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
