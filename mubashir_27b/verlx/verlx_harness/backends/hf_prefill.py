"""Chunked prefill, KV-cache carry and a GPU memory guard for ULTRON's Qwen3.5 hybrid model.

Written 2026-10-16 (P0 inference optimisation, docs/P3INF_STAGE1B.md). Imports torch, so it is
loaded only inside an owner-approved Slurm GPU job or a CPU test with a tiny random model.

Why it exists (P3INF_STAGE1_REPORT section 7): hf_continue re-prefilled the prompt plus the saved
prefix in one forward pass per phase. Peak memory grew by about 420 KiB per prefilled token (fp32
gated-delta-rule transients of the 48 linear-attention value heads), so a 13-16k context came close to
the A30 limit and a 29k context could not fit.

Three changes, none of which touches ULTRON-Core or the model weights:
  * prefill(): feed the uncached part of a sequence in chunks of `chunk` tokens through the model's
    own forward with a DynamicCache. Full-attention layers append K/V; Gated DeltaNet layers carry their
    conv state and fp32 recurrent state across chunks (transformers 5.17 modeling_qwen3_5). Transients
    are then bounded by the chunk, not by the context.
  * generate(): HF generate() with that cache passed in. The cache holds every token except the
    last, so generate()'s own prefill is a single token, and its sampling loop, logits processors,
    stopping rules and RNG use are unchanged from ULTRON-Core's TorchRuntime.generate. (HF's built-in
    GenerationConfig.prefill_chunk_size cannot be used: it re-splits the whole input from position 0 and
    ignores tokens already in the cache, so it cannot be combined with a carried cache.)
  * RowCache: one cache per attempt. A later phase whose sequence extends the cached one reuses it
    (KV carry); anything else rebuilds it from scratch. Lengths are checked before and after every
    call, so a cache that does not hold exactly the expected tokens is never used.

Numerics: chunk sizes that are multiples of 64 keep the gated-delta-rule's internal 64-token blocks
aligned with a single-pass prefill, and the recurrent state stays fp32 in the cache. Full attention
in a chunk after the first uses SDPA with an explicit (rectangular) causal mask instead of
is_causal, and the matmul shapes differ, so logits match the single-pass reference to floating-point
tolerance, not bit for bit. tests/test_hf_prefill.py and the GPU probe (tools/p3inf_probe.py) measure it.
"""
from __future__ import annotations

import gc
import time

import torch
from transformers import DynamicCache, GenerationConfig, MaxTimeCriteria, StoppingCriteriaList

GIB = 1 << 30


class CacheMismatch(RuntimeError):
    """The cache does not hold the tokens it should; the caller must rebuild it."""


class MemoryGuard(RuntimeError):
    """A memory guard tripped: predicted or observed GPU memory above the configured ceiling."""


def check_chunk(chunk: int) -> int:
    if not (isinstance(chunk, int) and chunk >= 64 and chunk % 64 == 0):
        raise ValueError(f"prefill chunk must be a positive multiple of 64 (gated-delta-rule block), got {chunk!r}")
    return chunk


def new_cache(model):
    return DynamicCache(config=model.config.get_text_config(decoder=True))


def cache_len(cache) -> int:
    return int(cache.get_seq_length()) if cache is not None else 0


def prefill(model, cache, ids: list, start: int, end: int, chunk: int, device) -> dict:
    """Run ids[start:end] through the model in chunks, appending to `cache` (which must hold ids[:start])."""
    check_chunk(chunk)
    if cache_len(cache) != start:
        raise CacheMismatch(f"cache holds {cache_len(cache)} tokens, prefill expected to start at {start}")
    if not 0 <= start <= end <= len(ids):
        raise ValueError(f"bad prefill span {start}:{end} of {len(ids)}")
    t0, n_chunks = time.monotonic(), 0
    with torch.inference_mode():
        s = start
        while s < end:
            e = min(s + chunk, end)
            x = torch.tensor([ids[s:e]], dtype=torch.long, device=device)
            mask = torch.ones((1, e), dtype=torch.long, device=device)
            pos = torch.arange(s, e, dtype=torch.long, device=device).unsqueeze(0)
            model(input_ids=x, attention_mask=mask, position_ids=pos, past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
            n_chunks += 1
            if cache_len(cache) != e:
                raise CacheMismatch(f"after chunk {s}:{e} the cache holds {cache_len(cache)} tokens")
            s = e
    return {"prefill_tokens": end - start, "prefill_chunks": n_chunks, "prefill_s": round(time.monotonic() - t0, 3)}


def generate(model, cache, ids: list, settings: dict, seed: int, timeout_s: float, device) -> list:
    """ULTRON-Core TorchRuntime.generate, with a cache that already holds ids[:-1]. Returns prompt + new ids."""
    if cache_len(cache) != len(ids) - 1:
        raise CacheMismatch(f"generate needs the cache to hold {len(ids) - 1} tokens, it holds {cache_len(cache)}")
    x = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(x)
    model.generation_config = GenerationConfig(**settings)    # replace, as TorchRuntime.generate does
    torch.manual_seed(seed)
    stop = StoppingCriteriaList([MaxTimeCriteria(max_time=float(timeout_s))])
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=mask, past_key_values=cache, stopping_criteria=stop)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seq = out[0].tolist()
    # the last sampled token is never fed back, so the cache must now hold everything but it
    if cache_len(cache) != len(seq) - 1:
        raise CacheMismatch(f"after generate the cache holds {cache_len(cache)} tokens, expected {len(seq) - 1}")
    return seq


class Guard:
    """GPU memory ceiling (default 22.5 GiB of a 24 GiB A30).

    * cap(): torch.cuda.set_per_process_memory_fraction, so the caching allocator raises OutOfMemory
      instead of growing past the ceiling (CUDA context and non-torch allocations are outside it,
      which is why the ceiling sits ~1.5 GiB under the card's 24 GiB);
    * check(context): refuses a call whose predicted peak (calibrated by the probe job) is above the
      ceiling, before any memory is touched;
    * observe(): peak reserved bytes after a call; above the ceiling is a guard failure.
    """

    def __init__(self, device, ceiling_gib: float | None, model_fit: dict | None = None):
        self.device, self.ceiling_gib, self.fit = device, ceiling_gib, model_fit
        self.cuda = device.type == "cuda"

    def cap(self) -> dict:
        if not (self.cuda and self.ceiling_gib):
            return {"capped": False}
        total = torch.cuda.get_device_properties(self.device).total_memory
        frac = min(1.0, self.ceiling_gib * GIB / total)
        torch.cuda.set_per_process_memory_fraction(frac, self.device)
        return {"capped": True, "fraction": round(frac, 4), "total_bytes": total,
                "ceiling_bytes": int(self.ceiling_gib * GIB)}

    def predict_gib(self, context: int, chunk: int) -> float | None:
        """Linear fit from the probe: base + per_token * context + per_chunk_token * chunk (GiB)."""
        f = self.fit
        if not f:
            return None
        return f["base_gib"] + f["per_token_gib"] * context + f["per_chunk_token_gib"] * chunk

    def check(self, context: int, chunk: int):
        p = self.predict_gib(context, chunk)
        if p is not None and self.ceiling_gib and p > self.ceiling_gib:
            raise MemoryGuard(f"predicted peak {p:.2f} GiB at context {context} (chunk {chunk}) "
                              f"> ceiling {self.ceiling_gib} GiB")
        return p

    def reset(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def observe(self) -> dict:
        if not self.cuda:
            return {}
        d = self.device
        m = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(d),
             "peak_reserved_bytes": torch.cuda.max_memory_reserved(d)}
        if self.ceiling_gib and m["peak_reserved_bytes"] > self.ceiling_gib * GIB:
            raise MemoryGuard(f"peak reserved {m['peak_reserved_bytes'] / GIB:.2f} GiB > ceiling {self.ceiling_gib} GiB")
        return m


class RowCache:
    """The KV cache of one attempt, carried from phase to phase.

    run(ids, ...) makes the cache hold ids[:-1] (reusing it when ids extends what it holds, else
    rebuilding), then generates. `self.ids` is the token list whose states the cache holds.
    """

    def __init__(self, model, device, chunk: int, carry: bool, guard: Guard | None = None):
        self.model, self.device, self.chunk, self.carry = model, device, check_chunk(chunk), carry
        self.guard = guard
        self.cache, self.ids = None, []
        self.stats = {"carried_tokens": 0, "rebuilds": 0, "prefill_tokens": 0, "prefill_s": 0.0}

    def _rebuild(self):
        self.cache, self.ids = new_cache(self.model), []
        self.stats["rebuilds"] += 1

    def run(self, ids: list, settings: dict, seed: int, timeout_s: float) -> tuple[list, dict]:
        budget = int(settings.get("max_new_tokens") or 0)
        if self.guard is not None:
            self.guard.check(len(ids) + budget, self.chunk)
        reuse = (self.carry and self.cache is not None and len(self.ids) <= len(ids) - 1
                 and ids[:len(self.ids)] == self.ids and cache_len(self.cache) == len(self.ids))
        if not reuse:
            self._rebuild()
        else:
            self.stats["carried_tokens"] += len(self.ids)
        info = {"cache_reused_tokens": len(self.ids) if reuse else 0}
        if self.guard is not None:
            self.guard.reset()
        p = prefill(self.model, self.cache, ids, len(self.ids), len(ids) - 1, self.chunk, self.device)
        self.ids = list(ids[:-1])
        self.stats["prefill_tokens"] += p["prefill_tokens"]
        self.stats["prefill_s"] = round(self.stats["prefill_s"] + p["prefill_s"], 3)
        info.update(p)
        seq = generate(self.model, self.cache, ids, settings, seed, timeout_s, self.device)
        if seq[:len(ids)] != list(ids):
            raise CacheMismatch("generated sequence does not start with the sent context")
        self.ids = seq[:-1]
        if self.guard is not None:
            info.update(self.guard.observe())
        return seq, info

    def release(self):
        self.cache, self.ids = None, []
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
