#!/usr/bin/env python3
"""Prefill and decode throughput of the frozen C4096 configuration at long context (docs/SWEPRO_QUALIFICATION.md
§12.C). GPU node only, inside one Slurm job. Synthetic prompts only: deterministic pseudo-random lower-case words,
no benchmark content. Nothing generated is executed or stored beyond token counts.

For each prompt length L and repeat:
  prefill  hf_prefill.prefill of ids[:-1] in frozen chunks (4096)          -> prefill tok/s = (L-1)/prefill_s
  decode   hf_prefill.generate of exactly N new tokens (stop ids disabled) -> decode tok/s = N/decode_s
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from verlx_harness.bench import gpu_wiring as gw  # noqa: E402

LENGTHS = (8192, 16384, 28672, 32512)
NEW_TOKENS = 256
SEED = 20261018


def synthetic_text(n_words: int, seed: int = SEED) -> str:
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = ["".join(rng.choice(letters) for _ in range(rng.randint(3, 9))) for _ in range(2000)]
    return " ".join(rng.choice(vocab) for _ in range(n_words))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("refusing to load the model outside a Slurm job")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fz, mc = gw.frozen_config(REPO)
    sys.path.insert(0, str(Path(a.ultron_core).resolve()))
    import torch
    from ultron_eval.backends.hf import HFBackend
    from ultron_eval.common import derive_seed
    from verlx_harness.backends import hf_prefill as hp

    t0 = time.time()
    gen = gw.gen_cfg(fz, seed=SEED, max_new_tokens=NEW_TOKENS, name="verlx-swepro-decode-speed")
    backend = HFBackend(mc, gen, {"items": [], "batch_size": 1})
    enc = gw.Encoder(backend, fz, mc)
    load_s = time.time() - t0
    model, dev = backend.model, backend.rt.device
    chunk = gw.inference_block(fz)["prefill_chunk"]
    full = enc.encode(synthetic_text(40000))
    tail = enc.encode("x")[-6:]                       # assistant header + "<think>\n" of the rendered turn
    if len(full) < max(LENGTHS):
        raise SystemExit(f"synthetic prompt too short: {len(full)} tokens")
    settings = dict(backend.settings, max_new_tokens=NEW_TOKENS, eos_token_id=None)
    rows = []
    for L in LENGTHS:
        if L + NEW_TOKENS > fz["context"]["max_context_tokens"]:
            raise SystemExit(f"{L} + {NEW_TOKENS} exceeds the frozen context")
        ids = full[:L - len(tail)] + tail
        for rep in range(1, a.repeats + 1):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            cache = hp.new_cache(model)
            torch.cuda.synchronize(dev)
            p = hp.prefill(model, cache, ids, 0, L - 1, chunk, dev)
            torch.cuda.synchronize(dev)
            t1 = time.monotonic()
            seq = hp.generate(model, cache, ids, settings, derive_seed(SEED, "decode-speed", L, rep), 900.0, dev)
            dec_s = time.monotonic() - t1
            new = len(seq) - L
            row = {"prompt_tokens": L, "repeat": rep, "prefill_s": p["prefill_s"], "prefill_chunks": p["prefill_chunks"],
                   "prefill_tok_s": round((L - 1) / p["prefill_s"], 1), "new_tokens": new, "decode_s": round(dec_s, 3),
                   "decode_tok_s": round(new / dec_s, 2),
                   "peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                   "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del cache
    summary = {}
    for L in LENGTHS:
        rs = sorted((r for r in rows if r["prompt_tokens"] == L), key=lambda r: r["decode_tok_s"])
        pf = sorted(r["prefill_tok_s"] for r in rs)
        summary[str(L)] = {"prefill_tok_s_median": pf[len(pf) // 2], "decode_tok_s_median": rs[len(rs) // 2]["decode_tok_s"],
                           "peak_allocated_gib_max": max(r["peak_allocated_gib"] for r in rs), "n": len(rs)}
    res = {"job": os.environ.get("SLURM_JOB_ID"), "frozen_config_sha256": gw.FROZEN_SHA, "model_cfg_sha256": gw.MODEL_CFG_SHA,
           "chat_template_sha256": backend.fmt.template_sha256, "template_kwargs": backend.fmt.kwargs,
           "settings": {k: settings.get(k) for k in ("do_sample", "temperature", "top_p", "top_k", "min_p")},
           "prefill_chunk": chunk, "new_tokens": NEW_TOKENS, "load_s": round(load_s, 1), "rows": rows, "summary": summary,
           "prompt": "synthetic pseudo-random words, seed %d" % SEED, "backend_info_keys": sorted(backend._info)}
    (out / "decode_speed.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
