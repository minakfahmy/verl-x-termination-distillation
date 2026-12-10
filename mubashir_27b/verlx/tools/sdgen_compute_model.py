#!/usr/bin/env python3
"""Compute model for the termination-focused self-distillation study (docs/SDGEN_COMPUTE_STUDY.md; owner: opus).

Pure arithmetic, no I/O beyond printing. Every input is tagged:
  MEASURED  read from a job record (job id given)
  DERIVED   computed from measured records plus the model config
  ASSUMED   a planning value; the SD-gen benchmark (slurm/sdgen_bench.sbatch) or the yield pilot replaces it
Run:  python3 tools/sdgen_compute_model.py            (markdown tables)
      python3 tools/sdgen_compute_model.py --json     (machine-readable)
"""
from __future__ import annotations

import argparse
import json
import math

GIB = 2 ** 30

INPUTS = {
    # model geometry (config.json of Qwen3.8-27B, read 2026-10-24)
    "kv_bytes_per_token": (16 * 2 * 4 * 256 * 2, "DERIVED", "16 full-attn layers x K,V x 4 kv heads x 256 x bf16"),
    "gdn_state_bytes_per_row": (48 * 48 * 128 * 128 * 4, "DERIVED", "48 GDN layers x 48 v-heads x 128x128 fp32"),
    "embed_bytes": (248320 * 5120 * 2, "DERIVED", "untied input embedding, bf16 (offloadable)"),
    "row_overhead_factor": (1.10, "DERIVED", "fit of <job-id> cells: bs6 vs bs1 at 8k = +3.36 GiB vs 3.20 predicted"),
    # memory baselines (peak reserved at batch 1, 8k prompt, minus one 8k row)
    "base_reserved_gib_frozen": (18.31, "MEASURED", "<job-id> bs1 8k 18.97 GiB minus one 8k row"),
    "base_reserved_gib_kern": (17.63, "MEASURED", "<job-id> bs1 8k 18.29 GiB minus one 8k row"),
    "weights_allocated_gib": (16.46, "MEASURED", "resume-ai stage4c1 memory_metrics after_base_load (same NF4 load)"),
    # decode step time (ms) vs batch, kernel env (<job-id>); frozen is about 1.1x slower
    "step_ms_kern": ({1: 97, 2: 97, 3: 109, 4: 121, 6: 129, 8: 129, 16: 140}, "MEASURED",
                     "<job-id>: 8k cells bs1-6, 2k-4k cells bs8/16"),
    "step_ms_per_row_per_8k_ctx": (0.25, "MEASURED", "<job-id> bs3: 16k 125 ms vs 8k 119 ms"),
    "split_hop_ms": (5.0, "ASSUMED", "one activation transfer per step between the two GPUs"),
    "bs1_frozen_tok_s": (9.7, "MEASURED", "p3cal gen <job-id>: 0.1031 s/token over 100 rows incl. prefill"),
    # workload (P3 dev, 100 rows per condition; p3inf STAGE1B_ANALYSIS-rows)
    "prompt_tokens_max": (1500, "ASSUMED", "p3cal prompts 809-4753 chars; dev item n_prompt_tokens e.g. 226"),
    "gen_tokens_per_sample": (10576, "MEASURED", "condition D (C4096) mean think 9,375 + answer 1,177 + cue"),
    "think_budget": (10240, "MEASURED", "FROZEN_CONFIG_C4096 policy"),
    "answer_budget": (4096, "MEASURED", "FROZEN_CONFIG_C4096 policy"),
    "answer_p90": (2554, "MEASURED", "condition D answer tokens p90"),
    "natural_closure_rate_dev": (0.19, "MEASURED", "condition B: 19/100 closed, all correct; 6 of 20 items"),
    "forced_pass_rate_dev": (0.78, "MEASURED", "condition D pass@1, dev items, selection-biased"),
    "prefill_tok_s_kern": (1400, "MEASURED", "<job-id> warm prefill 1,336-1,616 tok/s"),
    "train_tok_s_measured": (180, "DERIVED", "resume-ai <job-id>/<job-id>: 19-22 s per update of 2 examples, "
                                              "mean 1,858 tokens, attention-only r8, reference kernels, 1 A30"),
    "grade_cpu_s_per_row": (1.0, "MEASURED", "CPU grades <job-id> (200 rows 2:17), <job-id> (100 rows 1:41)"),
}


def v(k):
    return INPUTS[k][0]


def step_ms(batch: int, ctx: int, kern=True) -> float:
    table = v("step_ms_kern")
    keys = sorted(table)
    if batch <= keys[0]:
        base = table[keys[0]]
    elif batch >= keys[-1]:
        base = table[keys[-1]] + (batch - keys[-1]) * 1.0
    else:
        lo = max(k for k in keys if k <= batch)
        hi = min(k for k in keys if k >= batch)
        base = table[lo] if lo == hi else table[lo] + (table[hi] - table[lo]) * (batch - lo) / (hi - lo)
    base += batch * v("step_ms_per_row_per_8k_ctx") * ctx / 8192
    return base if kern else base * 1.1


def rows_that_fit(ceiling_gib: float, ctx: int, kern=True, offload=False, gpus=1) -> int:
    per_row = (v("gdn_state_bytes_per_row") + v("kv_bytes_per_token") * ctx) * v("row_overhead_factor") / GIB
    base = v("base_reserved_gib_kern" if kern else "base_reserved_gib_frozen")
    if gpus == 1:
        free = ceiling_gib - base + (v("embed_bytes") / GIB if offload else 0.0)
    else:   # weights split; each GPU keeps its own CUDA context and workspace (about base - weights)
        overhead = base - v("weights_allocated_gib")
        free = gpus * ceiling_gib - v("weights_allocated_gib") - gpus * overhead + (
            v("embed_bytes") / GIB if offload else 0.0)
    return max(0, int(free // per_row))


def static_eff(batch: int) -> float:
    """Useful / slot tokens for one static batch under inline C4096: the batch runs until its longest row ends."""
    longest_answer = min(v("answer_budget"), v("answer_p90") + 400 * math.log2(max(batch, 1)))
    longest = v("think_budget") + 29 + longest_answer
    return min(1.0, v("gen_tokens_per_sample") / longest)


def path(name, ceiling, kern, offload, gpus, batch_cap=None):
    ctx = v("prompt_tokens_max") + v("think_budget") + 29 + v("answer_budget")
    b = rows_that_fit(ceiling, ctx, kern, offload, gpus)
    if batch_cap:
        b = min(b, batch_cap)
    ms = step_ms(b, ctx, kern) + (v("split_hop_ms") if gpus > 1 else 0.0)
    slot = 1000.0 * b / ms
    useful = slot * static_eff(b)
    return {"path": name, "rows": b, "step_ms": round(ms, 1), "slot_tok_s": round(slot, 1),
            "static_eff": round(static_eff(b), 3), "useful_tok_s_per_gpu": round(useful / gpus, 1), "gpus": gpus}


PATHS = {
    "A_existing_bs1": {"path": "A existing (frozen, bs1)", "rows": 1, "useful_tok_s_per_gpu": v("bs1_frozen_tok_s"),
                       "gpus": 1},
    "frozen_batched": path("frozen env, batched", 22.5, False, False, 1),
    "B1_kern": path("B1 kernel env, batched", 22.5, True, False, 1),
    "B2_kern_offload": path("B2 kernel + embed offload + 23.0 ceiling", 23.0, True, True, 1),
    "C_split2": path("C two-GPU layer split + offload", 23.0, True, True, 2, batch_cap=24),
}

DESIGNS = {
    # n_matched: A2 = A3 examples; test items x samples x evaluated models; adapters; dev-check gens
    "C_minimum": {"n_matched": 150, "test_items": 100, "samples": 1, "models": 3, "adapters": 2, "dev_gens": 0},
    "B_reduced": {"n_matched": 250, "test_items": 100, "samples": 2, "models": 3, "adapters": 2, "dev_gens": 100},
    "A_full": {"n_matched": 400, "test_items": 150, "samples": 3, "models": 4, "adapters": 3, "dev_gens": 150},
}

SCENARIOS = {
    # throughput path, A2 yield (closed & passing per sample), training tok/s, eval-token factor for trained models
    "conservative": {"path": "B1_kern", "yield": 0.15, "train_tok_s": 120, "train_gpus": 2, "trained_len": 1.0,
                     "probes_per_example": 4, "queue_eff": 0.6},
    "realistic": {"path": "B2_kern_offload", "yield": 0.25, "train_tok_s": 180, "train_gpus": 1, "trained_len": 0.9,
                  "probes_per_example": 3, "queue_eff": 0.75},
    "optimistic": {"path": "C_split2", "yield": 0.40, "train_tok_s": 250, "train_gpus": 1, "trained_len": 0.8,
                   "probes_per_example": 2, "queue_eff": 0.9},
}

BENCH_GPU_H = 4.3          # M0: J1 + J2 + J3 expected (docs/SDGEN_BENCH_PLAN.md)
TRAIN_EXAMPLE_TOKENS = 7000
EPOCHS = 2
PROBE_ANSWER_TOKENS = 1200
PROBE_PREFIX_TOKENS = 5000
PROBE_DECODE_TOK_S = 27.0  # answer-only batches: about 60 slot tok/s x 0.45 static efficiency (DERIVED)
PREMATURE_PROBE_SHARE, PREMATURE_PROBE_TOKENS = 0.10, 5200


def estimate(design: str, scen: str) -> dict:
    d, s = DESIGNS[design], SCENARIOS[scen]
    rate = PATHS[s["path"]]["useful_tok_s_per_gpu"]
    tok = v("gen_tokens_per_sample")
    samples = math.ceil(d["n_matched"] / s["yield"])
    gen_h = samples * tok / rate / 3600
    probes = d["n_matched"] * s["probes_per_example"]
    probe_h = probes * (PROBE_PREFIX_TOKENS / v("prefill_tok_s_kern") + PROBE_ANSWER_TOKENS / PROBE_DECODE_TOK_S) / 3600
    train_tokens = d["n_matched"] * TRAIN_EXAMPLE_TOKENS * EPOCHS
    train_h = d["adapters"] * train_tokens / s["train_tok_s"] / 3600 * s["train_gpus"] + 1.0  # + memory probe
    test_gens = d["test_items"] * d["samples"] * d["models"]
    trained_share = (d["models"] - 1) / d["models"]
    eval_tokens = test_gens * tok * (1 - trained_share + trained_share * s["trained_len"])
    eval_tokens += test_gens * PREMATURE_PROBE_SHARE * PREMATURE_PROBE_TOKENS
    eval_tokens += d["dev_gens"] * tok * s["trained_len"]
    eval_h = eval_tokens / rate / 3600
    total = BENCH_GPU_H + gen_h + probe_h + train_h + eval_h
    cpu_h = (samples + probes + test_gens * 1.1 + d["dev_gens"]) * v("grade_cpu_s_per_row") / 3600
    wall_days = total / 2 / s["queue_eff"] / 24      # 2 GPUs per user (academic QOS), queue/gap efficiency
    jobs = math.ceil(gen_h / 12) + math.ceil(eval_h / 12) + math.ceil(probe_h / 12) + d["adapters"] + 1 + 3
    return {"design": design, "scenario": scen, "path": PATHS[s["path"]]["path"],
            "useful_tok_s_per_gpu": rate, "samples": samples, "gen_gpu_h": round(gen_h, 1),
            "probe_gpu_h": round(probe_h, 1), "train_gpu_h": round(train_h, 1), "eval_gpu_h": round(eval_h, 1),
            "bench_gpu_h": BENCH_GPU_H, "total_gpu_h": round(total, 0), "cpu_core_h": round(cpu_h, 1),
            "wall_days_2gpu": round(wall_days, 1), "slurm_gpu_jobs": jobs,
            "train_wall_h_per_adapter": round(train_tokens / s["train_tok_s"] / 3600, 1),
            "eval_wall_h_2gpu": round(eval_h / 2, 1)}


def original_520() -> dict:
    """The 2026-10-24 estimate, reproduced, and the same workload at measured batched rates."""
    s1 = 1100  # GPU-s per sample at bs1 (p3cal measured 1,146 s at 12,288 cap)
    parts = {"M0 probe": 5, "data gen 300 x 2 x 1,100 s": 300 * 2 * s1 / 3600,
             "probes 240 x 4 x 120 s": 240 * 4 * 120 / 3600, "2 adapters (proposal 9-18 GPU-h each)": 27,
             "eval 100 x 3 x 3 x 1,100 s": 100 * 3 * 3 * s1 / 3600}
    return {k: round(x, 1) for k, x in parts.items()} | {"total": round(sum(parts.values()), 0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = {"inputs": {k: {"value": x[0], "tag": x[1], "source": x[2]} for k, x in INPUTS.items()},
           "paths": PATHS, "original_520": original_520(),
           "estimates": [estimate(d, s) for d in DESIGNS for s in SCENARIOS]}
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    print("## Throughput paths (useful tokens/s per GPU, inline C4096 workload)\n")
    print("| path | rows/batch | step ms | slot tok/s | static eff | useful tok/s per GPU |")
    print("|---|---:|---:|---:|---:|---:|")
    for p in PATHS.values():
        print(f"| {p['path']} | {p['rows']} | {p.get('step_ms', '')} | {p.get('slot_tok_s', '')} | "
              f"{p.get('static_eff', '')} | {p['useful_tok_s_per_gpu']} |")
    print("\n## Original estimate reproduced\n")
    for k, x in res["original_520"].items():
        print(f"- {k}: {x}")
    print("\n## Estimates\n")
    cols = ["design", "scenario", "useful_tok_s_per_gpu", "samples", "gen_gpu_h", "probe_gpu_h", "train_gpu_h",
            "eval_gpu_h", "bench_gpu_h", "total_gpu_h", "wall_days_2gpu", "slurm_gpu_jobs", "cpu_core_h"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for e in res["estimates"]:
        print("| " + " | ".join(str(e[c]) for c in cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
