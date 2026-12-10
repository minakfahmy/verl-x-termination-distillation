#!/usr/bin/env python3
"""Self-distillation generation (SD-gen) throughput benchmark of the 27B student on Turing A30s
(docs/SDGEN_BENCH_PLAN.md; owner: opus). GPU node only, inside one Slurm job. INFERENCE ONLY: inference_mode
throughout, no backward pass, no optimizer, no weight change. NOT the frozen C4096 configuration: rows are
batched with per-row seeds (verlx_harness/bench/sdgen.py), which ULTRON-Core refuses for its frozen path.

Placement (--placement):
  single    one model on the one visible GPU (HFBackend, unchanged TorchRuntime).
  split2    ONE model whose decoder layers are split across two GPUs (accelerate device map built by
            transformers, max_memory per GPU, CPU and disk forbidden). Decode then runs layer-sequentially, so
            only one GPU computes at a time. What it buys is the second card's memory for KV / recurrent
            state, i.e. a larger batch.
Options: --offload-embed keeps the input-embedding table in host memory (exact; frees 2.37 GiB on the GPU
that holds it). --ceiling-gib sets the per-GPU allocator ceiling. Above the frozen 22.5 it is allowed only
with --env kern.

Modes:
  micro  step-time grid at fixed depth, like tools/gpuperf_bench.py: B synthetic rows of exactly L tokens,
         batched chunked prefill, then N decode steps driven by SDGenProcessor (sampled, budgets not
         binding). Records prefill tok/s, decode aggregate tok/s, ms/step and peak memory per GPU. After an
         OOM at (L, B), larger B at that L are skipped.
  e2e    the real workload: P3 dev calibration prompts (p3cal/prompts.jsonl, burned dev items; each prompt's
         sha256 is checked), left-padded batches of B rows, one generate per batch with the C4096 policy
         inline (think 10,240, frozen cue, answer 4,096; per-row seeds). Writes generations-r1.jsonl in the
         ULTRON runner's row schema, so tools/p2_grade.py can grade it in the sandbox (CPU job), plus
         per-batch wall time, useful vs slot tokens, finish mix and peak memory.
  checks (always, before the grid) 2 left-padded prompts of different length, greedy through the processor,
         batched vs each alone: token identity is recorded (padding correctness on the real model). With
         --offload-embed, the first row is also compared before and after offload.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from verlx_harness.bench import gpu_wiring as gw  # noqa: E402

SEED = 20261024
FROZEN_CEILING = 22.5
MAX_CEILING = 23.25      # A30 24 GiB minus CUDA context and non-torch allocations (GPU_PERF section 2)


def parse_cells(spec: str) -> list:
    return [tuple(int(v) for v in c.split(":")) for c in spec.split(",") if c]


def row_seed(base: int, item_id: str, rep: int) -> int:
    h = hashlib.sha256(f"{base}|{item_id}|{rep}".encode()).hexdigest()
    return int(h[:15], 16)


def load_prompts(path: Path) -> list:
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    for r in rows:
        if hashlib.sha256(r["prompt"].encode()).hexdigest() != r["prompt_sha256"]:
            raise SystemExit(f"prompt sha256 mismatch for {r['item_id']}")
    return rows


def split_runtime(gpus: list, per_gpu_weight_gib: float):
    """TorchRuntime that loads ONE model across two GPUs (no CPU / disk placement)."""
    import itertools
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
    from ultron_eval.backends import BackendInitError
    from ultron_eval.backends.hf_torch import TorchRuntime

    class SplitRuntime(TorchRuntime):
        def load_model(self, path, spec):
            q = spec["quantization"]
            if q["method"] != "bitsandbytes-nf4":
                raise BackendInitError("split2 supports the NF4 model only")
            compute = getattr(torch, q["compute_dtype"])
            kw = {"local_files_only": True, "trust_remote_code": False,
                  "attn_implementation": spec["attn_implementation"], "dtype": compute,
                  "quantization_config": BitsAndBytesConfig(
                      load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=q["double_quant"],
                      bnb_4bit_compute_dtype=compute, bnb_4bit_quant_storage=getattr(torch, q["quant_storage"])),
                  "device_map": "auto",
                  "max_memory": {g: f"{per_gpu_weight_gib}GiB" for g in gpus}}
            for g in gpus:
                torch.cuda.reset_peak_memory_stats(g)
            t0 = time.monotonic()
            AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(path, **kw)
            model.eval()
            for g in gpus:
                torch.cuda.synchronize(g)
            arch = type(model).__name__
            if arch != spec["architecture"]:
                raise BackendInitError(f"loaded {arch}, config expects {spec['architecture']}")
            dmap = dict(getattr(model, "hf_device_map", {}))
            bad = sorted({str(v) for v in dmap.values()} - {str(g) for g in gpus})
            devices = sorted({str(t.device) for t in itertools.chain(model.parameters(), model.buffers())})
            if bad or any(not d.startswith("cuda") for d in devices):
                raise BackendInitError(f"split2 placed modules off the GPUs: map values {bad}, devices {devices}")
            n4 = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
            info = {"seconds": round(time.monotonic() - t0, 2), "architecture": arch, "devices": devices,
                    "device_map_summary": {d: sum(1 for v in dmap.values() if str(v) == d) for d in
                                           sorted({str(v) for v in dmap.values()})},
                    "linear4bit_modules": n4, "vocab_size": model.config.vocab_size,
                    "max_position_embeddings": model.config.max_position_embeddings,
                    "allocated_after_load_bytes": {str(g): torch.cuda.memory_allocated(g) for g in gpus}}
            return model, info

    return SplitRuntime


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", choices=("frozen", "kern"), required=True)
    ap.add_argument("--kern-lock", default=None)
    ap.add_argument("--placement", choices=("single", "split2"), default="single")
    ap.add_argument("--split-weight-gib", type=float, default=9.5, help="split2: weight budget per GPU")
    ap.add_argument("--offload-embed", action="store_true")
    ap.add_argument("--ceiling-gib", type=float, default=FROZEN_CEILING)
    ap.add_argument("--mode", choices=("micro", "e2e"), required=True)
    ap.add_argument("--cells", default="", help="micro: L:B cells, grouped by L in the given order")
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4, help="e2e: rows per batch")
    ap.add_argument("--batches", type=int, default=1, help="e2e: number of batches")
    ap.add_argument("--prompts", default=str(REPO / "p3cal" / "prompts.jsonl"))
    ap.add_argument("--adapter", default=None, help="KD evaluation: a PEFT adapter dir (kd trainer export)")
    ap.add_argument("--wall-budget-s", type=float, default=3.0 * 3600, help="stop starting new work after this")
    a = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("refusing to load the model outside a Slurm job")
    if a.ceiling_gib > FROZEN_CEILING and a.env != "kern":
        raise SystemExit("a ceiling above the frozen 22.5 GiB is allowed only with --env kern (not a frozen run)")
    if not (8.0 <= a.ceiling_gib <= MAX_CEILING):
        raise SystemExit(f"--ceiling-gib must be within [8, {MAX_CEILING}]")
    cells = parse_cells(a.cells)
    if a.mode == "micro" and not cells:
        raise SystemExit("micro needs --cells")
    t_start = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    fz, mc = gw.frozen_config(REPO)
    if a.env == "kern":
        if not (a.kern_lock and os.path.isabs(a.kern_lock) and os.path.isfile(a.kern_lock)):
            raise SystemExit("--env kern needs an absolute --kern-lock snapshot of the kernel venv")
        mc = dict(mc, env_lock=a.kern_lock, name=mc["name"] + "-KERNEL-VENV-NOT-FROZEN")
    sys.path.insert(0, str(Path(a.ultron_core).resolve()))
    import torch
    from transformers import DynamicCache, GenerationConfig, LogitsProcessorList
    from ultron_eval.backends.hf import HFBackend
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from verlx_harness.backends import hf_prefill as hp
    from verlx_harness.bench import sdgen as sg
    import gpuperf_bench as gb

    n_vis = torch.cuda.device_count()
    want = 2 if a.placement == "split2" else 1
    if n_vis != want:
        raise SystemExit(f"{a.placement} needs exactly {want} visible GPU(s), found {n_vis}")
    gpus = list(range(n_vis))
    runtime = split_runtime(gpus, a.split_weight_gib)() if a.placement == "split2" else None
    t0 = time.monotonic()
    gen = gw.gen_cfg(fz, seed=SEED, max_new_tokens=a.new_tokens, name="verlx-sdgen-bench")
    backend = HFBackend(mc, gen, {"items": [], "batch_size": 1}, runtime=runtime)
    enc = gw.Encoder(backend, fz, mc)
    load_s = time.monotonic() - t0
    model = backend.model
    adapter_info = None
    if a.adapter:
        # KD evaluation: a trained LoRA adapter, UNMERGED on the same NF4 base (report section 5). LoRA layers are
        # injected in place, so get_base_model() is the original HF model object with the adapter active; the
        # forcing, prefill and embedding-offload code below is unchanged.
        import hashlib
        from peft import PeftModel
        pm = PeftModel.from_pretrained(model, a.adapter, is_trainable=False)
        model = pm.get_base_model().eval()
        backend.model = model
        files = sorted(Path(a.adapter).glob("adapter_*"))
        adapter_info = {"dir": a.adapter, "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    in_dev = model.get_input_embeddings().weight.device
    out_dev = model.get_output_embeddings().weight.device
    embed_bytes = 0
    pol, g = fz["policy"], fz["generation"]
    close_id = mc["special_tokens"][pol["think_close"]]
    cue_ids = sg.cue_token_ids(backend.tok, pol["cue"], close_id)
    stop_ids = list(backend.stop_ids)
    pad_id = backend.pad_id
    chunk_frozen = gw.inference_block(fz)["prefill_chunk"]

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def mem():
        return {str(d): {"peak_reserved_gib": round(torch.cuda.max_memory_reserved(d) / 2**30, 2),
                         "peak_allocated_gib": round(torch.cuda.max_memory_allocated(d) / 2**30, 2)} for d in gpus}

    def sync():
        for d in gpus:
            torch.cuda.synchronize(d)

    def reset():
        for d in gpus:
            torch.cuda.reset_peak_memory_stats(d)

    def processor(seeds, think, answer, sample=True):
        return sg.SDGenProcessor(seeds, think_close_id=close_id, cue_ids=cue_ids, think_budget=think,
                                 answer_budget=answer, stop_ids=stop_ids, temperature=g["temperature"],
                                 top_k=g["top_k"], top_p=g["top_p"], min_p=g["min_p"], sample=sample)

    def run_rows(rows, p, chunk, max_new, eos=True):
        """Left-padded chunked prefill, then one generate driven by p. Returns (new ids per row, prefill_s, gen_s)."""
        ids, mask = sg.left_pad(rows, pad_id)
        cache = DynamicCache(config=model.config.get_text_config(decoder=True))
        sync()
        tp = time.monotonic()
        x, m, _ = sg.padded_prefill(model, cache, ids, mask, chunk, in_dev)
        sync()
        pre_s = time.monotonic() - tp
        model.generation_config = GenerationConfig(
            do_sample=False, max_new_tokens=max_new, eos_token_id=stop_ids if eos else None, pad_token_id=pad_id,
            temperature=None, top_p=None, top_k=None, min_p=None, use_cache=True)
        td = time.monotonic()
        with torch.inference_mode():
            o = model.generate(input_ids=x, attention_mask=m, past_key_values=cache,
                               logits_processor=LogitsProcessorList([p]))
        sync()
        gen_s = time.monotonic() - td
        new = [o[i, x.shape[1]:].tolist() for i in range(len(rows))]
        del o, cache, x, m
        return new, pre_s, gen_s

    def strip(seq):
        for j, t in enumerate(seq):
            if t in stop_ids:
                return seq[:j + 1]
        return seq

    caps = [hp.Guard(torch.device(f"cuda:{d}"), a.ceiling_gib).cap() for d in gpus]
    results = {"job": os.environ.get("SLURM_JOB_ID"), "env": a.env, "placement": a.placement, "mode": a.mode,
               "adapter": adapter_info,
               "torch": torch.__version__, "gpus": [torch.cuda.get_device_name(d) for d in gpus],
               "kernels": gb.kernel_impls(mq),
               "model_cfg_name": mc["name"], "env_lock": mc["env_lock"], "load_s": round(load_s, 1),
               "load": backend._info.get("load"), "ceiling_gib": a.ceiling_gib, "caps": caps,
               "input_device": str(in_dev), "output_device": str(out_dev),
               "sampling": {k: g[k] for k in ("temperature", "top_k", "top_p", "min_p")},
               "policy": {"think_budget": pol["think_budget"], "answer_budget": pol["answer_budget"],
                          "cue_tokens": len(cue_ids)}, "checks": {}, "grid": [], "batches": []}

    def dump():
        (out / "sdgen.json").write_text(json.dumps(results, indent=1))

    # -- checks: padding identity (and embedding offload identity) ------------------------------------------
    warm = enc.encode("Write one short sentence about the sea.")
    pa, pb = enc.encode("Explain in two sentences what a hash map is."), warm
    greedy = lambda n: processor([1] * n, 48, 16, sample=False)  # noqa: E731
    ref_a = strip(run_rows([pa], greedy(1), chunk_frozen, 80)[0][0])
    ref_b = strip(run_rows([pb], greedy(1), chunk_frozen, 80)[0][0])
    both = [strip(s) for s in run_rows([pa, pb], greedy(2), chunk_frozen, 80)[0]]
    results["checks"]["padding_identity"] = {"prompt_tokens": [len(pa), len(pb)],
                                             "identical": [both[0] == ref_a, both[1] == ref_b],
                                             "first_divergence": [next((j for j, (u, v) in enumerate(zip(x, y))
                                                                        if u != v), None)
                                                                  for x, y in ((both[0], ref_a), (both[1], ref_b))]}
    if a.offload_embed:
        embed_bytes = sg.offload_input_embeddings(model, in_dev)
        after = strip(run_rows([pa], greedy(1), chunk_frozen, 80)[0][0])
        results["checks"]["offload_identity"] = {"identical": after == ref_a, "bytes_freed": embed_bytes,
                                                 "model_device_after": str(model.device)}
    free()
    print("CHECKS", json.dumps(results["checks"]), flush=True)
    dump()

    # -- micro grid ------------------------------------------------------------------------------------------
    if a.mode == "micro":
        lmax = max(L for L, _ in cells)
        tail = enc.encode("x")[-6:]
        bmax = max(B for _, B in cells)
        rows_ids = []
        for r in range(bmax):
            full = enc.encode(gb.synthetic_text(int(lmax * 0.75) + 2000, SEED + r))
            if len(full) < lmax:
                raise SystemExit(f"synthetic prompt {r} too short")
            rows_ids.append(full)
        oom_at = {}
        for L, B in cells:
            row = {"prompt_tokens": L, "batch": B}
            if L in oom_at and B > oom_at[L]:
                row.update(status="skipped_after_oom", oom_batch=oom_at[L])
                results["grid"].append(row)
                continue
            if time.monotonic() - t_start > a.wall_budget_s:
                row.update(status="skipped_wall_budget")
                results["grid"].append(row)
                continue
            free()
            reset()
            try:
                rows = [rows_ids[r][:L - len(tail)] + tail for r in range(B)]
                p = processor([SEED + 7 * r + L for r in range(B)], 10 ** 9, 10 ** 9)
                new, pre_s, gen_s = run_rows(rows, p, gb.row_chunk(chunk_frozen, B), a.new_tokens, eos=False)
                n = len(new[0])
                row.update(status="ok", prefill_s=round(pre_s, 2), prefill_tok_s=round(B * (L - 1) / pre_s, 1),
                           new_tokens_per_row=n, decode_s=round(gen_s, 2),
                           decode_tok_s_aggregate=round(B * n / gen_s, 2), ms_per_step=round(1000 * gen_s / n, 1))
            except torch.OutOfMemoryError as e:
                row.update(status="oom", error=str(e)[:160])
                oom_at[L] = min(oom_at.get(L, B), B)
            row["memory"] = mem()
            free()
            results["grid"].append(row)
            print(json.dumps(row), flush=True)
            dump()

    # -- e2e: real prompts, C4096 policy inline -----------------------------------------------------------------
    if a.mode == "e2e":
        prompts = load_prompts(Path(a.prompts))
        think, answer = pol["think_budget"], pol["answer_budget"]
        max_new = sg.max_new_tokens_for(think, len(cue_ids), answer)
        gen_path = out / "generations-r1.jsonl"
        k = 0
        for bi in range(a.batches):
            if time.monotonic() - t_start > a.wall_budget_s:
                results["batches"].append({"batch_index": bi, "status": "skipped_wall_budget"})
                break
            items = [prompts[(k + j) % len(prompts)] for j in range(a.batch)]
            reps = [1 + (k + j) // len(prompts) for j in range(a.batch)]
            k += a.batch
            fmt = [backend.fmt.format(it["prompt"]) for it in items]
            rows = [list(f.ids) for f in fmt]
            seeds = [row_seed(SEED, it["item_id"], r) for it, r in zip(items, reps)]
            p = processor(seeds, think, answer)
            free()
            reset()
            rec = {"batch_index": bi, "rows": a.batch, "prompt_tokens": [len(r) for r in rows]}
            try:
                new, pre_s, gen_s = run_rows(rows, p, gb.row_chunk(chunk_frozen, a.batch), max_new)
            except torch.OutOfMemoryError as e:
                rec.update(status="oom", error=str(e)[:160], memory=mem())
                results["batches"].append(rec)
                dump()
                break
            summ = p.summary()
            useful = [len(strip(s)) for s in new]
            steps = len(new[0])
            rec.update(status="ok", prefill_s=round(pre_s, 2), generate_s=round(gen_s, 2), steps=steps,
                       useful_tokens=sum(useful), slot_tokens=a.batch * steps,
                       static_efficiency=round(sg.static_batch_efficiency(useful), 3),
                       useful_tok_s=round(sum(useful) / gen_s, 2), slot_tok_s=round(a.batch * steps / gen_s, 2),
                       finish=[s["finish"] for s in summ],
                       closed_naturally=sum(s["closed_naturally"] for s in summ),
                       forced=sum(s["forced"] for s in summ), memory=mem())
            with gen_path.open("a") as fh:
                for it, r, f, s, seq, sd in zip(items, reps, fmt, summ, new, seeds):
                    seq = strip(seq)
                    body = seq[:-1] if seq and seq[-1] in stop_ids else seq
                    fh.write(json.dumps({
                        "item_id": it["item_id"], "area": it["area"], "repeat": r,
                        "finish_reason": "stop" if s["finish"] in ("stop", "answer_cap") else s["finish"],
                        "text": f.assistant_prefix + enc.decode(body), "n_prompt_tokens": len(f.ids),
                        "n_output_tokens": len(seq), "error": None, "wall_s": round(gen_s, 2),
                        "meta": {"assistant_prefix": f.assistant_prefix, "seed": sd, "sdgen": s,
                                 "batch_index": bi, "output_token_ids": seq, "prompt_token_ids": list(f.ids),
                                 "NOT_FROZEN": "sdgen batched per-row-seed path"},
                        "prompt_sha256": it["prompt_sha256"], "item_digest": it["item_digest"]}) + "\n")
            results["batches"].append(rec)
            print(json.dumps({k2: v for k2, v in rec.items() if k2 != "prompt_tokens"}), flush=True)
            dump()
            free()
    results["wall_s"] = round(time.monotonic() - t_start, 1)
    dump()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
