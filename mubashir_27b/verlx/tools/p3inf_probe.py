#!/usr/bin/env python3
"""P0 inference probe on the real ULTRON model: cache correctness, memory and speed (opus, 2026-10-16).

Runs ONLY inside an owner-approved Slurm GPU job (slurm/p3inf_probe.sbatch). Loads the model through
ULTRON-Core's HFBackend exactly as hf_continue does, then measures, on the dev calibration prompts and
the saved stage-1 condition C tokens (never a final item, never graded, nothing written as a generation):

  E1 teacher-forced next-token logits over 128 positions after an ~8k-token context:
       R  single-pass forward (reference), logits_to_keep=128
       U  unchunked prefill + cached single-token steps (what HF generate does today)
       C4 / C2  chunked prefill 4096 / 2048 + cached single-token steps (hf_prefill)
     reported: max |dlogit|, mean KL(R||x), top-1 agreement, for U, C4, C2 against R and C4 against U.
  E2 greedy 64 tokens: ULTRON-Core TorchRuntime.generate (single pass) vs RowCache; first divergence.
  E3 KV carry: greedy phase 1 (32 tokens) + CUE + greedy phase 2 (32 tokens), carry vs rebuild.
  E4 sampled 64 tokens (stage-1 sampling settings, fixed seed): TorchRuntime vs RowCache; first divergence.
  M  peak torch memory (allocated, reserved) for chunked prefill + decode at the stage-1b workload's
     largest attempt (13,792-token prefill), at 8k/12k, unchunked at 8k/12k (re-checks the stage-1 fit),
     and, informational for stage 2, chunked 4096 at 24k and 32k. Every point runs under the 22.5 GiB
     per-process ceiling; an OOM is recorded and recovered, never retried.

Writes one JSON (--out) with every measurement, phase timestamps (to align with the nvidia-smi sampler
the sbatch runs) and a verdict for the generation job's memory and equivalence gates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verlx_harness.backends import hf_continue as hc  # noqa: E402
from verlx_harness.backends.hf_local import load_prompts  # noqa: E402

GIB = 1 << 30
CEILING_GIB = 22.5
WORK_PREFILL, WORK_DECODE = 13792, 2048          # stage-1b largest attempt (p3inf/stage1b/PLAN_1B.json)
GATE = {"top1_min": 0.98, "mean_kl_max": 0.01, "work_peak_reserved_gib_max": CEILING_GIB - 0.25,
        "smi_peak_gib_max": 23.25}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True)
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest", required=True, help="p3inf/stage1b/P3INF_C4096_MANIFEST.json")
    ap.add_argument("--source", required=True, help="stage-1 gen-C directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", default="all", help="'all' or a comma list of memory point names (CPU smoke tests)")
    a = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        print("PROBE REFUSED: outside a Slurm job", file=sys.stderr)
        return 3
    out = Path(a.out)
    if out.exists():
        print(f"PROBE REFUSED: {out} exists", file=sys.stderr)
        return 3
    res = {"job": os.environ.get("SLURM_JOB_ID"), "started_at": time.time(), "ceiling_gib": CEILING_GIB,
           "gate": GATE, "events": [], "errors": []}

    def save():
        out.write_text(json.dumps(res, indent=1, default=str))

    def event(name, **kw):
        res["events"].append({"t": time.time(), "name": name, **kw})
        print(f"[{time.strftime('%H:%M:%S')}] {name} {json.dumps(kw, default=str)[:300]}", flush=True)
        save()

    try:
        run(a, res, event)
    except Exception as e:  # noqa: BLE001 - recorded, the job log keeps the traceback
        res["errors"].append(f"{type(e).__name__}: {e}"[:2000])
        traceback.print_exc()
    res["finished_at"] = time.time()
    res["verdict"] = verdict(res)
    save()
    print(json.dumps(res["verdict"], indent=1))
    return 0 if res["verdict"]["generation_gate"] == "PASS" else 1


def run(a, res, event):
    import torch
    from verlx_harness.backends import hf_prefill as hp
    recs, m = load_prompts(Path(a.prompts), Path(a.manifest))
    sys.path.insert(0, str(Path(a.ultron_core).resolve()))
    from ultron_eval.backends.hf import HFBackend
    model_cfg = json.loads((Path(a.ultron_core) / a.model_cfg).read_text())
    gen = dict(m["source"]["generation"], max_new_tokens=64, timeout_s=900)
    t0 = time.time()
    b = HFBackend(model_cfg, gen, {"items": [{"item_id": r["item_id"], "prompt": r["prompt"]} for r in recs],
                                   "batch_size": 1})
    dev = b.rt.device
    res["load_s"] = round(time.time() - t0, 1)
    res["hardware"] = b.hardware()
    cuda = dev.type == "cuda"
    res["gpu_uuid"] = str(torch.cuda.get_device_properties(dev).uuid) if cuda else None
    res["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    guard = hp.Guard(dev, CEILING_GIB, None)
    res["memory_cap"] = guard.cap()
    res["after_load"] = ({"allocated": torch.cuda.memory_allocated(dev), "reserved": torch.cuda.memory_reserved(dev)}
                         if cuda else None)
    event("loaded", load_s=res["load_s"])

    # the stage-1b work rows: C rows that hit the 2,048-token answer cap; the longest gives the work context
    src = []
    for rep in m["policy"]["repeats"]:
        for ln in (Path(a.source) / f"generations-r{rep}.jsonl").read_text().splitlines():
            if ln.strip():
                src.append(json.loads(ln))
    fmt = b._formatted
    work = [r for r in src if r["finish_reason"] == "length"]
    longest = max(work, key=lambda r: len(fmt[r["item_id"]].ids) + len(r["meta"]["output_token_ids"]))
    full = list(fmt[longest["item_id"]].ids) + list(longest["meta"]["output_token_ids"])
    res["work_row"] = {"item_id": longest["item_id"], "repeat": longest["repeat"], "context": len(full)}
    model, settings = b.model, dict(b.settings)

    def mem():
        if not cuda:
            return {"peak_allocated_gib": None, "peak_reserved_gib": None}
        return {"peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / GIB, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / GIB, 3)}

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    def fresh():
        import gc
        sync()
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

    # ---------------------------------------------------------------- E1 teacher-forced logits
    K, L = 128, 8192
    ids = full[:L]

    def stepwise(cache):
        outs = []
        with torch.inference_mode():
            for t in range(L - K, L):
                o = model(input_ids=torch.tensor([[ids[t]]], device=dev), past_key_values=cache, use_cache=True)
                outs.append(o.logits[0, -1].float())
        return torch.stack(outs)

    def cmp(x, y):
        lx, ly = torch.log_softmax(x, -1), torch.log_softmax(y, -1)
        kl = (lx.exp() * (lx - ly)).sum(-1)
        return {"max_abs_dlogit": round((x - y).abs().max().item(), 4), "mean_kl": float(kl.mean().item()),
                "max_kl": float(kl.max().item()), "top1_agree": float((x.argmax(-1) == y.argmax(-1)).float().mean().item())}

    fresh()
    with torch.inference_mode():
        # logits at positions L-K .. L-1: row j predicts the token after ids[L-K+j]
        R = model(input_ids=torch.tensor([ids], device=dev), logits_to_keep=K).logits[0].float()
    e1 = {"context": L, "positions": K, "R_peak": mem()}
    E = {}
    for name, chunk in (("U", None), ("C4", 4096), ("C2", 2048)):
        fresh()
        cache = hp.new_cache(model)
        if chunk is None:
            with torch.inference_mode():
                model(input_ids=torch.tensor([ids[:L - K]], device=dev), past_key_values=cache, use_cache=True,
                      logits_to_keep=1)
        else:
            hp.prefill(model, cache, ids, 0, L - K, chunk, dev)
        E[name] = stepwise(cache)
        e1[f"{name}_peak"] = mem()
        del cache
    # stepwise row j (fed ids[L-K+j] with the cache holding ids[:L-K+j]) predicts the same token as R row j
    for name in ("U", "C4", "C2"):
        e1[f"{name}_vs_R"] = cmp(R, E[name])
    e1["C4_vs_U"] = cmp(E["U"], E["C4"])
    e1["C2_vs_U"] = cmp(E["U"], E["C2"])
    res["E1"] = e1
    del R, E
    event("E1", **{k: v for k, v in e1.items() if k.endswith("_vs_R") or k.endswith("_vs_U")})

    # ---------------------------------------------------------------- E2 / E4 generation equivalence
    def first_div(x, y):
        return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))

    ctx = full[:L]
    for tag, s in (("E2", dict(settings, do_sample=False, temperature=None, top_p=None, top_k=None)),
                   ("E4", dict(settings))):
        s = dict(s, max_new_tokens=64, eos_token_id=list(b.stop_ids))
        fresh()
        ref = b.rt.generate(model, [ctx], [[1] * len(ctx)], s, 12345, 900)[0][len(ctx):]
        ref_peak = mem()
        fresh()
        rc = hp.RowCache(model, dev, 4096, carry=True)
        got, info = rc.run(ctx, s, 12345, 900)
        got = got[len(ctx):]
        rc.release()
        res[tag] = {"tokens": len(ref), "first_divergence": first_div(ref, got), "identical": ref == got,
                    "reference_peak": ref_peak, "rowcache_peak": mem(), "prefill_s": info.get("prefill_s")}
        event(tag, **{k: res[tag][k] for k in ("first_divergence", "identical")})

    # ---------------------------------------------------------------- E3 KV carry
    cue = list(b.tok.encode(hc.CUE, add_special_tokens=False))
    g = dict(settings, do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=list(b.stop_ids))
    seqs = {}
    for carry in (True, False):
        fresh()
        rc = hp.RowCache(model, dev, 4096, carry=carry)
        s1, i1 = rc.run(ctx, dict(g, max_new_tokens=32), 1, 900)
        s2, i2 = rc.run(s1 + cue, dict(g, max_new_tokens=32), 2, 900)
        seqs[carry] = (s1, s2, i2, dict(rc.stats))
        rc.release()
    res["E3"] = {"phase1_identical": seqs[True][0] == seqs[False][0], "phase2_identical": seqs[True][1] == seqs[False][1],
                 "phase2_first_divergence": first_div(seqs[True][1][len(seqs[True][0]) + len(cue):],
                                                      seqs[False][1][len(seqs[False][0]) + len(cue):]),
                 "carry_reused_tokens": seqs[True][2]["cache_reused_tokens"], "carry_prefill_tokens": seqs[True][2]["prefill_tokens"],
                 "rebuild_prefill_tokens": seqs[False][2]["prefill_tokens"], "carry_stats": seqs[True][3],
                 "rebuild_stats": seqs[False][3]}
    event("E3", **{k: res["E3"][k] for k in ("phase1_identical", "phase2_identical", "carry_reused_tokens")})

    # ---------------------------------------------------------------- M memory points
    pts = []

    def point(name, n_ctx, chunk, decode, pool):
        seq = (pool * (n_ctx // len(pool) + 1))[:n_ctx]
        fresh()
        rec = {"name": name, "context": n_ctx, "chunk": chunk, "decode_tokens": decode, "t_start": time.time()}
        try:
            cache = hp.new_cache(model)
            t1 = time.monotonic()
            if chunk is None:
                with torch.inference_mode():
                    model(input_ids=torch.tensor([seq[:-1]], device=dev), past_key_values=cache, use_cache=True,
                          logits_to_keep=1)
            else:
                hp.prefill(model, cache, seq, 0, n_ctx - 1, chunk, dev)
            sync()
            rec["prefill_s"] = round(time.monotonic() - t1, 2)
            rec["prefill_tps"] = round((n_ctx - 1) / rec["prefill_s"], 1)
            rec["after_prefill"] = mem()
            if decode:
                # no stop token: decode exactly `decode` tokens (memory and speed only; the text is discarded)
                s = dict(g, max_new_tokens=decode, eos_token_id=None, pad_token_id=b.stop_ids[-1])
                t2 = time.monotonic()
                outseq = hp.generate(model, cache, seq, s, 7, 1800, dev)
                rec["decode_s"] = round(time.monotonic() - t2, 2)
                rec["decoded"] = len(outseq) - len(seq)
                rec["decode_tps"] = round(rec["decoded"] / rec["decode_s"], 2)
            rec.update(mem(), ok=True)
            del cache
        except torch.OutOfMemoryError as e:   # recorded and recovered; never retried
            rec.update(ok=False, oom=str(e)[:300], **mem())
        except Exception as e:  # noqa: BLE001
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:300], **mem())
        rec["t_end"] = time.time()
        pts.append(rec)
        res["M"] = pts
        event("M", point=rec["name"], **{k: rec.get(k) for k in ("ok", "peak_reserved_gib", "prefill_tps", "decode_tps")})

    work_pool = full                                   # real tokens of the longest work row
    plan = [("work_c4096", len(full), 4096, 256), ("work_c2048", len(full), 2048, 0),
            ("c4096_8k", 8192, 4096, 0), ("c4096_12k", 12288, 4096, 0),
            ("unchunked_8k", 8192, None, 0), ("unchunked_12k", 12288, None, 0),
            ("c4096_24k_stage2_info", 24576, 4096, 0), ("c4096_32k_stage2_info", 32000, 4096, 0)]
    want = None if a.points == "all" else set(a.points.split(","))
    for name, n_ctx, chunk, decode in plan:
        if want is None or name in want:
            point(name, n_ctx, chunk, decode, work_pool)
    res["kv_gib_per_1k_tokens_derived"] = round(1000 * 64 / 2**20, 4)


def verdict(res) -> dict:
    v = {"errors": len(res.get("errors", []))}
    e1 = res.get("E1") or {}
    eq = [e1.get(k) for k in ("C4_vs_R", "C2_vs_R")]
    eq_ok = all(x and x["top1_agree"] >= GATE["top1_min"] and x["mean_kl"] <= GATE["mean_kl_max"] for x in eq)
    v["equivalence"] = "PASS" if eq_ok else "FAIL"
    pts = {p["name"]: p for p in res.get("M") or []}
    w = pts.get("work_c4096")
    if w and w.get("ok") and w.get("peak_reserved_gib") is not None:
        # decode-time growth beyond the 256 measured tokens: 64 KiB per token of KV cache (DERIVED)
        extra = (WORK_DECODE - (w.get("decoded") or 0)) * 64 / 2**20
        v["work_peak_reserved_gib_projected"] = round(w["peak_reserved_gib"] + extra, 3)
        mem_ok = v["work_peak_reserved_gib_projected"] <= GATE["work_peak_reserved_gib_max"]
    else:
        mem_ok = False
    v["memory"] = "PASS" if mem_ok else "FAIL"
    v["smi_check"] = "read the nvidia-smi sampler (gpu-usage CSV) against events/M timestamps; gate <= %.2f GiB" % GATE["smi_peak_gib_max"]
    v["generation_gate"] = "PASS" if (eq_ok and mem_ok and not v["errors"]) else "FAIL"
    return v


if __name__ == "__main__":
    sys.exit(main())
