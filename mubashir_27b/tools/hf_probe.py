"""Batch-size / memory / throughput probe for the hf backend (GPU pilot step; not a benchmark).

Loads the model once through HFBackend (same validation, integrity, formatting and runtime as
evaluation runs), then for each batch size decodes a fixed number of tokens from real dev
prompts with stop tokens disabled (so every row runs the full length) and records wall time,
output tokens/s and CUDA peak memory. An OOM at one size is recorded and ends the sweep.
Outputs are discarded: this measures the machine, never the model's answers.

--pad-to W left-pads every row to W positions (B5A memory gate). Padded positions are masked but
still computed and cached, so a W-wide batch has exactly the memory footprint of a batch whose
longest real prompt has W tokens. That certifies prompt lengths the dev split does not contain
(e.g. the held-out split's) without reading held-out items.

    python -B -s tools/hf_probe.py --model configs/models/X.json --suite SUITE --out OUT.json \\
        [--gen configs/gen/N.json] [--batch-sizes 1 2 4 8] [--new-tokens 256] [--pad-to W]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultron_eval.backends.hf import HFBackend, left_pad                    # noqa: E402
from ultron_eval.provenance import host_info, now_iso                     # noqa: E402
from ultron_eval.suite import Suite                                       # noqa: E402


def pad_left_to(ids, mask, width, pad_id):
    """Widen a left-padded batch to `width` columns (masked). Never shrinks a batch."""
    cur = len(ids[0])
    if width is None or width == cur:
        return ids, mask, cur
    if width < cur:
        raise ValueError(f"--pad-to {width} is shorter than the longest prompt ({cur} tokens)")
    extra = width - cur
    return ([[pad_id] * extra + r for r in ids], [[0] * extra + m for m in mask], width)


def determinism_flags():
    """Library switches that decide whether GPU kernels are run-to-run deterministic. Recorded,
    never changed: B5A measures the production configuration as it is."""
    try:
        import torch
    except ImportError:
        return None
    b = torch.backends
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": b.cudnn.deterministic, "cudnn_benchmark": b.cudnn.benchmark,
            "matmul_allow_tf32": b.cuda.matmul.allow_tf32,
            "matmul_bf16_reduced_precision": b.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "sdp_flash": b.cuda.flash_sdp_enabled(), "sdp_mem_efficient": b.cuda.mem_efficient_sdp_enabled(),
            "sdp_math": b.cuda.math_sdp_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def probe(backend, prompts, batch_sizes, new_tokens, log=print, pad_to=None):
    """prompts: token-id tuples. Returns one row per batch size."""
    rows = []
    settings = dict(backend.settings, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                    eos_token_id=None, do_sample=False, temperature=None, top_p=None, top_k=None,
                    min_p=None)
    for bs in batch_sizes:
        batch = [prompts[i % len(prompts)] for i in range(bs)]
        ids, mask, width = left_pad(batch, backend.pad_id)
        ids, mask, width = pad_left_to(ids, mask, pad_to, backend.pad_id)
        backend.rt.reset_peak()
        t0 = time.monotonic()
        try:
            seqs = backend.rt.generate(backend.model, ids, mask, settings, seed=0, timeout_s=3600)
        except Exception as e:  # noqa: BLE001 - the probe's purpose is to find the limit
            kind = backend.rt.classify(e)
            backend.rt.after_error()
            rows.append({"batch_size": bs, "padded_prompt_len": width, "error_kind": kind,
                         "error": f"{type(e).__name__}: {e}"[:300]})
            log(f"bs={bs}: {kind} - stopping the sweep")
            break
        wall = time.monotonic() - t0
        produced = sum(len(s) - width for s in seqs)
        mem = backend.rt.memory() or {}
        rows.append({"batch_size": bs, "padded_prompt_len": width, "new_tokens_per_row": new_tokens,
                     "output_tokens": produced, "wall_s": round(wall, 3),
                     "output_tokens_per_s": round(produced / wall, 2),
                     "peak_allocated_bytes": mem.get("peak_allocated"),
                     "peak_reserved_bytes": mem.get("peak_reserved"), "total_bytes": mem.get("total")})
        log(json.dumps(rows[-1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", default="configs/gen/N.json")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--pad-to", type=int, metavar="W", help="left-pad every row to W positions")
    a = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        print("error: the probe loads the model; run it inside a Slurm GPU job", file=sys.stderr)
        return 2
    with open(a.model) as f:
        model_cfg = json.load(f)
    with open(a.gen) as f:
        gen_cfg = json.load(f)
    suite = Suite(a.suite)
    items = suite.items("dev", suite.tasks, False)
    b = HFBackend(model_cfg, gen_cfg, {"items": items, "batch_size": max(a.batch_sizes)})
    longest = sorted(items, key=lambda i: -len(b._formatted[i["item_id"]].ids))
    prompts = [b._formatted[i["item_id"]].ids for i in longest]   # worst-case padding first
    if a.pad_to is not None and a.pad_to < len(prompts[0]):
        print(f"error: --pad-to {a.pad_to} < longest prompt ({len(prompts[0])} tokens)", file=sys.stderr)
        b.close()
        return 2
    report = {"format": "ultron-hf-probe-1", "t": now_iso(), "host": host_info(),
              "hardware": b.hardware(), "backend": b.describe(), "determinism": determinism_flags(),
              "request": {"batch_sizes": a.batch_sizes, "new_tokens": a.new_tokens, "pad_to": a.pad_to,
                          "gen": a.gen},
              "sweep": probe(b, prompts, a.batch_sizes, a.new_tokens, pad_to=a.pad_to)}
    b.close()
    with open(a.out, "x") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
