"""GPU memory gate for choosing a static batch size from a forced-length probe (B5A; stdlib only).

    python3 -B -m ultron_eval.memgate PROBE.json --batch-size 8 --new-tokens 4096 \\
        --min-padded-len 768 [--margin-gib 1.0] [--nontorch-gib 0.5] [--out GATE.json]

Exit status 0 = the measured configuration passes, 1 = it fails, 2 = unusable input.

A batch size passes only if the probe really ran the worst case it is meant to certify and left
headroom on the device:
  - the probe row exists and did not fail (an OOM is a failure, never retried here);
  - every row decoded exactly new_tokens tokens (stop tokens disabled) from a prompt left-padded
    to at least min_padded_len, so the KV cache reached its maximum length;
  - total - peak_reserved - nontorch >= margin.
    total         device memory visible to torch;
    peak_reserved torch caching-allocator peak (what torch actually holds, >= allocated);
    nontorch      CUDA context, cuBLAS workspace etc. that torch does not count (B4: 293 MiB
                  measured as nvidia-smi used - torch reserved; 0.5 GiB assumed);
    margin        1 GiB = the largest reserved-allocated gap seen in B4 at bs=8 (0.45 GiB, i.e.
                  allocator slack that can grow over a long process) + prompt-length estimation
                  error for the held-out split (~0.1 GiB) + ~0.5 GiB for effects one probe
                  cannot see (fragmentation drift over hundreds of batches, driver variation).

predict() is the B4-fitted analytic model, reported next to every measurement so a large
deviation (a wrong mental model of where memory goes) is visible, but it never decides the gate.
"""
import argparse
import json
import sys

GIB, MIB, KIB = 2 ** 30, 2 ** 20, 2 ** 10

# Qwen3.8-27B NF4, transformers 5.17 pure-torch DeltaNet path, sdpa. Derivations in
# docs/stage1/B5A_REPEATABILITY.md section 4; fitted on 18 B4 batches (job <job-id>).
KV_BYTES_PER_TOKEN = 64 * KIB             # 16 attention layers x 2 (K,V) x 4 KV heads x 256 x 2 B
STATE_BYTES_PER_ROW = 148 * MIB           # 48 DeltaNet layers: fp32 recurrent state + conv state
PREFILL_BYTES_PER_TOKEN = 400 * KIB       # transient prefill activations per (row x prompt token)
# Decode-step transients (bnb dequantisation buffers at bs > 1, the KV-cache concatenation copy,
# logits, DeltaNet step temporaries) cannot be separated from the prefill peak in B4, but B4
# bounds them: <= 113 MiB at bs=1 and <= 251 MiB at bs=4 (peak minus end-of-decode KV + state).
# Upper bound through both limits, extrapolated linearly in rows: 64 MiB + 46 MiB x bs.
DECODE_TRANSIENT_BASE_BYTES = 64 * MIB
DECODE_TRANSIENT_PER_ROW_BYTES = 46 * MIB


def predict(weights_bytes, batch_size, padded_len, new_tokens):
    """Predicted torch peak allocation = max(prefill peak, end-of-decode peak)."""
    base = weights_bytes + batch_size * STATE_BYTES_PER_ROW
    prefill = base + batch_size * padded_len * (KV_BYTES_PER_TOKEN + PREFILL_BYTES_PER_TOKEN)
    decode = (base + batch_size * (padded_len + new_tokens) * KV_BYTES_PER_TOKEN
              + DECODE_TRANSIENT_BASE_BYTES + batch_size * DECODE_TRANSIENT_PER_ROW_BYTES)
    return {"prefill_bytes": prefill, "decode_end_bytes": decode, "peak_bytes": max(prefill, decode),
            "phase": "prefill" if prefill >= decode else "decode"}


def decide(probe, batch_size, new_tokens, min_padded_len, margin_bytes=GIB, nontorch_bytes=GIB // 2):
    rows = [r for r in probe.get("sweep", []) if r.get("batch_size") == batch_size]
    out = {"batch_size": batch_size, "new_tokens": new_tokens, "min_padded_len": min_padded_len,
           "margin_bytes": margin_bytes, "nontorch_bytes": nontorch_bytes, "pass": False, "reasons": []}
    if len(rows) != 1:
        out["reasons"].append(f"probe has {len(rows)} rows for batch size {batch_size} (need exactly 1)")
        return out
    r = rows[0]
    out["probe_row"] = r
    if r.get("error_kind"):
        out["reasons"].append(f"probe failed: {r['error_kind']}: {r.get('error', '')}"[:300])
        return out
    if r.get("padded_prompt_len", 0) < min_padded_len:
        out["reasons"].append(f"padded prompt {r.get('padded_prompt_len')} < required {min_padded_len}")
    if r.get("new_tokens_per_row") != new_tokens or r.get("output_tokens") != batch_size * new_tokens:
        out["reasons"].append(f"not a forced-length run: {r.get('output_tokens')} tokens produced, "
                              f"expected {batch_size} x {new_tokens}")
    total, reserved = r.get("total_bytes"), r.get("peak_reserved_bytes")
    if not (isinstance(total, int) and isinstance(reserved, int)):
        out["reasons"].append("probe row lacks total_bytes / peak_reserved_bytes (CPU run?)")
        return out
    headroom = total - reserved - nontorch_bytes
    out.update(total_bytes=total, peak_reserved_bytes=reserved,
               peak_allocated_bytes=r.get("peak_allocated_bytes"), headroom_bytes=headroom,
               utilisation=round((reserved + nontorch_bytes) / total, 4))
    if headroom < margin_bytes:
        out["reasons"].append(f"headroom {headroom / GIB:.2f} GiB < margin {margin_bytes / GIB:.2f} GiB")
    weights = (((probe.get("backend") or {}).get("load") or {}).get("allocated_after_load_bytes"))
    if isinstance(weights, int) and isinstance(r.get("peak_allocated_bytes"), int):
        p = predict(weights, batch_size, r["padded_prompt_len"], new_tokens)
        p["measured_over_predicted"] = round(r["peak_allocated_bytes"] / p["peak_bytes"], 4)
        out["prediction"] = p
    out["pass"] = not out["reasons"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ultron_eval.memgate", description=__doc__.split("\n")[0])
    ap.add_argument("probe")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--new-tokens", type=int, required=True)
    ap.add_argument("--min-padded-len", type=int, required=True)
    ap.add_argument("--margin-gib", type=float, default=1.0)
    ap.add_argument("--nontorch-gib", type=float, default=0.5)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        with open(a.probe) as f:
            probe = json.load(f)
    except (OSError, ValueError) as e:
        print(f"error: unusable probe file {a.probe}: {e}", file=sys.stderr)
        return 2
    d = decide(probe, a.batch_size, a.new_tokens, a.min_padded_len,
               int(a.margin_gib * GIB), int(a.nontorch_gib * GIB))
    text = json.dumps(d, indent=2, sort_keys=True)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text + "\n")
    print(text)
    return 0 if d["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
