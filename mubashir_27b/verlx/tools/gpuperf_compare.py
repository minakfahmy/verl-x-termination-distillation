#!/usr/bin/env python3
"""Compare the greedy correctness records of two gpuperf runs (tools/gpuperf_bench.py --correctness), e.g. frozen
(reference linear-attention paths) vs kern (fla + causal-conv1d). Pure JSON; no torch.

For each prompt: tokens identical?, first divergence index, and the reference run's top-1/top-2 logit margin at that
step (a small margin means a near-tie that any floating-point change can flip).
Also prints the grid side by side. Usage: gpuperf_compare.py REF/gpuperf.json NEW/gpuperf.json
"""
import json
import sys


def compare(ref: dict, new: dict) -> dict:
    out = []
    by = {r["prompt"]: r for r in new["correctness"]}
    for r in ref["correctness"]:
        n = by.get(r["prompt"])
        if n is None or n["prompt_tokens"] != r["prompt_tokens"] or n["prompt_seed"] != r["prompt_seed"]:
            out.append({"prompt": r["prompt"], "status": "missing_or_mismatched_prompt"})
            continue
        a, b = r["new_ids"], n["new_ids"]
        div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if div is None and len(a) != len(b):
            div = min(len(a), len(b))
        rec = {"prompt": r["prompt"], "prompt_tokens": r["prompt_tokens"], "n": len(a), "identical": div is None,
               "first_divergence": div,
               "max_abs_top1_logit_diff_before_div": round(max(
                   (abs(x - y) for x, y in zip(r["top1_logit"][:div], n["top1_logit"][:div])), default=0.0), 4)}
        if div is not None:
            rec["ref_margin_at_div"] = r["top1_top2_margin"][div]
            rec["new_margin_at_div"] = n["top1_top2_margin"][div]
            rec["matching_prefix"] = div
        out.append(rec)
    return {"ref_job": ref["job"], "new_job": new["job"], "prompts": out,
            "all_identical": all(p.get("identical") for p in out)}


def main(argv):
    ref, new = (json.load(open(p)) for p in argv[1:3])
    print(json.dumps(compare(ref, new), indent=1))
    key = lambda r: (r["prompt_tokens"], r["batch"])  # noqa: E731
    nb = {key(r): r for r in new["grid"]}
    print("\nL      B  | prefill tok/s ref -> new | decode agg ref -> new | per-seq ref -> new | peak res GiB ref -> new")
    for r in ref["grid"]:
        n = nb.get(key(r), {})
        g = lambda d, k: d.get(k, d.get("status", "-"))  # noqa: E731
        print(f"{r['prompt_tokens']:<6} {r['batch']:<2} | {g(r, 'prefill_tok_s')} -> {g(n, 'prefill_tok_s')} | "
              f"{g(r, 'decode_tok_s_aggregate')} -> {g(n, 'decode_tok_s_aggregate')} | "
              f"{g(r, 'decode_tok_s_per_seq')} -> {g(n, 'decode_tok_s_per_seq')} | "
              f"{r.get('peak_reserved_gib')} -> {n.get('peak_reserved_gib')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
