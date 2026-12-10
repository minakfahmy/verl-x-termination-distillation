#!/usr/bin/env python3
"""P3 inference experiment, stage-1 analysis (opus, 2026-10-16; docs/P3_INFERENCE_EXPERIMENT.md section 2).

Conditions on the 20 dev calibration prompts, repeats 1-5:
  B  calibration run <job-id> (thinking on, xhigh, 12,288 shared), graded by job <job-id>
  C  budget forcing from B's saved tokens (think <= 10,240, forced close, answer <= 2,048)
  A  thinking off, same sampling values, 12,288 total

Prespecified (A5 rev 1): item = inferential unit; H1 C vs B and H2 A vs B by the exact item-level sign-flip
(p3stats.sign_flip_test, parent = item parent_group); Holm over exactly H1-H3. H3 (D vs C) was not run, so the
primary Holm treats H3 as untested (p = 1), which is the conservative reading; the m = 2 reading is also shown.
Sensitivity: exact McNemar over the 100 C/B sample pairs (shared prefix). Effect sizes: parent bootstrap,
10,000 draws, seed 20261015. Cap hits use p3forensics.budget_bound. The final-configuration rule (A5.2,
seven steps) is applied to A, B and C on repeats 1-5. Everything except H1/H2 is descriptive.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verlx_harness import p3stats  # noqa: E402
from verlx_harness.p3forensics import budget_bound  # noqa: E402

THINK_END = 248069  # </think> token id (BUDGET_FORENSICS)
SEED = 20261015


def load_jsonl(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def gen_rows(d):
    rows = load_jsonl(sorted(glob.glob(os.path.join(d, "generations-r*.jsonl"))))
    out = {}
    for r in rows:
        k = (r["item_id"], r["repeat"])
        if k in out:
            raise SystemExit(f"duplicate generation row {k} in {d}")
        out[k] = r
    return out


def result_rows(paths):
    out = {}
    for r in load_jsonl(paths):
        k = (r["item_id"], r["repeat"])
        if k in out:
            raise SystemExit(f"duplicate result row {k}")
        out[k] = r
    return out


def token_split(g):
    """(thinking, injected, answer, closed) from saved output token ids."""
    meta = g.get("meta") or {}
    ids = meta.get("output_token_ids") or []
    cont = meta.get("continuation") or {}
    inj = cont.get("injected_tokens", 0) if cont.get("forced") else 0
    if g.get("finish_reason") == "stop" and ids and ids[-1] in (248044, 248046):  # end-of-text / end-of-turn
        ids = ids[:-1]  # review 5f7c3122 (astra): do not count the stop token as answer
    if THINK_END in ids:
        i = ids.index(THINK_END)
        if cont.get("forced"):
            lo, _hi = cont["injected_span"]
            return lo, inj, len(ids) - i - 1, True
        return i, 0, len(ids) - i - 1, True
    prefix = meta.get("assistant_prefix") or ""
    if "<think>" in prefix and "</think>" not in prefix:
        return len(ids), 0, 0, False  # thinking never closed
    return 0, 0, len(ids), True       # thinking off (empty think block pre-filled): everything is answer


def condition_summary(name, gens, res, items):
    keys = sorted(gens)
    rows = []
    for k in keys:
        g, r = gens[k], res.get(k)
        bb = budget_bound(g)
        th, inj, ans, closed = token_split(g)
        cont = (g.get("meta") or {}).get("continuation") or {}
        peaks = [p.get("peak_allocated_bytes", 0) for p in cont.get("phases", [])]
        rows.append({
            "item": k[0], "repeat": k[1], "area": items[k[0]]["category"], "tier": items[k[0]]["tier"],
            "pass": bool(r and r["terminal"] == "success"),
            "terminal": r["terminal"] if r else "ungraded", "category": r["category"] if r else "ungraded",
            "finish": g["finish_reason"], "truncated": bb["truncated"], "forced": bb["forced"],
            "cap_hit": bb["cap_hit"], "missing": bb["missing"] or r is None,
            "think_closed": closed, "think_tok": th, "injected_tok": inj, "answer_tok": ans,
            "out_tok": g["n_output_tokens"], "new_tok": cont.get("new_model_tokens", g["n_output_tokens"]),
            "reused_tok": cont.get("reused_source_tokens", 0), "wall_s": g["wall_s"],
            "wall_estimated": bool(cont.get("wall_s_estimated")),
            "peak_gib": max(peaks) / 2 ** 30 if peaks else None,
            "text_sha256": r.get("text_sha256") if r else None,
        })
    n = len(rows)

    def rate(f):
        return sum(1 for x in rows if f(x)) / n

    by_item = {}
    for x in rows:
        a = by_item.setdefault(x["item"], [0, 0])
        a[0] += 1
        a[1] += x["pass"]
    item_mean = sum(c / m for m, c in by_item.values()) / len(by_item)
    per_area = {}
    for x in rows:
        a = per_area.setdefault(x["area"], [0, 0])
        a[0] += 1
        a[1] += x["pass"]
    cats = {}
    for x in rows:
        cats[x["category"]] = cats.get(x["category"], 0) + 1
    return rows, by_item, {
        "condition": name, "attempts": n, "passes": sum(x["pass"] for x in rows),
        "pass_at_1_item_mean": round(item_mean, 4),
        "pass_at_5_item_mean": round(p3stats.arm_pass_at_k({k: tuple(v) for k, v in by_item.items()}, 5), 4),
        "items_solved_any": sum(1 for v in by_item.values() if v[1] > 0),
        "final_answer_completion": round(rate(lambda x: x["think_closed"] and x["finish"] == "stop"), 4),
        "truncated_rate": round(rate(lambda x: x["truncated"]), 4),
        "forced_rate": round(rate(lambda x: x["forced"]), 4),
        "cap_hit_rate": round(rate(lambda x: x["cap_hit"]), 4),
        "missing_rate": round(rate(lambda x: x["missing"]), 4),
        "grade_categories": dict(sorted(cats.items())),
        "per_area": {a: {"pass": c, "n": m, "rate": round(c / m, 3)} for a, (m, c) in sorted(per_area.items())},
        "tokens": {
            "think_mean": round(st.mean(x["think_tok"] for x in rows), 1),
            "answer_mean": round(st.mean(x["answer_tok"] for x in rows), 1),
            "answer_median": st.median(x["answer_tok"] for x in rows),
            "injected_total": sum(x["injected_tok"] for x in rows),
            "out_mean": round(st.mean(x["out_tok"] for x in rows), 1),
            "out_median": st.median(x["out_tok"] for x in rows),
            "new_model_tokens_total": sum(x["new_tok"] for x in rows),
            "reused_tokens_total": sum(x["reused_tok"] for x in rows),
        },
        "gpu_s_per_attempt": round(st.mean(x["wall_s"] for x in rows), 1),
        "gpu_s_per_attempt_is_estimated": any(x["wall_estimated"] for x in rows),
        "peak_gib_max": round(max((x["peak_gib"] for x in rows if x["peak_gib"]), default=0), 2) or None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    for c in "BCA":
        ap.add_argument(f"--gen-{c}", required=True)
        ap.add_argument(f"--res-{c}", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {r["item_id"]: r for r in load_jsonl([a.items])}
    parent = {i: r.get("parent_group", i) for i, r in items.items()}
    rows, rates, summ = {}, {}, {}
    for c in "BCA":
        g = gen_rows(getattr(a, f"gen_{c}"))
        r = result_rows(getattr(a, f"res_{c}"))
        if set(g) != set(r):
            raise SystemExit(f"{c}: generation/result keys differ: {sorted(set(g) ^ set(r))[:5]}")
        rows[c], by_item, summ[c] = condition_summary(c, g, r, items)
        rates[c] = {k: tuple(v) for k, v in by_item.items()}
    # C rows must be continuations of the B rows with the same prompt
    gB, gC = gen_rows(a.gen_B), gen_rows(a.gen_C)
    bad = [k for k in gC if gC[k]["prompt_sha256"] != gB[k]["prompt_sha256"]]
    if bad:
        raise SystemExit(f"C/B prompt mismatch {bad[:3]}")

    hyp = {}
    for h, (x, y) in {"H1_C_vs_B": ("C", "B"), "H2_A_vs_B": ("A", "B")}.items():
        hyp[h] = {
            "diff_item_mean": round(p3stats.paired_diff(rates, x, y), 4),
            "sign_flip": p3stats.sign_flip_test(rates, x, y, parent),
            "bootstrap95": p3stats.cluster_bootstrap_diff(rates, x, y, parent, draws=10000, seed=SEED),
            "items_better": sum(1 for i in rates[x] if rates[x][i][1] / rates[x][i][0] > rates[y][i][1] / rates[y][i][0]),
            "items_worse": sum(1 for i in rates[x] if rates[x][i][1] / rates[x][i][0] < rates[y][i][1] / rates[y][i][0]),
        }
    p = {h: v["sign_flip"]["p"] for h, v in hyp.items()}
    holm3 = p3stats.holm({**p, "H3_D_vs_C": 1.0})
    holm2 = p3stats.holm(p)
    for h in hyp:
        hyp[h]["holm_m3_conservative"] = {"p_adj": round(holm3[h][0], 6), "reject": holm3[h][1]}
        hyp[h]["holm_m2"] = {"p_adj": round(holm2[h][0], 6), "reject": holm2[h][1]}
    pc = {(x["item"], x["repeat"]): x["pass"] for x in rows["C"]}
    pb = {(x["item"], x["repeat"]): x["pass"] for x in rows["B"]}
    c_only = sum(1 for k in pc if pc[k] and not pb[k])
    b_only = sum(1 for k in pc if pb[k] and not pc[k])
    hyp["H1_C_vs_B"]["sensitivity_mcnemar"] = {"c_only": c_only, "b_only": b_only,
                                               "p": p3stats.mcnemar_exact(c_only, b_only)}

    # A5.2 final-configuration rule on A, B, C (repeats 1-5; D not run)
    elig = {c: summ[c]["truncated_rate"] <= 0.10 and summ[c]["missing_rate"] <= 0.05 for c in "ABC"}
    order = "CAB"
    cands = [c for c in order if elig[c]]
    if cands:
        best = max(summ[c]["pass_at_1_item_mean"] for c in cands)
        tied = [c for c in cands if best - summ[c]["pass_at_1_item_mean"] < 0.05]
        cheapest = min(summ[c]["gpu_s_per_attempt"] for c in tied)
        tied2 = [c for c in tied if summ[c]["gpu_s_per_attempt"] == cheapest]
        choice = sorted(tied2, key=order.index)[0]
        rule = {"eligible": elig, "within_tie_band": tied, "choice": choice, "budget_binds": False}
    else:
        choice = min("ABC", key=lambda c: (summ[c]["truncated_rate"], order.index(c)))
        rule = {"eligible": elig, "choice": choice, "budget_binds": True}
    stage2 = {"C_eligible": elig["C"], "H1_effect": hyp["H1_C_vs_B"]["diff_item_mean"],
              "stage2_indicated": (not elig["C"]) or hyp["H1_C_vs_B"]["diff_item_mean"] >= 0.10}

    per_item = {i: {c: f"{rates[c][i][1]}/{rates[c][i][0]}" for c in "BCA"} | {"tier": items[i]["tier"],
                "area": items[i]["category"]} for i in sorted(items)}
    out = {"conditions": summ, "hypotheses": hyp, "final_config_rule_A5_2": rule, "stage2_gate": stage2,
           "per_item": per_item,
           "notes": ["dev items only; selected winner's dev score is optimistic and never an estimate",
                     "C wall time charges B's reused prefix at B's measured rate (wall_s_estimated)",
                     "A and B samples are item-paired only; C and B share prefixes (not independent)"]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    rows_out = os.path.splitext(a.out)[0] + "-rows.jsonl"
    with open(rows_out, "w") as f:
        for c in "BCA":
            for x in rows[c]:
                f.write(json.dumps({"condition": c} | x, sort_keys=True) + "\n")
    print(json.dumps({k: out[k] for k in ("final_config_rule_A5_2", "stage2_gate")}, indent=1))


if __name__ == "__main__":
    main()
