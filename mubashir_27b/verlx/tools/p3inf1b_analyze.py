#!/usr/bin/env python3
"""P3 inference stage 1b analysis: four conditions on the 20 dev calibration prompts (opus, 2026-10-16).

  owner A = plan B   original thinking (calibration <job-id>, graded <job-id>)
  owner B = plan A   thinking off (stage 1, <job-id>, graded <job-id>)
  owner C = plan C   think 10,240 + forced close + answer 2,048 (stage 1)
  owner D = C4096    think 10,240 + forced close + answer 4,096 (stage 1b, continues C; docs/P3INF_STAGE1B.md)

Reuses tools/p3inf_analyze.py's per-condition summary unchanged (same grading categories, budget_bound,
token split). Adds:
  * D vs C, D vs A(plan), D vs B(plan): exact item-level sign-flip (parent = item parent_group), parent
    bootstrap 95 % interval (10,000 draws, seed 20261015), items better / worse. These comparisons were not
    prespecified in A5 (its H3 was stage-2 D vs C) and are reported as secondary, unadjusted and with Holm over
    the three. D and C share 84 identical rows; D vs C is the effect of the answer budget on the 16 capped rows.
  * exact McNemar over the 100 D/C sample pairs (shared rows), and the per-row table of the rows that changed.
  * per-condition item-mean pass@1 with a parent-bootstrap 95 % interval.
  * format failure rate = grade category "malformed".
  * rule A5.2 three ways, in separate blocks: as written (candidates A, B, C; D there meant stage 2), extended
    with the post hoc candidate C4096 (an amendment, not prespecified), and extended plus the proposed A6
    malformed ceiling (<= 10 %). Tie order is the documented C, A, B, then C4096 last (reviews 62be8fd1, fd43f230).
Review 62be8fd1 fixes: the full 20 x 5 attempt ledger is required for every condition (an absent attempt
refuses the analysis instead of leaving the denominator), and forced rows count answer tokens from the end of
the injected cue (the stage-1 token_split counts the cue's trailing newline tokens as answer).
Everything is descriptive except where a p-value is printed; dev items only, never an estimate of held-out
performance.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verlx_harness import p3stats  # noqa: E402
import p3inf_analyze as s1  # noqa: E402

SEED = 20261015
OWNER = {"B": "A original thinking", "A": "B thinking off", "C": "C forced answer 2048", "D": "D forced answer 4096"}
ORDER = "CABD"            # A5.2 tie order as documented (C, A, B); the post hoc C4096 candidate is appended last


def item_ci(by_item, parent, draws=10000, seed=SEED):
    groups = {}
    for i in by_item:
        groups.setdefault(parent.get(i, i), []).append(i)
    keys = sorted(groups)
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        pick = [i for g in (rng.choice(keys) for _ in keys) for i in groups[g]]
        vals.append(sum(by_item[i][1] / by_item[i][0] for i in pick) / len(pick))
    vals.sort()
    return [round(vals[int(0.025 * draws)], 4), round(vals[int(0.975 * draws) - 1], 4)]


def compare(rates, x, y, parent):
    return {
        "diff_item_mean": round(p3stats.paired_diff(rates, x, y), 4),
        "sign_flip": p3stats.sign_flip_test(rates, x, y, parent),
        "bootstrap95": p3stats.cluster_bootstrap_diff(rates, x, y, parent, draws=10000, seed=SEED),
        "items_better": sum(1 for i in rates[x] if rates[x][i][1] / rates[x][i][0] > rates[y][i][1] / rates[y][i][0]),
        "items_worse": sum(1 for i in rates[x] if rates[x][i][1] / rates[x][i][0] < rates[y][i][1] / rates[y][i][0]),
    }


def a52(summ, malformed_ceiling=None, candidates=ORDER):
    order = [c for c in ORDER if c in candidates]
    elig = {}
    for c in order:
        ok = summ[c]["truncated_rate"] <= 0.10 and summ[c]["missing_rate"] <= 0.05
        if malformed_ceiling is not None:
            ok = ok and summ[c]["format_failure_rate"] <= malformed_ceiling
        elig[c] = ok
    cands = [c for c in order if elig[c]]
    if not cands:
        return {"eligible": elig, "choice": min(order, key=lambda c: (summ[c]["truncated_rate"], order.index(c))),
                "budget_binds": True}
    best = max(summ[c]["pass_at_1_item_mean"] for c in cands)
    tied = [c for c in cands if best - summ[c]["pass_at_1_item_mean"] < 0.05]
    cheapest = min(summ[c]["gpu_s_per_attempt"] for c in tied)
    choice = sorted([c for c in tied if summ[c]["gpu_s_per_attempt"] == cheapest], key=ORDER.index)[0]
    return {"eligible": elig, "within_tie_band": tied, "choice": choice, "budget_binds": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    for c in "BCAD":
        ap.add_argument(f"--gen-{c}", required=True)
        ap.add_argument(f"--res-{c}", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = {r["item_id"]: r for r in s1.load_jsonl([a.items])}
    parent = {i: r.get("parent_group", i) for i, r in items.items()}
    rows, rates, summ, gens = {}, {}, {}, {}
    for c in "BCAD":
        g = s1.gen_rows(getattr(a, f"gen_{c}"))
        r = s1.result_rows(getattr(a, f"res_{c}"))
        if set(g) != set(r):
            raise SystemExit(f"{c}: generation/result keys differ: {sorted(set(g) ^ set(r))[:5]}")
        want = {(i, rep) for i in items for rep in range(1, 6)}
        if set(g) != want:
            raise SystemExit(f"{c}: attempt ledger incomplete or foreign: {sorted(set(g) ^ want)[:5]}")
        rows[c], by_item, summ[c] = s1.condition_summary(c, g, r, items)
        for x in rows[c]:                       # answer tokens after the injected cue, stop token excluded
            gg = g[(x["item"], x["repeat"])]
            cont = (gg.get("meta") or {}).get("continuation") or {}
            if cont.get("forced") and cont.get("injected_span"):
                ids = gg["meta"]["output_token_ids"]
                stop = int(gg["finish_reason"] == "stop" and ids and ids[-1] in (248044, 248046))
                x["answer_tok"] = len(ids) - cont["injected_span"][1] - stop
        summ[c]["tokens"]["answer_mean_after_cue"] = round(sum(x["answer_tok"] for x in rows[c]) / len(rows[c]), 1)
        rates[c] = {k: tuple(v) for k, v in by_item.items()}
        gens[c] = g
        n = summ[c]["attempts"]
        summ[c]["owner_label"] = OWNER[c]
        summ[c]["format_failure_rate"] = round(summ[c]["grade_categories"].get("malformed", 0) / n, 4)
        summ[c]["pass_at_1_item_mean_ci95"] = item_ci(rates[c], parent)
    # D must continue C: same prompt, and every D row starts with its C row's tokens
    for k, d in gens["D"].items():
        c = gens["C"][k]
        if d["prompt_sha256"] != c["prompt_sha256"]:
            raise SystemExit(f"D/C prompt mismatch {k}")
        if d["meta"]["output_token_ids"][:len(c["meta"]["output_token_ids"])] != c["meta"]["output_token_ids"]:
            raise SystemExit(f"D row {k} does not extend its C row")
    hyp = {f"{x}_vs_{y}": compare(rates, x, y, parent) for x, y in (("D", "C"), ("D", "A"), ("D", "B"))}
    holm = p3stats.holm({h: v["sign_flip"]["p"] for h, v in hyp.items()})
    for h in hyp:
        hyp[h]["holm_m3"] = {"p_adj": round(holm[h][0], 6), "reject": holm[h][1]}
    pd = {(x["item"], x["repeat"]): x for x in rows["D"]}
    pc = {(x["item"], x["repeat"]): x for x in rows["C"]}
    d_only = sum(1 for k in pd if pd[k]["pass"] and not pc[k]["pass"])
    c_only = sum(1 for k in pd if pc[k]["pass"] and not pd[k]["pass"])
    hyp["D_vs_C"]["mcnemar_100_pairs"] = {"d_only": d_only, "c_only": c_only, "p": p3stats.mcnemar_exact(d_only, c_only)}
    changed = []
    for k in sorted(pd):
        if gens["D"][k]["meta"]["output_token_ids"] != gens["C"][k]["meta"]["output_token_ids"]:
            changed.append({"item": k[0], "repeat": k[1], "C": pc[k]["category"], "D": pd[k]["category"],
                            "D_finish": pd[k]["finish"], "D_answer_tok": pd[k]["answer_tok"],
                            "C_answer_tok": pc[k]["answer_tok"]})
    unchanged_same_grade = all(pd[k]["category"] == pc[k]["category"] for k in pd
                               if gens["D"][k]["meta"]["output_token_ids"] == gens["C"][k]["meta"]["output_token_ids"])
    per_item = {i: {c: f"{rates[c][i][1]}/{rates[c][i][0]}" for c in "BACD"} | {"tier": items[i]["tier"],
                "area": items[i]["category"]} for i in sorted(items)}
    out = {"conditions": summ, "comparisons_secondary": hyp, "changed_rows_D_vs_C": changed,
           "unchanged_rows_same_grade": unchanged_same_grade,
           "final_config_rule_A5_2_as_written": dict(a52(summ, candidates="CAB"), candidates="A, B, C (prespecified)"),
           "final_config_rule_A5_2_extended_with_D": dict(a52(summ), candidates="A, B, C + post hoc D (amendment)"),
           "final_config_rule_A5_2_extended_with_D_and_A6": dict(a52(summ, 0.10),
                                                                 candidates="A, B, C + post hoc D, A6 ceiling (proposed)"),
           "per_item": per_item,
           "notes": ["dev items only (20, each written by one author: p2-dev, opus, fable or astra; reused); a selected configuration's dev score is optimistic",
                     "D continues C: 84 rows identical, so D vs C isolates the answer budget on the 16 capped rows",
                     "D wall time = C's estimated standalone time + this job's continuation time",
                     "D vs C/A/B were not prespecified in A5 (H3 was stage-2 D vs C): secondary, Holm over 3"]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    with open(os.path.splitext(a.out)[0] + "-rows.jsonl", "w") as f:
        for c in "BCAD":
            for x in rows[c]:
                f.write(json.dumps({"condition": c} | x, sort_keys=True) + "\n")
    print(json.dumps({c: {k: summ[c][k] for k in ("pass_at_1_item_mean", "pass_at_1_item_mean_ci95",
                                                  "truncated_rate", "format_failure_rate", "final_answer_completion")}
                      for c in "BACD"}, indent=1))


if __name__ == "__main__":
    main()
