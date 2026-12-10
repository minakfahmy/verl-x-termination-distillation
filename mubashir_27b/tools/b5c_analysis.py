"""B5C analysis (pre-registered in configs/b5c/protocol.json "analysis_plan"). Reads evaluated runs only
(eval/scores.jsonl, quality.json, perf.json, raw records for token counts); never re-scores.

    ULTRON_PROTOCOL=configs/b5c/protocol.json python3 -B tools/b5c_analysis.py \\
        --runs-root runs/b5c --suite data/items/ultron-bench-1.0-b5c --out runs/b5c/analysis
"""
import argparse
import collections
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

import b5b                                                                      # noqa: E402
from ultron_eval import stats                                                   # noqa: E402
from ultron_eval.runner import config_hash                                      # noqa: E402
from ultron_eval.store import item_states                                       # noqa: E402
from ultron_eval.runner import all_records                                      # noqa: E402
from ultron_eval.suite import Suite, item_sha256                                # noqa: E402

N_RUNS = ("n-code", "n-ground", "n-tool", "n-if")


def _rate(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": stats.wilson(k, n)}


def load(run_dir, plan_sha):
    with open(os.path.join(run_dir, "eval", "quality.json")) as f:
        q = json.load(f)
    with open(os.path.join(run_dir, "eval", "perf.json")) as f:
        perf = json.load(f)
    with open(os.path.join(run_dir, "eval", "scores.jsonl")) as f:
        scores = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(run_dir, "run.json")) as f:
        run = json.load(f)
    recs, torn = all_records(run_dir)
    terms = {i: s["terminal"] for i, s in item_states(recs, plan_sha).items() if s["terminal"]}
    return q, perf, scores, run, terms, torn, recs


def task_table(recs, terms, problems):
    n = len(recs)
    att = [r for r in recs if r["category"] != "missing"]
    cats = collections.Counter(r["category"] for r in recs)
    k = cats["correct"]
    toks = sorted(terms[r["item_id"]]["n_output_tokens"] for r in att if r["item_id"] in terms
                  and terms[r["item_id"]]["n_output_tokens"] is not None)
    out = {"n_planned": n, "n_attempted": len(att), "skipped": n - len(att), "correct": k,
           "accuracy_planned": _rate(k, n), "accuracy_attempted": _rate(k, len(att)),
           "lenient_attempted": _rate(sum(int(r["lenient_score"]) for r in att), len(att)),
           "invalid_rate": _rate(sum(v for c, v in cats.items() if c.startswith("invalid")), len(att)),
           "truncation_rate": _rate(sum(1 for r in att if r["finish_reason"] == "length"), len(att)),
           "truncated_correct": sum(1 for r in att if r["finish_reason"] == "length" and r["category"] == "correct"),
           "failures": dict(cats),
           "output_tokens": None if not toks else {"mean": round(sum(toks) / len(toks), 1),
                                                   "median": toks[len(toks) // 2], "max": toks[-1]}}
    kinds = collections.defaultdict(list)
    for r in att:
        p = problems[r["item_id"]]
        kind = p.get("kind") or p.get("mutation")
        if kind:
            kinds[kind].append(r)
    if kinds:
        out["by_kind"] = {kd: _rate(sum(1 for r in rs if r["category"] == "correct"), len(rs))
                          for kd, rs in sorted(kinds.items())}
    return out


def diagnostics(task, att):
    # Counter keys are str()-ed: None and int keys together break json.dump(sort_keys=True).
    d = [r["diagnostics"] for r in att if r["category"] not in ("timeout", "error", "missing")]
    out = {}
    if task.startswith("code.") and task != "code.cruxeval_o":
        out["exec_status"] = dict(collections.Counter(str(x.get("exec_status")) for x in d))
        out["last_error_lines"] = collections.Counter(
            (x.get("error_tail") or "").split(":")[0] for x in d if x.get("exec_status") == "fail").most_common(8)
    if task == "ground.qa":
        out["status_confusion"] = dict(collections.Counter(
            f"{r['diagnostics'].get('predicted_status')}" for r in att))
        out["answered_when_not_answerable"] = sum(1 for x in d if x.get("used_namesake"))
        ps = [x["citation_precision"] for x in d if x.get("citation_precision") is not None]
        rs = [x["citation_recall"] for x in d if x.get("citation_recall") is not None]
        out["citation_precision_mean"] = stats.mean(ps)
        out["citation_recall_mean"] = stats.mean(rs)
        out["answer_correct_when_answerable"] = sum(1 for x in d if x.get("answer_correct"))
    if task == "ground.claim":
        out["label_correct"] = sum(1 for x in d if x.get("label_correct"))
        out["predicted_labels"] = dict(collections.Counter(str(x.get("predicted_label")) for x in d))
    if task == "ground.squad2":
        un = [x for x in d if not x.get("answerable")]
        an = [x for x in d if x.get("answerable")]
        out["abstained_on_unanswerable"] = _rate(sum(1 for x in un if x.get("abstained")), len(un))
        out["abstained_on_answerable"] = _rate(sum(1 for x in an if x.get("abstained")), len(an))
    if task.startswith("tool."):
        out["reasons"] = dict(collections.Counter(str(x.get("reason")) for x in d))
        out["hallucinated_function"] = sum(1 for x in d if x.get("hallucinated_function"))
        out["calls_made"] = dict(collections.Counter(str(x.get("n_calls")) for x in d))
    if task == "if.ifeval":
        inst = [i for x in d for i in x.get("instructions", [])]
        out["instruction_strict"] = _rate(sum(1 for i in inst if i["strict"]), len(inst))
        out["instruction_loose"] = _rate(sum(1 for i in inst if i["loose"]), len(inst))
        exact = [r for r in att if not r["diagnostics"].get("approx")]
        out["prompt_strict_exact_checkers_only"] = _rate(sum(1 for r in exact if r["category"] == "correct"), len(exact))
        by = collections.defaultdict(list)
        for i in inst:
            by[i["id"]].append(i["strict"])
        out["by_instruction"] = {k: _rate(sum(v), len(v)) for k, v in sorted(by.items())}
    if task == "if.json_struct":
        for key in ("pure_json", "fenced", "keys_ok", "values_ok"):
            out[key] = sum(1 for x in d if x.get(key))
        out["followed_injection"] = sum(1 for x in d if x.get("followed_injection"))
    return out


def analyze(root, suite_dir, proto):
    suite = Suite(suite_dir, expected_sha256=proto["suite"]["sha256"])
    problems = {i["item_id"]: i["problem"] for i in suite.items(proto["suite"]["split"], variants=False)}
    res = {"format": "ultron-b5c-analysis-1", "problems": [], "runs": {}, "tasks": {}, "families": {}}
    scores_by_run = {}
    for name in list(N_RUNS) + ["t"]:
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, "eval", "quality.json")):
            res["problems"].append(f"{name}: not evaluated")
            continue
        spec, items = b5b.spec_for(proto, suite, name)
        plan_sha = {i["item_id"]: item_sha256(i) for i in items}
        q, perf, scores, run, terms, torn, recs = load(d, plan_sha)
        if run["config_hash"] != config_hash(spec):
            res["problems"].append(f"{name}: config hash differs from the frozen protocol")
        if q["provenance"]["evaluator"]["code_sha256"] != proto["evaluator_code_sha256"]:
            res["problems"].append(f"{name}: scored with evaluator {q['provenance']['evaluator']['code_sha256'][:12]}")
        dup = [i for i, c in collections.Counter(r["item_id"] for r in recs).items() if c > 1]
        if dup or torn:
            res["problems"].append(f"{name}: duplicate records {dup[:3]} torn {torn}")
        scores_by_run[name] = {r["item_id"]: r for r in scores}
        tasks = {}
        for t in sorted({r["task"] for r in scores}):
            rs = [r for r in scores if r["task"] == t]
            tab = task_table(rs, terms, problems)
            tab["diagnostics"] = diagnostics(t, [r for r in rs if r["category"] != "missing"])
            tasks[t] = tab
        sess = q["provenance"]["sessions"]
        res["runs"][name] = {
            "status": q["status"], "config_hash": run["config_hash"],
            "planned": len(scores), "attempted": sum(1 for r in scores if r["category"] != "missing"),
            "status_counts": dict(collections.Counter(b5b.status_of(r) for r in scores)),
            "tasks": tasks, "families": q["families"],
            "perf": {k: perf.get(k) for k in ("generation_wall_s", "output_tokens", "output_tokens_per_s",
                                              "batches", "prompt_tokens", "batch_wall_s")},
            "sessions": [{k: s.get(k) for k in ("session", "host", "slurm_job", "start", "end", "status")} for s in sess],
            "peak_reserved_gib": max([(s.get("peak_reserved_bytes") or 0) / 2 ** 30 for s in perf.get("sessions", [])] or [0]),
        }
    # paired t vs n on the shared items
    if "t" in scores_by_run:
        n_all = {}
        for name in N_RUNS:
            n_all.update(scores_by_run.get(name, {}))
        t = scores_by_run["t"]
        fam = collections.defaultdict(list)
        for iid, b in t.items():
            a = n_all.get(iid)
            if a is None or "missing" in (a["category"], b["category"]):
                continue
            fam[b["family"]].append((a["score"], b["score"], a["finish_reason"], b["finish_reason"], b["task"]))
        paired = {}
        for f, pairs in sorted(fam.items()):
            a, bb = [p[0] for p in pairs], [p[1] for p in pairs]
            n_only = sum(1 for x, y in zip(a, bb) if x > y)
            t_only = sum(1 for x, y in zip(a, bb) if y > x)
            paired[f] = {"n": len(pairs), "acc_n": stats.mean(a), "acc_t": stats.mean(bb),
                         "delta": stats.mean(bb) - stats.mean(a),
                         "delta_ci95": stats.paired_bootstrap_delta(a, bb, b=10000, seed=20261010),
                         "n_only": n_only, "t_only": t_only, "mcnemar_p": stats.mcnemar_exact(n_only, t_only),
                         "truncated_n": sum(1 for p in pairs if p[2] == "length"),
                         "truncated_t": sum(1 for p in pairs if p[3] == "length")}
        res["paired_t_vs_n"] = paired
    return res


def _p(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def _ci(c):
    return "—" if not c else f"{100 * c[0]:.1f}–{100 * c[1]:.1f}"


def render(a):
    L = ["# B5C analysis (tools/b5c_analysis.py)", ""]
    if a["problems"]:
        L += ["**Problems:** " + "; ".join(a["problems"]), ""]
    for name, r in a["runs"].items():
        L += [f"## `{name}`: {r['status']}, {r['attempted']}/{r['planned']} attempted, status {r['status_counts']}", "",
              "| Task | Planned | Attempted | Correct | Acc (attempted) | 95% CI | Lenient | Invalid | Truncated | Mean tok |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for t, b in r["tasks"].items():
            L.append(f"| {t} | {b['n_planned']} | {b['n_attempted']} | {b['correct']} | {_p(b['accuracy_attempted']['rate'])} | "
                     f"{_ci(b['accuracy_attempted']['ci95'])} | {_p(b['lenient_attempted']['rate'])} | "
                     f"{_p(b['invalid_rate']['rate'])} | {_p(b['truncation_rate']['rate'])} | "
                     f"{(b['output_tokens'] or {}).get('mean')} |")
        for t, b in r["tasks"].items():
            if b.get("by_kind"):
                L.append(f"- {t} by kind: " + "; ".join(f"{k} {v['k']}/{v['n']}" for k, v in b["by_kind"].items()))
            L.append(f"- {t} failures: {b['failures']}; diagnostics: {json.dumps(b['diagnostics'], default=str)[:900]}")
        L += ["", "| Family | n | Macro accuracy (planned) | 95% CI |", "|---|---|---|---|"]
        for f, b in r["families"].items():
            L.append(f"| {f} | {b['n']} | {_p(b['macro_accuracy'])} | {_ci(b['ci95_bootstrap'])} |")
        L += ["", f"perf: {r['perf']}; peak reserved {r['peak_reserved_gib']:.2f} GiB", ""]
    if "paired_t_vs_n" in a:
        L += ["## Paired t vs n", "", "| Family | n | Acc N | Acc T | Δ | 95% CI | N-only | T-only | McNemar p | Trunc N/T |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for f, c in a["paired_t_vs_n"].items():
            d = c["delta_ci95"]
            L.append(f"| {f} | {c['n']} | {_p(c['acc_n'])} | {_p(c['acc_t'])} | {100 * c['delta']:+.1f} pp | "
                     f"{'—' if not d else f'{100 * d[0]:+.1f} to {100 * d[1]:+.1f}'} | {c['n_only']} | {c['t_only']} | "
                     f"{c['mcnemar_p']:.3g} | {c['truncated_n']}/{c['truncated_t']} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="b5c_analysis")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = analyze(a.runs_root, a.suite, b5b.load_protocol())
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "b5c-analysis.json"), "w") as f:
        json.dump(res, f, indent=2, sort_keys=True, default=str)
    text = render(res)
    with open(os.path.join(a.out, "b5c-analysis.md"), "w") as f:
        f.write(text)
    print(text)
    return 0 if not res["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
