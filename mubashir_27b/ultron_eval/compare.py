"""Paired comparison of two evaluated runs on the same items (e.g. base vs fine-tuned).

    python3 -B -m ultron_eval.compare RUN_A RUN_B [--allow-incomplete] [--bootstrap 10000]

Refuses unless both runs used the identical item set, prompt versions and evaluator, because
otherwise a difference could come from the measurement rather than the model. Model, generation
and execution settings may differ (that is what is being compared) and are listed.

Per task: accuracy of A and B, delta = B - A with a paired bootstrap 95% CI, and the exact
McNemar test on the discordant pairs; p-values are Holm-adjusted across tasks. Per family: the
delta of the macro accuracy with a task-stratified paired bootstrap CI. The identical-response
rate (byte-equal raw text) is the batch-invariance measure when only execution settings differ.
"""
import argparse
import json
import os
import sys

from . import stats
from .runner import spec_diff

MUST_MATCH = ("suite.sha256", "suite.split", "suite.item_set_sha256", "suite.variants",
              "prompt.task_prompt_versions", "evaluator.version", "evaluator.code_sha256")


class CompareError(Exception):
    pass


def _load(run_dir):
    base = os.path.join(run_dir, "eval")
    try:
        with open(os.path.join(base, "quality.json")) as f:
            q = json.load(f)
        with open(os.path.join(base, "scores.jsonl")) as f:
            scores = [json.loads(line) for line in f if line.strip()]
    except OSError as e:
        raise CompareError(f"{run_dir} has not been evaluated: {e}") from e
    return q, {r["item_id"]: r for r in scores if r["variant"] == 0}


def _get(d, dotted):
    for k in dotted.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def compare(run_a, run_b, allow_incomplete=False, b=10000, seed=20261009):
    (qa, sa), (qb, sb) = _load(run_a), _load(run_b)
    pa, pb = qa["provenance"], qb["provenance"]
    bad = [k for k in MUST_MATCH if _get(pa, k) != _get(pb, k)]
    if bad:
        raise CompareError(f"runs are not comparable; these differ: {bad}")
    if set(sa) != set(sb):
        raise CompareError("runs scored different item sets")
    if not allow_incomplete and "incomplete" in (qa["status"], qb["status"]):
        raise CompareError("a run is incomplete; pass --allow-incomplete to compare anyway")
    tasks = sorted({r["task"] for r in sa.values()})
    per_task, pvals = {}, []
    for t in tasks:
        ids = sorted(i for i, r in sa.items() if r["task"] == t)
        a, bb = [sa[i]["score"] for i in ids], [sb[i]["score"] for i in ids]
        only_a = sum(1 for x, y in zip(a, bb) if x > y)
        only_b = sum(1 for x, y in zip(a, bb) if y > x)
        p = stats.mcnemar_exact(only_a, only_b)
        pvals.append(p)
        same = sum(1 for i in ids if sa[i]["response_sha256"] is not None
                   and sa[i]["response_sha256"] == sb[i]["response_sha256"])
        per_task[t] = {"n": len(ids), "accuracy_a": stats.mean(a), "accuracy_b": stats.mean(bb),
                       "identical_response_rate": same / len(ids),
                       "delta": stats.mean(bb) - stats.mean(a),
                       "delta_ci95": stats.paired_bootstrap_delta(a, bb, b=b, seed=seed),
                       "a_only_correct": only_a, "b_only_correct": only_b, "mcnemar_p": p}
    for t, adj in zip(tasks, stats.holm(pvals)):
        per_task[t]["mcnemar_p_holm"] = adj
    families = {}
    for fam in sorted({r["family"] for r in sa.values()}):
        layout = {}
        for i in sorted(sa):
            if sa[i]["family"] == fam:
                layout.setdefault(sa[i]["subcapability"], {}).setdefault(sa[i]["task"], []).append(
                    (sa[i]["score"], sb[i]["score"]))
        order = [(sc, sorted(ts)) for sc, ts in sorted(layout.items())]
        strata = [layout[sc][t] for sc, ts in order for t in ts]

        def macro(sample, k, order=order):
            vals, i = [], 0
            for _, ts in order:
                vals.append(stats.mean([stats.mean([p[k] for p in sample[i + j]]) for j in range(len(ts))]))
                i += len(ts)
            return stats.mean(vals)
        families[fam] = {"macro_a": macro(strata, 0), "macro_b": macro(strata, 1),
                         "delta": macro(strata, 1) - macro(strata, 0),
                         "delta_ci95": stats.stratified_bootstrap(
                             strata, lambda s: macro(s, 1) - macro(s, 0), b=b, seed=seed)}
    return {
        "format": "ultron-compare-1",
        "a": {"run": run_a, "model": pa["model"], "config_hash": pa["config_hash"], "status": qa["status"]},
        "b": {"run": run_b, "model": pb["model"], "config_hash": pb["config_hash"], "status": qb["status"]},
        "differences": spec_diff({k: pa[k] for k in ("model", "generation", "execution")},
                                 {k: pb[k] for k in ("model", "generation", "execution")}),
        "tasks": per_task, "families": families,
        "note": "Paired design: identical items. Treat Holm-adjusted p-values and CIs as estimates, "
                "not as a pass/fail gate; dev-split comparisons are indicative only.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ultron_eval.compare")
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args(argv)
    try:
        out = compare(a.run_a, a.run_b, a.allow_incomplete, b=a.bootstrap)
    except CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
