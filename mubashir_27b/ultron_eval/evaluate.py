"""Score a run's raw generations and write the report (CPU only; the only reader of gold).

    python3 -B -m ultron_eval.evaluate RUN_DIR --suite SUITE_DIR [--bootstrap 10000]

Writes RUN_DIR/eval/{scores.jsonl, quality.json, perf.json, report.md}. These are derived files:
each evaluation rebuilds all of them from the immutable raw records, atomically, so re-running
can never double-count an item. Raw generations are never modified.

Scientific rules implemented here:
  - The denominator of every task metric is the PLANNED item set. Missing, timed-out and
    errored items count as failures, and a run with missing/errored items is marked INCOMPLETE.
  - Primary accuracy uses canonical items only (variant 0). Surface variants are the same puzzle
    re-rendered; counting them as independent items would inflate n and shrink the CIs by ~sqrt(3).
    They feed a separate consistency section.
  - Strict scoring is primary; lenient scoring is a separate diagnostic column.
  - Wall-clock timeouts score 0 even if partial text exists: they depend on hardware speed, so
    scoring partial text would make results hardware-dependent. Token-budget truncation
    (finish_reason "length") is scored as-is, because the budget is part of the protocol.
  - A family score is a macro-average over its sub-capabilities (each the macro-average of its
    tasks), with a stratified bootstrap CI. No cross-family composite is reported.
"""
import argparse
import json
import os
import sys

from . import stats
from .common import canonical_json, sha256_hex
from .provenance import EVALUATOR_CODE, code_sha256, now_iso
from .runner import all_records, config_hash, sample_items
from .store import item_states
from .suite import Suite, item_sha256
from .tasks import TASKS

EVALUATOR_VERSION = "ultron-evaluator-1"
INVALID = ("no_answer", "no_marker", "parse_error", "schema_error")
CATEGORIES = ("correct", "wrong_answer") + tuple(f"invalid:{s}" for s in INVALID) + (
    "timeout", "error", "missing")


class EvalError(Exception):
    pass


def _atomic_write(path, text):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_run(run_dir):
    with open(os.path.join(run_dir, "run.json")) as f:
        run = json.load(f)
    if config_hash(run["spec"]) != run["config_hash"]:
        raise EvalError("run.json was modified: its spec no longer matches its config_hash")
    return run


def sessions(run_dir):
    path = os.path.join(run_dir, "sessions.jsonl")
    if not os.path.exists(path):
        return []
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except ValueError:      # torn line from a killed process; provenance only
                continue
    out = {}
    for e in events:
        s = out.setdefault(e["session"], {"session": e["session"], "status": "killed (no end event)"})
        if e["event"] == "start":
            s.update(start=e["t"], shard=e["shard"], host=e["host"]["hostname"],
                     python=e["host"]["python"], slurm_job=e["host"]["slurm"].get("SLURM_JOB_ID"),
                     git=e["git"], hardware=e["hardware"],
                     generation_code_sha256=e["generation_code_sha256"],
                     lock_broken=bool(e.get("lock_broken")),
                     torn_tail_repaired=bool(e.get("torn_tail_moved_to")))
            if e.get("backend"):        # B3 backends: identity and load metrics
                b = e["backend"]
                s["backend"] = {k: b.get(k) for k in ("backend_version", "load", "integrity",
                                                      "runtime", "tokenizer", "formatting")}
        else:
            s.update(end=e["t"], status=e["status"], generated=e["generated"])
            for k in ("backend_stats", "error"):
                if e.get(k) is not None:
                    s[k] = e[k]
    return sorted(out.values(), key=lambda s: s.get("start", ""))


# ---------------------------------------------------------------- per-item scoring

def score_items(items, gold, states):
    out = []
    for item in items:
        iid, st = item["item_id"], states.get(item["item_id"])
        rec = {"item_id": iid, "task": item["task"], "family": item["family"],
               "subcapability": item["subcapability"], "level": item["level"],
               "variant": item["variant"], "group_id": item["group_id"],
               "attempts": 0, "finish_reason": None, "score": 0.0, "parse_status": None,
               "lenient_score": 0.0, "diagnostics": {}, "response_sha256": None}
        term = st["terminal"] if st else None
        if st:
            rec["attempts"] = len(st["errors"]) + (1 if term else 0)
        if term is None:
            rec["category"] = "error" if st and st["errors"] else "missing"
        elif term["status"] == "timeout":
            rec.update(category="timeout", finish_reason="timeout",
                       response_sha256=sha256_hex(term["response"] or ""))
        else:
            r = TASKS[item["task"]].score(item["problem"], gold[iid], term["response"])
            if r["score"] not in (0.0, 1.0):
                raise EvalError(f"non-binary score {r['score']} for {iid}")
            ps = r["parse_status"]
            rec.update(score=r["score"], parse_status=ps, lenient_score=r["lenient_score"],
                       finish_reason=term["finish_reason"],
                       response_sha256=sha256_hex(term["response"]),
                       diagnostics={k: v for k, v in sorted(r.items())
                                    if k not in ("score", "parse_status", "lenient_score")})
            rec["category"] = ("correct" if r["score"] == 1.0 else
                               "wrong_answer" if ps == "ok" else f"invalid:{ps}")
            if rec["category"] not in CATEGORIES:
                raise EvalError(f"unexpected outcome {rec['category']} for {iid}")
        out.append(rec)
    return out


# ---------------------------------------------------------------- aggregation

def _rate(k, n):
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": stats.wilson(k, n)}


def _task_block(recs):
    n = len(recs)
    cats = {c: sum(1 for r in recs if r["category"] == c) for c in CATEGORIES}
    correct = cats["correct"]
    parsed = [r for r in recs if r["parse_status"] == "ok"]
    block = {
        "n": n,
        "accuracy": _rate(correct, n),
        "lenient_accuracy": _rate(sum(int(r["lenient_score"]) for r in recs), n),
        "invalid_output_rate": _rate(sum(cats[f"invalid:{s}"] for s in INVALID), n),
        "timeout_rate": _rate(cats["timeout"], n),
        "error_rate": _rate(cats["error"], n),
        "missing_rate": _rate(cats["missing"], n),
        "truncation_rate": _rate(sum(1 for r in recs if r["finish_reason"] == "length"), n),
        "failure_breakdown": cats,
        "by_level": {},
        "diagnostics": {},
    }
    for lv in sorted({r["level"] for r in recs}):
        sub = [r for r in recs if r["level"] == lv]
        block["by_level"][str(lv)] = _rate(sum(1 for r in sub if r["category"] == "correct"), len(sub))
    d = block["diagnostics"]
    if parsed and "partial" in parsed[0]["diagnostics"]:
        d["partial_mean_parsed"] = stats.mean([r["diagnostics"]["partial"] for r in parsed])
        d["constraints_ok_mean_parsed"] = stats.mean([r["diagnostics"]["constraints_ok"] for r in parsed])
    if recs and recs[0]["task"].startswith("planning"):
        good = [r for r in recs if r["category"] == "correct"]
        d["optimal_among_correct"] = _rate(sum(1 for r in good if r["diagnostics"]["optimal"]), len(good))
        if "recovery" in recs[0]["task"]:
            d["stale_replay"] = sum(1 for r in parsed if r["diagnostics"].get("stale_replay"))
    return block


def _family_blocks(canon, b, seed):
    fams = {}
    for fam in sorted({r["family"] for r in canon}):
        subcaps = {}
        for r in canon:
            if r["family"] == fam:
                subcaps.setdefault(r["subcapability"], {}).setdefault(r["task"], []).append(r["score"])
        layout = [(sc, sorted(ts)) for sc, ts in sorted(subcaps.items())]
        strata = [subcaps[sc][t] for sc, ts in layout for t in ts]

        def stat(sample, layout=layout):
            vals, i = [], 0
            for _, ts in layout:
                vals.append(stats.mean([stats.mean(sample[i + j]) for j in range(len(ts))]))
                i += len(ts)
            return stats.mean(vals)
        fams[fam] = {
            "macro_accuracy": stat(strata),
            "ci95_bootstrap": stats.stratified_bootstrap(strata, stat, b=b, seed=seed),
            "bootstrap": {"resamples": b, "seed": seed, "strata": "task"},
            "weighting": "macro over sub-capabilities; each sub-capability = macro over its tasks",
            "subcapabilities": {sc: {"tasks": ts, "macro_accuracy": stats.mean(
                [stats.mean(subcaps[sc][t]) for t in ts])} for sc, ts in layout},
            "n": len([r for r in canon if r["family"] == fam]),
        }
    return fams


def _consistency(recs):
    out = {}
    for task in sorted({r["task"] for r in recs if r["variant"] > 0}):
        groups = {}
        for r in recs:
            if r["task"] == task:
                groups.setdefault(r["group_id"], []).append(r["score"])
        full = [g for g in groups.values() if len(g) > 1]
        variants = [r for r in recs if r["task"] == task and r["variant"] > 0]
        out[task] = {
            "groups": len(full), "renderings_per_group": sorted({len(g) for g in full}),
            "all_renderings_correct": _rate(sum(1 for g in full if min(g) == 1.0), len(full)),
            "consistent_correctness": _rate(sum(1 for g in full if len(set(g)) == 1), len(full)),
            "variant_accuracy": _rate(sum(int(r["score"]) for r in variants), len(variants)),
            "note": "group-level rates; variants are not independent items",
        }
    return out


def build_quality(scored, run, sess, b=10000, seed=20261009):
    spec = run["spec"]
    canon = [r for r in scored if r["variant"] == 0]
    n_cat = {c: sum(1 for r in scored if r["category"] == c) for c in CATEGORIES}
    complete = n_cat["missing"] == 0 and n_cat["error"] == 0
    caveats = []
    if not complete:
        caveats.append(f"INCOMPLETE: {n_cat['missing']} missing and {n_cat['error']} errored items "
                       "are counted as failures; do not use as a reference result.")
    if spec["model"]["backend"] == "fake":
        caveats.append("SYNTHETIC: fake backend; these numbers validate the pipeline, not a model.")
    if spec["suite"]["split"] == "dev":
        caveats.append("DEV SPLIT: small n, used for pipeline/prompt development; no capability claims.")
    hosts = sorted({s.get("host") for s in sess if s.get("host")})
    hw = sorted({canonical_json(s["hardware"]) for s in sess if s.get("hardware") is not None})
    if len(hw) > 1:
        caveats.append(f"MIXED HARDWARE across sessions ({len(hw)} configurations); "
                       "kernel numerics may differ between items.")
    tasks = {}
    for t in sorted({r["task"] for r in canon}):
        tasks[t] = dict(_task_block([r for r in canon if r["task"] == t]),
                        family=TASKS[t].family, subcapability=TASKS[t].subcapability)
    return {
        "format": "ultron-quality-1",
        "status": "complete" if complete else "incomplete",
        "caveats": caveats,
        "completeness": dict(planned=len(scored), planned_canonical=len(canon), **n_cat),
        "tasks": tasks,
        "families": _family_blocks(canon, b, seed),
        "consistency": _consistency(scored),
        "overall": {"reported": False,
                    "reason": "Families measure different capabilities with different item types; "
                              "a pooled score would hide trade-offs and depend on arbitrary family "
                              "sizes. Compare family vectors instead."},
        "provenance": {
            "config_hash": run["config_hash"], "created": run["created"],
            "model": spec["model"],
            "suite": spec["suite"], "prompt": spec["prompt"], "generation": spec["generation"],
            "execution": spec["execution"], "heldout_approval": spec["heldout_approval"],
            "generation_code_sha256": spec["code"]["generation_code_sha256"],
            "evaluator": {"version": EVALUATOR_VERSION, "code_sha256": code_sha256(EVALUATOR_CODE)},
            "sessions": sess, "hosts": hosts, "evaluated_at": now_iso(),
        },
    }


def build_perf(records, sess, backend):
    batches = {}
    for r in records:
        batches.setdefault((r["session"], r["batch"]["pass"], r["batch"]["index"]), r)
    walls = sorted(b["batch"]["wall_s"] for b in batches.values())
    toks = sum(r["n_output_tokens"] or 0 for r in records)
    total = sum(walls)

    def pct(q):
        return walls[min(len(walls) - 1, int(q * len(walls)))] if walls else None
    return {
        "format": "ultron-perf-1",
        "synthetic": backend == "fake",
        "note": "Infrastructure metrics only; never part of a capability score.",
        "attempt_records": len(records), "batches": len(batches),
        "batch_sizes": sorted({b["batch"]["size"] for b in batches.values()}),
        "generation_wall_s": round(total, 4),
        "output_tokens": toks,
        "output_tokens_per_s": round(toks / total, 2) if total else None,
        "items_per_s": round(len(records) / total, 3) if total else None,
        "batch_wall_s": {"p50": pct(0.5), "p90": pct(0.9), "max": walls[-1] if walls else None},
        "prompt_tokens": sum(r["n_prompt_tokens"] or 0 for r in records),
        "sessions": [_perf_session(s) for s in sess],
    }


def _perf_session(s):
    out = {k: s.get(k) for k in ("session", "start", "end", "status", "generated", "host")}
    load = (s.get("backend") or {}).get("load") or {}
    st = s.get("backend_stats") or {}
    # Only metrics the backend actually measured; absent values stay absent (never estimated).
    for k, v in (("load_s", load.get("seconds")),
                 ("allocated_after_load_bytes", load.get("allocated_after_load_bytes")),
                 ("peak_allocated_bytes", st.get("peak_allocated_bytes")),
                 ("peak_reserved_bytes", st.get("peak_reserved_bytes")),
                 ("oom_batches", st.get("oom_batches")), ("error", s.get("error"))):
        if v is not None:
            out[k] = v
    return out


# ---------------------------------------------------------------- markdown

def _pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def _ci(c):
    return "—" if not c else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def render_markdown(q, perf):
    p = q["provenance"]
    lines = [f"# Evaluation report: {p['model']['name']} on {p['suite']['name']} ({p['suite']['split']})",
             "", f"Status: **{q['status'].upper()}** · config `{p['config_hash'][:12]}` · "
             f"evaluator `{p['evaluator']['version']}` · evaluated {p['evaluated_at']}", ""]
    lines += [f"> {c}" for c in q["caveats"]] + ([""] if q["caveats"] else [])
    lines += ["## Families (macro-averaged, 95% stratified bootstrap CI)", "",
              "| Family | n | Macro accuracy | 95% CI |", "|---|---|---|---|"]
    for f, b in q["families"].items():
        lines.append(f"| {f} | {b['n']} | {_pct(b['macro_accuracy'])} | {_ci(b['ci95_bootstrap'])} |")
    lines += ["", "No cross-family overall score: " + q["overall"]["reason"], "",
              "## Tasks (canonical items, strict scoring, Wilson 95% CI)", "",
              "| Task | n | Accuracy | 95% CI | Lenient | Invalid | Timeout | Error | Missing | Truncated |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for t, b in q["tasks"].items():
        lines.append(f"| {t} | {b['n']} | {_pct(b['accuracy']['rate'])} | {_ci(b['accuracy']['ci95'])} | "
                     f"{_pct(b['lenient_accuracy']['rate'])} | {_pct(b['invalid_output_rate']['rate'])} | "
                     f"{_pct(b['timeout_rate']['rate'])} | {_pct(b['error_rate']['rate'])} | "
                     f"{_pct(b['missing_rate']['rate'])} | {_pct(b['truncation_rate']['rate'])} |")
    lines += ["", "## Failure breakdown (counts, canonical items)", "",
              "| Task | " + " | ".join(CATEGORIES) + " |", "|---" * (len(CATEGORIES) + 1) + "|"]
    for t, b in q["tasks"].items():
        lines.append(f"| {t} | " + " | ".join(str(b["failure_breakdown"][c]) for c in CATEGORIES) + " |")
    if q["consistency"]:
        lines += ["", "## Consistency across surface variants (group level)", "",
                  "| Task | Groups | All renderings correct | Consistent correctness | Variant accuracy |",
                  "|---|---|---|---|---|"]
        for t, c in q["consistency"].items():
            lines.append(f"| {t} | {c['groups']} | {_pct(c['all_renderings_correct']['rate'])} | "
                         f"{_pct(c['consistent_correctness']['rate'])} | {_pct(c['variant_accuracy']['rate'])} |")
    lines += ["", "## Provenance", "",
              f"- Model: `{p['model']['model_id']}` @ `{p['model']['revision']}` (backend `{p['model']['backend']}`)",
              f"- Suite: `{p['suite']['name']}` sha256 `{p['suite']['sha256'][:16]}…`, split `{p['suite']['split']}`, "
              f"{p['suite']['n_items']} items, item-set `{p['suite']['item_set_sha256'][:16]}…`",
              f"- Prompt versions: {p['prompt']['task_prompt_versions']}; chat format `{p['prompt']['chat_format']}`",
              f"- Generation: `{p['generation']['name']}` {json.dumps(p['generation'], sort_keys=True)}",
              f"- Execution: {p['execution']}; generation code `{p['generation_code_sha256'][:12]}`; "
              f"evaluator code `{p['evaluator']['code_sha256'][:12]}`",
              f"- Sessions: {len(p['sessions'])} on hosts {p['hosts']}"]
    for s in p["sessions"]:
        lines.append(f"  - `{s['session']}` {s.get('start')} → {s.get('end', '—')}: {s['status']}, "
                     f"git {((s.get('git') or {}).get('commit') or '')[:10]} dirty={(s.get('git') or {}).get('dirty')}, "
                     f"slurm={s.get('slurm_job')}")
    lines += ["", "## Performance (infrastructure only)" + (" — SYNTHETIC" if perf["synthetic"] else ""), "",
              f"{perf['attempt_records']} attempts in {perf['batches']} batches, "
              f"{perf['generation_wall_s']} s generation wall time, {perf['output_tokens_per_s']} output tok/s.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- entry point

def evaluate(run_dir, suite_dir, b=10000, log=print):
    run = load_run(run_dir)
    spec = run["spec"]
    sp = spec["suite"]
    if sp["split"] == "test" and not spec["heldout_approval"]:
        raise EvalError("held-out policy: test gold is read only for runs created with an approval")
    suite = Suite(suite_dir, expected_sha256=sp["sha256"])
    full = suite.items(sp["split"], sp["tasks"], sp["variants"])
    items = sample_items(full, sp["sample"]["per_task"]) if "sample" in sp else full
    plan = [[i["item_id"], item_sha256(i)] for i in items]
    if sha256_hex(canonical_json(plan)) != sp["item_set_sha256"]:
        raise EvalError("dataset mismatch: the suite's item set differs from the one the run used")
    # gold is joined against the complete files (orphan check), then restricted to the run's items
    gold_all = suite.gold(sp["split"], full, variants=sp["variants"])
    gold = {i["item_id"]: gold_all[i["item_id"]] for i in items}
    records, torn = all_records(run_dir)
    for name in torn:
        log(f"warning: {name} ends in an incomplete line (crash or a writer still running); ignored")
    states = item_states(records, {iid: h for iid, h in plan})
    scored = score_items(items, gold, states)
    sess = sessions(run_dir)
    quality = build_quality(scored, run, sess, b=b)
    perf = build_perf(records, sess, spec["model"]["backend"])
    out = os.path.join(run_dir, "eval")
    os.makedirs(out, exist_ok=True)
    _atomic_write(os.path.join(out, "scores.jsonl"),
                  "".join(canonical_json(r) + "\n" for r in scored))
    _atomic_write(os.path.join(out, "quality.json"), json.dumps(quality, indent=2, sort_keys=True))
    _atomic_write(os.path.join(out, "perf.json"), json.dumps(perf, indent=2, sort_keys=True))
    _atomic_write(os.path.join(out, "report.md"), render_markdown(quality, perf))
    return quality, perf, scored


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ultron_eval.evaluate")
    ap.add_argument("run_dir")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args(argv)
    try:
        q, _, _ = evaluate(a.run_dir, a.suite, b=a.bootstrap, log=lambda m: print(m, file=sys.stderr))
    except Exception as e:
        from .store import StoreError
        from .suite import SuiteError
        if isinstance(e, (EvalError, SuiteError, StoreError)):
            print(f"error: {e}", file=sys.stderr)
            return 2
        raise
    print(json.dumps({"status": q["status"], "caveats": q["caveats"],
                      "tasks": {t: b["accuracy"] for t, b in q["tasks"].items()},
                      "families": {f: [b["macro_accuracy"], b["ci95_bootstrap"]]
                                   for f, b in q["families"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
