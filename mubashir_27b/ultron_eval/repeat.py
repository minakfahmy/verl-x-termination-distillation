"""Repeatability analysis of two generation runs on the same items (B5A; stdlib only).

    python3 -B -m ultron_eval.repeat RUN_A RUN_B [--out REPORT.json] [--allow-code-change]

Reads raw records (generations/*.jsonl) and, when present, eval/scores.jsonl; never reads gold.
Four agreement levels per item, deliberately kept separate:
  1. token identity    the generated token ids are equal (the strongest, numerics-level claim);
  2. text identity     the stored response strings are equal;
  3. parsed answer     the strictly extracted final answers are equal (both unparseable with the
                       same status also counts as agreement: the same failure was reproduced);
  4. correctness       the evaluator's primary scores are equal.
Agreement at 3-4 does not imply identical computation, and a token difference is not a reasoning
failure: it is a measurement of numerical reproducibility, reported as such.

Comparison kinds, from the difference between the two frozen run specs:
  same-config   identical spec (an exact repeat; for sampled runs, the same seeds);
  batch-size    only execution.batch_size differs (greedy only; sampling streams are batch-bound);
  budget        only generation max_new_tokens / timeout_s / version differ. Greedy decoding of
                the first m = min(budgets) tokens is the same computation under both budgets, so
                the token comparison is made on the first m tokens; items that one run cut at m
                are "censored" for levels 2-4 (their answers are not comparable);
  combinations of batch-size and budget.
Any other difference (model, prompts, suite, items, seeds, sampling) is refused. A change of the
generation-code hash is refused unless --allow-code-change, and is then reported.

Batch integrity: an item counts toward exact-repeat claims only if it was generated on attempt 1
in its nominal static batch (same members as planned). A resumed run re-sends only the unfinished
members of a batch, which changes the batch shape and therefore the numerics; such items are
reported as "rebatched", compared, but kept out of the exact-repeat verdict.
"""
import argparse
import json
import os
import statistics
import sys

from . import stats
from .common import canonical_json
from .runner import spec_diff
from .scorers import extract as ex
from .scorers.planning import parse_strict
from .store import read_records

BUDGET_KEYS = {"generation.max_new_tokens", "generation.timeout_s", "generation.version"}
BATCH_KEYS = {"execution.batch_size"}
CODE_KEYS = {"code.generation_code_sha256"}
TERMINAL = ("completed", "timeout")


class RepeatError(Exception):
    pass


def _norm(obj):
    if isinstance(obj, str):
        return " ".join(obj.split()).lower()
    if isinstance(obj, list):
        return [_norm(x) for x in obj]
    if isinstance(obj, dict):
        return {_norm(k): _norm(v) for k, v in obj.items()}
    return obj


def parsed_answer(task, response):
    """(canonical answer string or None, parse status) with the scorers' strict extraction."""
    if task.startswith("planning."):
        plan, status = parse_strict(response)
        return (canonical_json(plan) if plan is not None else None), status
    obj, status = ex.strict_json(response)
    return (canonical_json(_norm(obj)) if status == ex.OK else None), status


def load_run(run_dir):
    try:
        with open(os.path.join(run_dir, "run.json")) as f:
            stored = json.load(f)
    except (OSError, ValueError) as e:
        raise RepeatError(f"{run_dir}: no readable run.json: {e}") from e
    spec = stored["spec"]
    gdir = os.path.join(run_dir, "generations")
    shards = {}
    for name in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
        if name.endswith(".jsonl"):
            recs, tail = read_records(os.path.join(gdir, name))
            if tail:
                raise RepeatError(f"{run_dir}/generations/{name} ends in a torn line; resume the run first")
            shards[name] = recs
    scores = None
    spath = os.path.join(run_dir, "eval", "scores.jsonl")
    if os.path.exists(spath):
        with open(spath) as f:
            # every generated item, variants included: repeatability is per generation
            scores = {r["item_id"]: r for r in map(json.loads, filter(str.strip, f))}
    return {"dir": run_dir, "spec": spec, "config_hash": stored["config_hash"], "shards": shards,
            "scores": scores}


def _nominal_batches(spec, item_ids):
    """{(shard_index, batch_index): frozenset(members)} of the runner's static pass-0 batches."""
    order, bs, n = sorted(item_ids), spec["execution"]["batch_size"], spec["execution"]["shards"]
    out = {}
    for s in range(n):
        mine = order[s::n]
        for k in range(0, len(mine), bs):
            out[(s, k // bs)] = frozenset(mine[k:k + bs])
    return out


def item_outcomes(run):
    """item_id -> outcome dict for every item that has a record."""
    spec = run["spec"]
    all_ids = sorted({r["item_id"] for recs in run["shards"].values() for r in recs})
    nominal = _nominal_batches(spec, all_ids)
    out = {}
    for name, recs in run["shards"].items():
        shard = int(name.split("-")[1])
        groups = {}
        for r in recs:
            groups.setdefault((r["session"], r["batch"]["pass"], r["batch"]["index"]), set()).add(r["item_id"])
        for r in recs:
            o = out.setdefault(r["item_id"], {"errors": 0, "record": None})
            if r["status"] == "error":
                o["errors"] += 1
                continue
            # batch.size is what was sent in that call; surviving records can be fewer (a crash
            # between generation and the append loses the rest of the batch's records).
            planned = nominal.get((shard, r["batch"]["index"]), frozenset())
            seen = groups[(r["session"], r["batch"]["pass"], r["batch"]["index"])]
            o["record"] = r
            o["nominal_batch"] = (r["attempt"] == 1 and r["batch"]["pass"] == 0
                                  and r["batch"]["size"] == len(planned) and seen <= planned)
    for iid, o in out.items():
        r = o["record"]
        if r is None:
            continue
        meta = r.get("backend_meta") or {}
        batch = meta.get("batch") or {}
        answer, pstatus = parsed_answer(r["task"], r["response"]) if r["response"] is not None else (None, "no_response")
        score = run["scores"].get(iid, {}).get("score") if run["scores"] is not None else None
        o.update(task=r["task"], status=r["status"], finish=r["finish_reason"], text=r["response"],
                 ids=meta.get("output_token_ids"), prompt_sha=meta.get("prompt_ids_sha256"),
                 n_out=r["n_output_tokens"], answer=answer, parse_status=pstatus, score=score,
                 rows=batch.get("rows"), batch_wall=r["batch"]["wall_s"],
                 steps=batch.get("generated_steps"), batch_key=(r["session"], r["batch"]["pass"],
                                                                r["batch"]["index"]),
                 peak_alloc=batch.get("peak_allocated_bytes"), peak_reserved=batch.get("peak_reserved_bytes"))
    return out


def classify(spec_a, spec_b, allow_code_change=False):
    diff = set(spec_diff(spec_a, spec_b))
    other = diff - BUDGET_KEYS - BATCH_KEYS - CODE_KEYS
    if other:
        raise RepeatError(f"not a repeatability comparison; these differ: {sorted(other)}")
    if diff & CODE_KEYS and not allow_code_change:
        raise RepeatError("generation code differs between the runs; pass --allow-code-change to compare")
    if diff & BATCH_KEYS and spec_a["generation"]["do_sample"]:
        raise RepeatError("sampled runs with different batch sizes are not comparable (one random "
                          "stream per batch)")
    parts = [k for k, keys in (("batch-size", BATCH_KEYS), ("budget", BUDGET_KEYS)) if diff & keys]
    return ("+".join(parts) or "same-config"), sorted(diff)


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_items(oa, ob, m, budgets_differ=False):
    """Per-item comparison; m = common token budget."""
    rows = []
    for iid in sorted(set(oa) | set(ob)):
        a, b = oa.get(iid, {}), ob.get(iid, {})
        row = {"item_id": iid, "task": a.get("task") or b.get("task")}
        if not (a.get("record") and b.get("record")):
            row.update(comparable=False, reason="missing terminal record in "
                       + ("A" if not a.get("record") else "B"))
            rows.append(row)
            continue
        if a["prompt_sha"] and b["prompt_sha"] and a["prompt_sha"] != b["prompt_sha"]:
            raise RepeatError(f"{iid}: the two runs sent different prompt tokens")
        row.update(comparable=True, nominal_batch=bool(a["nominal_batch"] and b["nominal_batch"]),
                   finish=[a["finish"], b["finish"]], n_out=[a["n_out"], b["n_out"]],
                   status=[a["status"], b["status"]])
        if "timeout" in (a["status"], b["status"]):
            # A wall-clock stop depends on machine speed, not on the model: never a repeat datum.
            row.update(comparable=False, reason="wall-clock timeout in " + ("A" if a["status"] == "timeout" else "B"))
            rows.append(row)
            continue
        # Under different budgets, a run whose first m tokens contain no stop token would have
        # been cut by the smaller budget: its answer is not comparable, only its token prefix.
        censored = budgets_differ and any(
            o["n_out"] is not None and o["n_out"] >= m and not (o["finish"] == "stop" and o["n_out"] <= m)
            for o in (a, b))
        if a["ids"] is not None and b["ids"] is not None:
            ta, tb = a["ids"][:m], b["ids"][:m]
            row["token_identical"] = ta == tb
            row["first_divergence"] = first_divergence(ta, tb)
            row["common_prefix_tokens"] = row["first_divergence"] if row["first_divergence"] is not None else len(ta)
        else:
            row["token_identical"] = None          # backend did not record token ids (fake runs)
        row["censored"] = censored
        if censored:
            row.update(text_identical=None, answer_agree=None, correctness_agree=None)
        else:
            row["text_identical"] = a["text"] == b["text"]
            row["answer_agree"] = (a["answer"] == b["answer"] if a["answer"] is not None or b["answer"] is not None
                                   else a["parse_status"] == b["parse_status"])
            row["answers"] = [a["answer"], b["answer"]] if a["answer"] != b["answer"] else None
            row["parse_status"] = [a["parse_status"], b["parse_status"]]
            row["correctness_agree"] = (a["score"] == b["score"]
                                        if a["score"] is not None and b["score"] is not None else None)
            row["scores"] = [a["score"], b["score"]]
        rows.append(row)
    return rows


def _rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    k = sum(1 for v in vals if v)
    return {"agree": k, "n": len(vals), "rate": (k / len(vals)) if vals else None,
            "wilson95": stats.wilson(k, len(vals))}


def runtime(o):
    """Throughput / latency of one run from its batch records (unique batches only)."""
    batches = {}
    for v in o.values():
        if v.get("record"):
            batches[v["batch_key"]] = (v["batch_wall"], v["steps"], v["rows"])
    walls = [w for w, _, _ in batches.values()]
    tokens = sum(v["n_out"] or 0 for v in o.values() if v.get("record"))
    rates = [s / w for w, s, _ in batches.values() if s and w]
    peaks = [v["peak_alloc"] for v in o.values() if v.get("peak_alloc")]
    reserved = [v["peak_reserved"] for v in o.values() if v.get("peak_reserved")]
    return {"batches": len(batches), "generate_wall_s": round(sum(walls), 3), "output_tokens": tokens,
            "output_tokens_per_s": round(tokens / sum(walls), 3) if walls and sum(walls) else None,
            "batch_wall_s": sorted(round(w, 3) for w in walls),
            "decode_steps_per_s": sorted(round(r, 4) for r in rates),
            "peak_allocated_bytes": max(peaks) if peaks else None,
            "peak_reserved_bytes": max(reserved) if reserved else None}


def paired_timing(oa, ob):
    """Relative difference in decode rate (steps/s) for batches with identical membership and
    identical generated length, i.e. the same work: pure runtime variability."""
    def by_members(o):
        groups = {}
        for iid, v in o.items():
            if v.get("record"):
                groups.setdefault(v["batch_key"], []).append(iid)
        return {frozenset(m): o[m[0]] for m in groups.values()}
    ga, gb = by_members(oa), by_members(ob)
    diffs = []
    for members, va in ga.items():
        vb = gb.get(members)
        if vb and va["steps"] and vb["steps"] and va["steps"] == vb["steps"]:
            ra, rb = va["steps"] / va["batch_wall"], vb["steps"] / vb["batch_wall"]
            diffs.append((rb - ra) / ra)
    return {"same_work_batches": len(diffs),
            "rel_rate_diff": [round(d, 4) for d in diffs],
            "max_abs_rel_rate_diff": round(max(abs(d) for d in diffs), 4) if diffs else None}


def analyse(run_a, run_b, allow_code_change=False):
    A, B = load_run(run_a), load_run(run_b)
    sa, sb = A["spec"], B["spec"]
    if sa["generation"]["do_sample"] != sb["generation"]["do_sample"]:
        raise RepeatError("one run samples and the other is greedy")
    kind, diff = classify(sa, sb, allow_code_change)
    m = min(sa["generation"]["max_new_tokens"], sb["generation"]["max_new_tokens"])
    oa, ob = item_outcomes(A), item_outcomes(B)
    rows = compare_items(oa, ob, m, sa["generation"]["max_new_tokens"] != sb["generation"]["max_new_tokens"])
    comp = [r for r in rows if r["comparable"]]
    clean = [r for r in comp if r["nominal_batch"]]
    divs = sorted(r["first_divergence"] for r in comp if r.get("first_divergence") is not None)
    mismatches = [r["item_id"] for r in comp if r.get("token_identical") is False
                  or (r.get("token_identical") is None and r.get("text_identical") is False)]
    exact = None
    if clean and all(r.get("token_identical") is not None for r in clean):
        exact = all(r["token_identical"] for r in clean)
    return {
        "format": "ultron-repeat-1",
        "a": {"run": run_a, "config_hash": A["config_hash"], "batch_size": sa["execution"]["batch_size"],
              "max_new_tokens": sa["generation"]["max_new_tokens"], "evaluated": A["scores"] is not None},
        "b": {"run": run_b, "config_hash": B["config_hash"], "batch_size": sb["execution"]["batch_size"],
              "max_new_tokens": sb["generation"]["max_new_tokens"], "evaluated": B["scores"] is not None},
        "kind": kind, "spec_differences": diff, "sampled": sa["generation"]["do_sample"],
        "common_token_budget": m,
        "items": {"total": len(rows), "comparable": len(comp), "nominal_batch": len(clean),
                  "rebatched": [r["item_id"] for r in comp if not r["nominal_batch"]],
                  "not_comparable": {r["item_id"]: r["reason"] for r in rows if not r["comparable"]},
                  "censored": [r["item_id"] for r in comp if r.get("censored")]},
        "agreement": {"token_identical": _rate(comp, "token_identical"),
                      "text_identical": _rate(comp, "text_identical"),
                      "parsed_answer": _rate(comp, "answer_agree"),
                      "correctness": _rate(comp, "correctness_agree")},
        "first_divergence_tokens": divs,
        "first_divergence_median": statistics.median(divs) if divs else None,
        "exact_repeat": exact,
        "token_mismatches": mismatches,
        "answer_disagreements": [r["item_id"] for r in comp if r.get("answer_agree") is False],
        "correctness_disagreements": [r["item_id"] for r in comp if r.get("correctness_agree") is False],
        "runtime": {"a": runtime(oa), "b": runtime(ob), "paired": paired_timing(oa, ob)},
        "per_item": rows,
        "note": "Small-n development comparison: rates carry Wilson 95% intervals; agreement here "
                "is evidence about this configuration on these items, not a general guarantee.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ultron_eval.repeat", description=__doc__.split("\n")[0])
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--out")
    ap.add_argument("--allow-code-change", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep = analyse(a.run_a, a.run_b, a.allow_code_change)
    except RepeatError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(rep, indent=2, sort_keys=True)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text + "\n")
    g = rep["agreement"]
    print(f"{rep['kind']}: tokens {g['token_identical']['agree']}/{g['token_identical']['n']}, "
          f"text {g['text_identical']['agree']}/{g['text_identical']['n']}, "
          f"answers {g['parsed_answer']['agree']}/{g['parsed_answer']['n']}, "
          f"correctness {g['correctness']['agree']}/{g['correctness']['n']}; "
          f"exact_repeat={rep['exact_repeat']} rebatched={len(rep['items']['rebatched'])} "
          f"censored={len(rep['items']['censored'])} not_comparable={len(rep['items']['not_comparable'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
