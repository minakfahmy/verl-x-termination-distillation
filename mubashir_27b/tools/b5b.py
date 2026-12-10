"""B5B full baseline: frozen-protocol plan, per-shard runner arguments, tokenizer pre-flight and the
post-evaluation analysis. The protocol (configs/b5b/protocol.json) is the single source of truth.

    python3 -B tools/b5b.py plan --suite SUITE [--out PLAN.json]
    python3 -B tools/b5b.py runargs RUN SHARD --suite SUITE --runs-root DIR
    python3 -B tools/b5b.py get KEY                                       (e.g. runs.t.time_limit)
    python3 -B tools/b5b.py preflight --suite SUITE --out FILE          (needs transformers; CPU)
    python3 -B tools/b5b.py analyze --runs-root DIR --suite SUITE --out DIR [--sacct SACCT.json]

plan      Integrity and feasibility check, before any GPU work, WITHOUT reading gold content:
          suite manifest + per-file hashes (gold files byte-hashed only), item counts per level,
          structural duplicates within the split and against dev, duplicate prompts, the generation
          code hash, each run's frozen spec/config hash, shard sizes, worst-case time per shard
          against its budget, and the summed time limits against the GPU-hour ceiling.
runargs   The runner argument vector of one shard, one argument per line (read by the sbatch).
preflight Real tokenizer + chat template: prompt-token counts of every planned prompt per run.
analyze   Reads the evaluated runs (eval/scores.jsonl, quality.json, perf.json), the raw records and
          sessions; never re-scores. Status taxonomy, capability tables, paired t-vs-n analysis,
          truncation and failure analysis, nv consistency and batch-composition agreement.
Stdlib only except preflight.
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ultron_eval import stats                                                    # noqa: E402
from ultron_eval.common import canonical_json, sha256_hex                         # noqa: E402
from ultron_eval.compare import compare                                           # noqa: E402
from ultron_eval.provenance import EVALUATOR_CODE, GENERATION_CODE, code_sha256   # noqa: E402
from ultron_eval.runner import all_records, build_spec, config_hash               # noqa: E402
from ultron_eval.scorers import extract                                           # noqa: E402
from ultron_eval.store import StoreError, item_states                             # noqa: E402
from ultron_eval.suite import Suite, item_sha256                                  # noqa: E402
from ultron_eval.tasks import TASKS                                               # noqa: E402

# B5C reuses this tool with its own protocol: ULTRON_PROTOCOL=configs/b5c/protocol.json.
PROTOCOL = os.path.join(REPO, os.environ.get("ULTRON_PROTOCOL") or os.path.join("configs", "b5b", "protocol.json"))
PRIMARY = ("n", "t")


class B5BError(Exception):
    pass


def _json(path):
    with open(path if os.path.isabs(path) else os.path.join(REPO, path)) as f:
        return json.load(f)


def load_protocol(path=PROTOCOL):
    return _json(path)


def hms_to_s(t):
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def run_inputs(proto, name):
    r = proto["runs"][name]
    return _json(proto["model_config"]), _json(r["gen"]), r


def spec_for(proto, suite, name):
    model, gen, r = run_inputs(proto, name)
    return build_spec(suite, model, gen, proto["suite"]["split"], r["tasks"], r["variants"],
                      r["batch_size"], r["shards"], proto["approval"], r.get("limit_per_task"))


def shard_items(items, shards, shard):
    return [it for n, it in enumerate(items) if n % shards == shard]


# ---------------------------------------------------------------- plan

def integrity(suite, split):
    """Checks that need no gold content. Returns (facts, problems)."""
    problems, facts = [], {}
    for e in suite.manifest["files"]:                       # byte hashes (gold is never parsed)
        with open(os.path.join(suite.root, e["path"]), "rb") as f:
            if sha256_hex(f.read()) != e["sha256"]:
                problems.append(f"hash mismatch: {e['path']}")
    facts["files_hashed"] = len(suite.manifest["files"])
    items = suite.items(split)                              # validates every item, render == prompt
    other = suite.items("dev" if split == "test" else "test")
    canon = [i for i in items if i["variant"] == 0]
    per = suite.manifest["config"]["tasks"]
    counts = {}
    for t in suite.tasks:
        lv = {}
        for i in canon:
            if i["task"] == t:
                lv[i["level"]] = lv.get(i["level"], 0) + 1
        want = per[t]["per_level"][split]
        counts[t] = lv
        if sorted(lv) != list(range(len(per[t]["levels"]))) or set(lv.values()) != {want}:  # every level full
            problems.append(f"{t}: per-level counts {lv} != {want} for each of {len(per[t]['levels'])} levels")
    facts["canonical_per_task_level"] = counts
    facts["items"], facts["canonical"] = len(items), len(canon)

    def key(i):
        return sha256_hex(canonical_json([i["task"], TASKS[i["task"]].structure_key(i["problem"])]))
    keys = {}
    for i in canon:
        keys.setdefault(key(i), []).append(i["item_id"])
    dups = [v for v in keys.values() if len(v) > 1]
    cross = sorted({key(i) for i in other if i["variant"] == 0} & set(keys))
    prompts = {}
    for i in items + other:
        # the model's input is the prompt plus any native tool list (B5C)
        prompts.setdefault(sha256_hex(canonical_json([i["prompt"], i.get("tools")])), []).append(i["item_id"])
    pdups = [v for v in prompts.values() if len(v) > 1]
    groups = {}
    for i in items:
        groups.setdefault(i["group_id"], []).append(i)
    facts.update(structural_duplicates_within=len(dups), structural_overlap_with_other_split=len(cross),
                 duplicate_prompts=len(pdups), variant_groups=sum(1 for v in groups.values() if len(v) > 1))
    if dups:
        problems.append(f"{len(dups)} structural duplicates within {split}, e.g. {dups[0]}")
    if cross:
        problems.append(f"{len(cross)} {split} items share structure with the other split")
    if pdups:
        problems.append(f"{len(pdups)} duplicate prompts, e.g. {pdups[0]}")
    return facts, problems


def plan(suite_dir, proto=None):
    proto = proto or load_protocol()
    suite = Suite(suite_dir, expected_sha256=proto["suite"]["sha256"])
    facts, problems = integrity(suite, proto["suite"]["split"])
    gen_code = code_sha256(GENERATION_CODE)
    if gen_code != proto["generation_code_sha256"]:
        problems.append(f"generation code {gen_code} != frozen {proto['generation_code_sha256']}")
    ev_code = code_sha256(EVALUATOR_CODE)
    if ev_code != proto["evaluator_code_sha256"]:
        problems.append(f"evaluator code {ev_code} != frozen {proto['evaluator_code_sha256']}")
    ex = proto["execution"]
    runs, primary_limit_s = {}, 0
    for name, r in proto["runs"].items():
        spec, items = spec_for(proto, suite, name)
        if len(items) != r["expected_items"]:
            problems.append(f"{name}: {len(items)} items, protocol expects {r['expected_items']}")
        if r["batch_size"] >= 8:
            problems.append(f"{name}: batch size {r['batch_size']} is forbidden")
        shards = []
        for s in range(r["shards"]):
            mine = shard_items(items, r["shards"], s)
            units = math.ceil(len(mine) / r["batch_size"]) if r["unit"] == "batch" else len(mine)
            worst = units * r["worst_case_unit_s"]
            shards.append({"shard": s, "items": len(mine), "batches": math.ceil(len(mine) / r["batch_size"]),
                           "worst_case_s": worst})
            if worst > r["runner_budget_s"] and not r.get("capped"):
                problems.append(f"{name}/{s}: worst case {worst}s > runner budget {r['runner_budget_s']}s")
        need = ex["setup_allowance_s"] + r["runner_budget_s"] + r["grace_s"]
        if need > hms_to_s(r["time_limit"]):
            problems.append(f"{name}: setup + budget + grace = {need}s > time limit {r['time_limit']}")
        limit_h = r["shards"] * hms_to_s(r["time_limit"]) / 3600
        if name in proto.get("budgeted_runs", PRIMARY):
            primary_limit_s += r["shards"] * hms_to_s(r["time_limit"])
        runs[name] = {"config_hash": config_hash(spec), "n_items": len(items),
                      "item_set_sha256": spec["suite"]["item_set_sha256"],
                      "canonical": sum(1 for i in items if i["variant"] == 0),
                      "shards": shards, "time_limit_gpu_h": round(limit_h, 3),
                      "generation": spec["generation"], "batch_size": r["batch_size"]}
    if primary_limit_s / 3600 > ex["budget_gpu_hours"]:
        problems.append(f"primary time limits {primary_limit_s / 3600:.2f} GPU-h exceed the budget")
    # pairing: B5B default {"t": ["n"]} requires identical sets; B5C's t is a subset of the n runs
    for b, sources in proto.get("pairing", {"t": ["n"]}).items():
        b_ids = set(i["item_id"] for i in spec_for(proto, suite, b)[1])
        a_ids = set().union(*(set(i["item_id"] for i in spec_for(proto, suite, a)[1]) for a in sources))
        if not (b_ids <= a_ids if "pairing" in proto else b_ids == a_ids):
            problems.append(f"{b} is not covered by {sources} (pairing impossible)")
    return {"format": "ultron-b5b-plan-1", "protocol_sha256": _file_sha(PROTOCOL),
            "suite_sha256": suite.sha256, "generation_code_sha256": gen_code,
            "integrity": facts, "runs": runs,
            "primary_time_limit_gpu_h": round(primary_limit_s / 3600, 3),
            "budget_gpu_hours": ex["budget_gpu_hours"], "problems": problems, "ok": not problems}


def _file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def runargs(proto, name, shard, suite_dir, runs_root, dry_model=None, dry_split=None):
    """dry_model / dry_split exist only for the CPU dry run (fake backend on dev)."""
    r = proto["runs"][name]
    if not 0 <= shard < r["shards"]:
        raise B5BError(f"shard {shard} out of range for run {name}")
    args = ["--suite", suite_dir, "--model", dry_model or proto["model_config"], "--gen", r["gen"],
            "--split", dry_split or proto["suite"]["split"], "--batch-size", str(r["batch_size"]),
            "--shards", str(r["shards"]), "--shard", str(shard),
            "--max-attempts", str(proto["execution"]["max_attempts"]),
            "--approve-heldout", proto["approval"], "--out", os.path.join(runs_root, name)]
    if not r["variants"]:
        args.append("--no-variants")
    if r.get("limit_per_task"):
        args += ["--limit-per-task", str(r["limit_per_task"])]
    if r["tasks"]:
        args += ["--tasks"] + list(r["tasks"])
    return args


# ---------------------------------------------------------------- preflight (tokenizer only)

def preflight(suite_dir, proto=None):
    from ultron_eval.backends.hf import ChatFormatter, resolve_path, validate_model_cfg
    from ultron_eval.backends.hf_torch import TorchRuntime
    proto = proto or load_protocol()
    suite = Suite(suite_dir, expected_sha256=proto["suite"]["sha256"])
    model = validate_model_cfg(_json(proto["model_config"]))
    tok = TorchRuntime().load_tokenizer(resolve_path(model["path"]))
    out = {}
    for name in proto["runs"]:
        _, gen, r = run_inputs(proto, name)
        fmt = ChatFormatter(tok, model, gen)
        _, items = spec_for(proto, suite, name)
        lens = sorted(len(fmt.format(i["prompt"], i.get("tools")).ids) for i in items)
        budget = model["max_context_tokens"] - gen["max_new_tokens"]
        out[name] = {"n": len(lens), "min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1],
                     "prompt_budget": budget, "over_budget": sum(1 for x in lens if x > budget),
                     "over_memgate_768": sum(1 for x in lens if x > 768)}
    return out


# ---------------------------------------------------------------- analysis

def status_of(score_rec):
    c, fr = score_rec["category"], score_rec["finish_reason"]
    if c == "missing":
        return "SKIPPED"
    if c in ("timeout", "error"):
        return "FAILED"
    return "TRUNCATED" if fr == "length" else "COMPLETED"


def _load_eval(run_dir):
    base = os.path.join(run_dir, "eval")
    with open(os.path.join(base, "quality.json")) as f:
        q = json.load(f)
    with open(os.path.join(base, "perf.json")) as f:
        perf = json.load(f)
    with open(os.path.join(base, "scores.jsonl")) as f:
        scores = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(run_dir, "run.json")) as f:
        run = json.load(f)
    return q, perf, scores, run


def _terminals(run_dir, plan_sha):
    """Terminal record per item (records whose item hash is not the planned one are ignored, as in
    the evaluator) and the number of attempt records per item."""
    recs, torn = all_records(run_dir)
    states = item_states(recs, plan_sha)
    attempts = {}
    for r in recs:
        attempts[r["item_id"]] = attempts.get(r["item_id"], 0) + 1
    return {iid: st["terminal"] for iid, st in states.items() if st["terminal"]}, attempts, torn


def _tok_summary(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return {"n": len(xs), "mean": round(statistics.mean(xs), 1), "median": xs[len(xs) // 2],
            "p90": xs[min(len(xs) - 1, int(0.9 * len(xs)))], "max": xs[-1]}


def _answer_key(response):
    ans, st = extract.strict_answer(response or "")
    return None if st != extract.OK else " ".join(ans.split())


def _wrong_diagnostics(recs):
    wrong = [r for r in recs if r["category"] == "wrong_answer"]
    out = {"n_wrong_parsed": len(wrong)}
    if wrong and "partial" in wrong[0]["diagnostics"]:
        out["partial_mean"] = round(stats.mean([r["diagnostics"]["partial"] for r in wrong]), 4)
        out["constraints_ok_mean"] = round(stats.mean([r["diagnostics"]["constraints_ok"] for r in wrong]), 4)
        out["violates_some_constraint"] = sum(1 for r in wrong if r["diagnostics"]["constraints_ok"] < 1.0)
    if wrong and "first_failure" in wrong[0]["diagnostics"]:
        out["illegal_action"] = sum(1 for r in wrong if r["diagnostics"]["first_failure"] is not None)
        out["legal_but_goal_not_reached"] = sum(1 for r in wrong if r["diagnostics"]["first_failure"] is None)
        out["stale_replay"] = sum(1 for r in wrong if r["diagnostics"].get("stale_replay"))
    return out


def run_tables(run_dir, plan_sha):
    q, perf, scores, run = _load_eval(run_dir)
    if config_hash(run["spec"]) != run["config_hash"] or q["provenance"]["config_hash"] != run["config_hash"]:
        raise B5BError(f"{run_dir}: evaluation does not belong to this run.json")
    terms, attempts, torn = _terminals(run_dir, plan_sha)
    dup = [iid for iid, n in attempts.items() if n > 1]
    canon = [r for r in scores if r["variant"] == 0]
    out = {"config_hash": run["config_hash"], "status": q["status"], "caveats": q["caveats"],
           "evaluator_code_sha256": q["provenance"]["evaluator"]["code_sha256"],
           "completeness": q["completeness"], "torn_files": torn, "items_with_multiple_attempts": dup,
           "status_counts": {}, "tasks": {}, "families": q["families"], "consistency": q["consistency"]}
    for r in scores:
        s = status_of(r)
        out["status_counts"][s] = out["status_counts"].get(s, 0) + 1
    for t, b in q["tasks"].items():
        recs = [r for r in canon if r["task"] == t]
        trunc = [r for r in recs if r["finish_reason"] == "length"]
        toks = [terms[r["item_id"]]["n_output_tokens"] for r in recs if r["item_id"] in terms]
        levels = {}
        for lv in sorted({r["level"] for r in recs}):
            sub = [r for r in recs if r["level"] == lv]
            k = sum(1 for r in sub if r["category"] == "correct")
            levels[str(lv)] = {"n": len(sub), "correct": k, "accuracy": k / len(sub),
                               "ci95": stats.wilson(k, len(sub)),
                               "truncated": sum(1 for r in sub if r["finish_reason"] == "length"),
                               "invalid": sum(1 for r in sub if r["category"].startswith("invalid")),
                               "tokens": _tok_summary([terms[r["item_id"]]["n_output_tokens"]
                                                       for r in sub if r["item_id"] in terms])}
        k_sens = sum(1 for r in recs if r["category"] == "correct" and r["finish_reason"] != "length")
        out["tasks"][t] = {
            "family": b["family"], "subcapability": b["subcapability"], "n": b["n"],
            "correct": b["accuracy"]["k"], "accuracy": b["accuracy"]["rate"], "ci95": b["accuracy"]["ci95"],
            "lenient_accuracy": b["lenient_accuracy"]["rate"],
            "invalid_output_rate": b["invalid_output_rate"]["rate"],
            "truncation_rate": b["truncation_rate"]["rate"], "timeout_rate": b["timeout_rate"]["rate"],
            "error_rate": b["error_rate"]["rate"], "missing_rate": b["missing_rate"]["rate"],
            "failure_breakdown": b["failure_breakdown"], "diagnostics": b["diagnostics"],
            "truncation": {"truncated": len(trunc),
                           "truncated_correct": sum(1 for r in trunc if r["category"] == "correct"),
                           "truncated_by_category": _count(r["category"] for r in trunc),
                           "accuracy_if_truncation_fails": k_sens / len(recs) if recs else None},
            "wrong_answer_diagnostics": _wrong_diagnostics(recs),
            "output_tokens": _tok_summary(toks), "by_level": levels}
    sess = q["provenance"]["sessions"]
    out["sessions"] = [{k: s.get(k) for k in ("session", "shard", "host", "slurm_job", "start", "end",
                                              "status", "generated")} for s in sess]
    out["perf"] = {k: perf.get(k) for k in ("generation_wall_s", "output_tokens", "output_tokens_per_s",
                                            "batches", "batch_sizes", "prompt_tokens", "batch_wall_s")}
    out["perf"]["sessions"] = perf.get("sessions")
    peaks = [s.get("peak_reserved_bytes") for s in perf.get("sessions", []) if s.get("peak_reserved_bytes")]
    out["perf"]["peak_reserved_gib_max"] = round(max(peaks) / 2 ** 30, 3) if peaks else None
    out["_scores"], out["_terms"] = canon, terms
    out["_all_scores"] = scores
    return out


def _count(xs):
    d = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def paired_levels(sn, st):
    """Per task and level: both correct / only n / only t / neither."""
    out = {}
    for iid, a in sorted(sn.items()):
        b = st[iid]
        key = f"{a['task']}|{a['level']}"
        cell = out.setdefault(key, {"both": 0, "n_only": 0, "t_only": 0, "neither": 0})
        x, y = a["score"] == 1.0, b["score"] == 1.0
        cell["both" if x and y else "n_only" if x else "t_only" if y else "neither"] += 1
    return out


def batch_composition(n_tab, nv_tab):
    """n vs nv on their shared canonical items (same config, different batch neighbours)."""
    sn = {r["item_id"]: r for r in n_tab["_scores"]}
    sv = {r["item_id"]: r for r in nv_tab["_all_scores"] if r["variant"] == 0}
    ids = sorted(set(sn) & set(sv))
    tn, tv = n_tab["_terms"], nv_tab["_terms"]
    both = [i for i in ids if i in tn and i in tv]
    same_resp = sum(1 for i in both if tn[i]["response"] == tv[i]["response"])
    same_ans = sum(1 for i in both if _answer_key(tn[i]["response"]) == _answer_key(tv[i]["response"]))
    same_corr = sum(1 for i in ids if sn[i]["score"] == sv[i]["score"])
    only_n = sum(1 for i in ids if sn[i]["score"] > sv[i]["score"])
    only_v = sum(1 for i in ids if sv[i]["score"] > sn[i]["score"])
    return {"shared_items": len(ids), "both_terminal": len(both),
            "identical_response": same_resp, "identical_strict_answer": same_ans,
            "same_correctness": same_corr, "same_correctness_ci95": stats.wilson(same_corr, len(ids)),
            "n_only_correct": only_n, "nv_only_correct": only_v,
            "mcnemar_p": stats.mcnemar_exact(only_n, only_v),
            "accuracy_n": stats.mean([sn[i]["score"] for i in ids]) if ids else None,
            "accuracy_nv": stats.mean([sv[i]["score"] for i in ids]) if ids else None}


def complete_group_consistency(nv_tab):
    out = {}
    scores = nv_tab["_all_scores"]
    for task in sorted({r["task"] for r in scores}):
        groups = {}
        for r in scores:
            if r["task"] == task:
                groups.setdefault(r["group_id"], []).append(r)
        full = [g for g in groups.values() if len(g) > 1 and all(status_of(r) in ("COMPLETED", "TRUNCATED") for r in g)]
        allc = sum(1 for g in full if all(r["score"] == 1.0 for r in g))
        cons = sum(1 for g in full if len({r["score"] for r in g}) == 1)
        out[task] = {"groups_total": len(groups), "complete_groups": len(full),
                     "all_renderings_correct": allc, "all_renderings_correct_ci95": stats.wilson(allc, len(full)),
                     "consistent_correctness": cons, "consistent_correctness_ci95": stats.wilson(cons, len(full)),
                     "canonical_accuracy": stats.mean([r["score"] for g in full for r in g if r["variant"] == 0]),
                     "variant_accuracy": stats.mean([r["score"] for g in full for r in g if r["variant"] > 0])}
    return out


def thinking_split(t_tab):
    """Arm T: characters inside <think> vs after it, and where truncation happened."""
    inside, closed_trunc, unclosed = [], 0, 0
    for iid, rec in t_tab["_terms"].items():
        txt = rec["response"] or ""
        if "</think>" in txt:
            head, tail = txt.rsplit("</think>", 1)
            inside.append(len(head) / max(1, len(txt)))
            if rec["finish_reason"] == "length":
                closed_trunc += 1
        elif rec["finish_reason"] == "length":
            unclosed += 1
    return {"thinking_char_share": _tok_summary([round(x, 4) for x in inside]),
            "truncated_inside_thinking": unclosed, "truncated_after_thinking": closed_trunc}


def analyze(runs_root, suite_dir, sacct=None, proto=None, bootstrap=10000):
    proto = proto or load_protocol()
    suite = Suite(suite_dir, expected_sha256=proto["suite"]["sha256"])
    expected, plans = {}, {}
    for name in proto["runs"]:
        spec, items = spec_for(proto, suite, name)
        expected[name], plans[name] = config_hash(spec), {i["item_id"]: item_sha256(i) for i in items}
    tabs, problems = {}, []
    for name in proto["runs"]:
        d = os.path.join(runs_root, name)
        if not os.path.exists(os.path.join(d, "eval", "quality.json")):
            if name in PRIMARY:
                problems.append(f"primary run {name} has no evaluation")
            continue
        try:
            tabs[name] = run_tables(d, plans[name])
        except StoreError as e:     # e.g. two terminal records for one item: never silently merged
            problems.append(f"{name}: {e}")
            continue
        ev = tabs[name]["evaluator_code_sha256"]
        if ev != proto["evaluator_code_sha256"]:
            problems.append(f"{name}: scored by evaluator code {ev}, frozen {proto['evaluator_code_sha256']}")
        if tabs[name]["config_hash"] != expected[name]:
            problems.append(f"{name}: config hash {tabs[name]['config_hash']} != frozen protocol {expected[name]}")
        if tabs[name]["items_with_multiple_attempts"]:
            problems.append(f"{name}: {len(tabs[name]['items_with_multiple_attempts'])} items have more than one attempt record")
    out = {"format": "ultron-b5b-analysis-1", "protocol_sha256": _file_sha(PROTOCOL),
           "expected_config_hashes": expected, "problems": problems, "runs": {}}
    if all(n in tabs for n in PRIMARY):
        cmp_ = compare(os.path.join(runs_root, "n"), os.path.join(runs_root, "t"),
                       allow_incomplete=True, b=bootstrap)
        sn = {r["item_id"]: r for r in tabs["n"]["_scores"]}
        st = {r["item_id"]: r for r in tabs["t"]["_scores"]}
        out["paired_t_vs_n"] = {"tasks": cmp_["tasks"], "families": cmp_["families"],
                                "differences": cmp_["differences"], "by_level": paired_levels(sn, st)}
        out["thinking"] = thinking_split(tabs["t"])
    if "n" in tabs and "nv" in tabs:
        out["batch_composition_n_vs_nv"] = batch_composition(tabs["n"], tabs["nv"])
        out["consistency_nv"] = complete_group_consistency(tabs["nv"])
    for name, tab in tabs.items():
        out["runs"][name] = {k: v for k, v in tab.items() if not k.startswith("_")}
    if sacct is not None:
        out["gpu_accounting"] = sacct
    return out


def _p(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def _ci(c):
    return "—" if not c else f"{100 * c[0]:.1f}–{100 * c[1]:.1f}"


def render(a):
    L = ["# B5B analysis (generated by tools/b5b.py analyze)", ""]
    if a["problems"]:
        L += ["**Problems:** " + "; ".join(a["problems"]), ""]
    for name, r in a["runs"].items():
        L += [f"## Run `{name}`: {r['status']} · config `{r['config_hash'][:12]}`", "",
              "Status counts: " + ", ".join(f"{k} {v}" for k, v in sorted(r["status_counts"].items())), "",
              "| Task | n | Correct | Accuracy | 95% CI | Invalid | Truncated | Acc. if trunc.=fail | Mean tokens |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t, b in r["tasks"].items():
            tok = (b["output_tokens"] or {}).get("mean")
            L.append(f"| {t} | {b['n']} | {b['correct']} | {_p(b['accuracy'])} | {_ci(b['ci95'])} | "
                     f"{_p(b['invalid_output_rate'])} | {_p(b['truncation_rate'])} | "
                     f"{_p(b['truncation']['accuracy_if_truncation_fails'])} | {tok} |")
        L += ["", "| Family | n | Macro accuracy | 95% CI (bootstrap) |", "|---|---|---|---|"]
        for f, b in r["families"].items():
            L.append(f"| {f} | {b['n']} | {_p(b['macro_accuracy'])} | {_ci(b['ci95_bootstrap'])} |")
        L += ["", "By level (correct/n, truncated):", ""]
        for t, b in r["tasks"].items():
            L.append(f"- {t}: " + "; ".join(f"L{lv} {c['correct']}/{c['n']} (tr {c['truncated']})"
                                            for lv, c in b["by_level"].items()))
        L.append("")
    if "paired_t_vs_n" in a:
        L += ["## Paired: t (thinking) vs n (non-thinking), identical items", "",
              "| Task | n | Acc n | Acc t | Δ (t−n) | 95% CI | n-only | t-only | McNemar p (Holm) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t, c in a["paired_t_vs_n"]["tasks"].items():
            d = c["delta_ci95"]
            L.append(f"| {t} | {c['n']} | {_p(c['accuracy_a'])} | {_p(c['accuracy_b'])} | "
                     f"{100 * c['delta']:+.1f} pp | {'—' if not d else f'{100 * d[0]:+.1f} to {100 * d[1]:+.1f}'} | "
                     f"{c['a_only_correct']} | {c['b_only_correct']} | {c['mcnemar_p_holm']:.3g} |")
        L += ["", f"Thinking: {a['thinking']}", ""]
    if "batch_composition_n_vs_nv" in a:
        L += ["## n vs nv (batch composition)", "", json.dumps(a["batch_composition_n_vs_nv"]), "",
              "## Consistency (nv, complete groups)", "", json.dumps(a["consistency_nv"]), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="b5b")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--suite", required=True)
    p.add_argument("--out")
    r = sub.add_parser("runargs")
    r.add_argument("run")
    r.add_argument("shard", type=int)
    r.add_argument("--suite", required=True)
    r.add_argument("--runs-root", required=True)
    r.add_argument("--dry-model", help="CPU dry run only: fake model config")
    r.add_argument("--dry-split", choices=("dev",), help="CPU dry run only")
    f = sub.add_parser("preflight")
    f.add_argument("--suite", required=True)
    f.add_argument("--out", required=True)
    g = sub.add_parser("get", help="print one protocol value, e.g. runs.n.time_limit")
    g.add_argument("key")
    z = sub.add_parser("analyze")
    z.add_argument("--runs-root", required=True)
    z.add_argument("--suite", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--sacct")
    a = ap.parse_args(argv)
    proto = load_protocol()
    if a.cmd == "plan":
        res = plan(a.suite, proto)
        text = json.dumps(res, indent=2, sort_keys=True)
        if a.out:
            with open(a.out, "x") as fh:
                fh.write(text + "\n")
        print(text)
        return 0 if res["ok"] else 1
    if a.cmd == "get":
        v = proto
        for k in a.key.split("."):
            if not isinstance(v, dict) or k not in v:
                print(f"error: no protocol key {a.key}", file=sys.stderr)
                return 2
            v = v[k]
        print(v if isinstance(v, (str, int)) else json.dumps(v))
        return 0
    if a.cmd == "runargs":
        try:
            print("\n".join(runargs(proto, a.run, a.shard, a.suite, a.runs_root, a.dry_model, a.dry_split)))
        except (B5BError, KeyError) as e:     # unknown run name or shard
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "preflight":
        res = preflight(a.suite, proto)
        with open(a.out, "x") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if all(v["over_budget"] == 0 for v in res.values()) else 1
    sacct = _json(os.path.abspath(a.sacct)) if a.sacct else None
    res = analyze(a.runs_root, a.suite, sacct, proto)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "b5b-analysis.json"), "w") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)
    with open(os.path.join(a.out, "b5b-analysis.md"), "w") as fh:
        fh.write(render(res))
    print(render(res))
    return 0 if not res["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
