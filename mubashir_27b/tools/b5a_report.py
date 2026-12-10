"""B5A experiment manifest (written before any GPU work) and result summary (written after).

    python3 -B tools/b5a_report.py init OUT_DIR --sbatch FILE --config FILE ... --ref NAME=RUN_DIR ...
    python3 -B tools/b5a_report.py finish OUT_DIR

init   records the pre-registered plan: code commit, file hashes of the job script and configs,
       the B4 reference runs (config hashes), the memory-gate parameters and the acceptance
       criteria below. It refuses to overwrite: the plan is frozen before results exist.
finish reads only what the job produced (steps.txt, gate-*.json, repeat-*.json, run records)
       and evaluates every criterion as PASS / FAIL / INFORMATIVE / NOT_RUN. It never edits a
       run, never re-scores, and never reads gold.
Stdlib only (runs under /usr/bin/python3 on Turing).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultron_eval.provenance import GENERATION_CODE, code_sha256, git_state, host_info, now_iso  # noqa: E402
from ultron_eval.store import read_records                                                   # noqa: E402

FORMAT = "ultron-b5a-1"
GATE = {"batch_ladder": [8, 4], "new_tokens": 4096, "min_padded_len": 768,
        "margin_gib": 1.0, "nontorch_gib": 0.5}
B4_GENERATION_CODE_SHA256 = "41b804c7b145a741298bfb5abb9a9ed5fa5477be3b5da69739dc05a0bbb286a7"

# Pre-registered. "exact" criteria test a determinism hypothesis: one counter-example falsifies
# it, so the threshold is all-or-nothing by construction, not a tuning choice. Rates measured on
# n <= 8 items are INFORMATIVE: a Wilson 95% lower bound at 8/8 is 0.68, which certifies nothing.
CRITERIA = {
    "C1_model_load": "every GPU step loaded the verified model (32/32 SHA-256; no backend_init_failed)",
    "C2_memory": "forced worst case (bs x 4096 new tokens, prompts padded to 768) passes the memory "
                 "gate at the production batch size, and no run records CUDA_OOM",
    "C3_repeat_within_job": "production bs, two fresh processes, same job: all items token-identical",
    "C4_repeat_cross_job_bs1": "arm N bs=1 vs B4 n-bs1 (other job): token-identical on the common "
                               "2048-token budget for all items",
    "C5_repeat_cross_job_sampled": "arm T (seeded sampling, bs=1) vs B4 t-bs1: all items token-identical",
    "C6_batch_size_consistency": "bs=1 vs production bs: parsed-answer and correctness agreement "
                                 "(INFORMATIVE, Wilson 95% CI; disagreements listed for inspection)",
    "C7_truncation": "length-capped outputs at 4096 are counted and scored as such (INFORMATIVE)",
    "C8_throughput": "decode rate of identical work varies <= 10% between repeats (else timing "
                     "projections are unreliable); aggregate tok/s reported",
    "C9_provenance": "every run has a frozen spec, the B4 generation-code hash, host and code commit",
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init(out_dir, sbatch, configs, refs):
    path = os.path.join(out_dir, "experiment.json")
    ref_info = {}
    for spec in refs:
        name, run = spec.split("=", 1)
        with open(os.path.join(run, "run.json")) as f:
            ref_info[name] = {"run": run, "config_hash": json.load(f)["config_hash"]}
    plan = {
        "format": FORMAT, "milestone": "Stage 1 B5A: inference repeatability + GPU memory validation",
        "created": now_iso(), "host": host_info(), "code": git_state(),
        "generation_code_sha256": code_sha256(GENERATION_CODE),
        "files": {p: _sha256(p) for p in [sbatch] + list(configs)},
        "references": ref_info, "gate": GATE, "criteria": CRITERIA,
        "data_policy": "dev split only, canonical items, no held-out items, no gold read at generation",
    }
    with open(path, "x") as f:
        json.dump(plan, f, indent=2, sort_keys=True)
    return plan


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _steps(out_dir):
    steps = {}
    try:
        with open(os.path.join(out_dir, "steps.txt")) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    steps[parts[0]] = parts[1]
    except OSError:
        pass
    return steps


def _runs(out_dir):
    return sorted(d for d in os.listdir(out_dir)
                  if os.path.isfile(os.path.join(out_dir, d, "run.json")))


def _run_facts(run_dir):
    with open(os.path.join(run_dir, "run.json")) as f:
        stored = json.load(f)
    recs, oom, ends, starts = [], 0, [], []
    gdir = os.path.join(run_dir, "generations")
    for name in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
        recs += read_records(os.path.join(gdir, name))[0]
    for r in recs:
        if r["status"] == "error" and "CUDA_OOM" in (r.get("error") or ""):
            oom += 1
    with open(os.path.join(run_dir, "sessions.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            (starts if e["event"] == "start" else ends).append(e)
    terminal = [r for r in recs if r["status"] != "error"]
    return {"config_hash": stored["config_hash"],
            "generation_code_sha256": stored["spec"]["code"]["generation_code_sha256"],
            "batch_size": stored["spec"]["execution"]["batch_size"],
            "max_new_tokens": stored["spec"]["generation"]["max_new_tokens"],
            "records": len(recs), "terminal": len(terminal), "oom_records": oom,
            "length_capped": sorted(r["item_id"] for r in terminal if r["finish_reason"] == "length"),
            "statuses": [e.get("status") for e in ends],
            # the runner writes hardware=None only when backend construction (load) failed
            "model_loads": sum(1 for e in starts if e.get("hardware") is not None),
            "load_seconds": [((e.get("backend") or {}).get("load") or {}).get("seconds") for e in starts],
            "init_failed": any(e.get("status") == "backend_init_failed" for e in ends),
            "hosts": sorted({(e.get("host") or {}).get("hostname") for e in starts} - {None}),
            "commits": sorted({(e.get("git") or {}).get("commit") for e in starts} - {None})}


def _repeat_verdict(rep, what):
    if rep is None:
        return {"verdict": "NOT_RUN"}
    tok = rep["agreement"]["token_identical"]
    v = {"kind": rep["kind"], "token_identical": f"{tok['agree']}/{tok['n']}",
         "exact_repeat": rep["exact_repeat"], "rebatched": rep["items"]["rebatched"],
         "not_comparable": rep["items"]["not_comparable"], "censored": rep["items"]["censored"],
         "first_divergence_tokens": rep["first_divergence_tokens"]}
    if rep["items"]["not_comparable"] or rep["exact_repeat"] is None:
        v["verdict"] = "INCONCLUSIVE"
    else:
        v["verdict"] = "PASS" if rep["exact_repeat"] else "FAIL"
    v["what"] = what
    return v


def finish(out_dir):
    plan = _load(os.path.join(out_dir, "experiment.json")) or {}
    steps = _steps(out_dir)
    runs = {r: _run_facts(os.path.join(out_dir, r)) for r in _runs(out_dir)}
    gates = {n[5:-5]: _load(os.path.join(out_dir, n)) for n in sorted(os.listdir(out_dir))
             if n.startswith("gate-") and n.endswith(".json")}
    for name, rc in steps.items():
        # A probe that ran but produced no gate output (crash, kill, refusal) is a failed
        # memory check, not a missing one.
        if name.startswith("probe") and not rc.startswith("SKIPPED") and f"bs{name[5:]}" not in gates:
            try:
                with open(os.path.join(out_dir, f"gate-bs{name[5:]}.err")) as f:
                    why = f.read().strip()[-300:]
            except OSError:
                why = ""
            gates[f"bs{name[5:]}"] = {"pass": False, "reasons": [f"probe step rc={rc}; no gate output. {why}".strip()]}
    reps = {n[7:-5]: _load(os.path.join(out_dir, n)) for n in sorted(os.listdir(out_dir))
            if n.startswith("repeat-") and n.endswith(".json")}
    verify = _load(os.path.join(out_dir, "model-hashes.json")) or {}
    prod = _load(os.path.join(out_dir, "production.json")) or {}
    pbs = prod.get("production_batch_size")
    res = {}

    loaded = all(f["model_loads"] >= 1 and not f["init_failed"] for f in runs.values())
    res["C1_model_load"] = {
        "verdict": "PASS" if verify.get("verified") and verify.get("n_match") == 32 and runs and loaded else
        ("NOT_RUN" if not runs else "FAIL"),
        "model_files_verified": verify.get("n_match"),
        "runs": {r: {"loads": f["model_loads"], "end_statuses": f["statuses"]} for r, f in runs.items()}}

    oom = {r: f["oom_records"] for r, f in runs.items() if f["oom_records"]}
    g = gates.get(f"bs{pbs}") if pbs else None
    res["C2_memory"] = {
        "verdict": "PASS" if g and g.get("pass") and not oom else ("NOT_RUN" if not gates else "FAIL"),
        "production_batch_size": pbs, "gates": {k: {"pass": v.get("pass") if v else None,
                                                    "reasons": v.get("reasons") if v else ["no gate output"],
                                                    "headroom_gib": round(v["headroom_bytes"] / 2 ** 30, 3)
                                                    if v and v.get("headroom_bytes") is not None else None,
                                                    "peak_reserved_gib": round(v["peak_reserved_bytes"] / 2 ** 30, 3)
                                                    if v and v.get("peak_reserved_bytes") is not None else None}
                                                for k, v in gates.items()},
        "oom_records": oom}

    res["C3_repeat_within_job"] = _repeat_verdict(reps.get("within"), f"bs={pbs} run a vs run b")
    res["C4_repeat_cross_job_bs1"] = _repeat_verdict(reps.get("cross-bs1"), "B4 n-bs1 vs n1")
    res["C5_repeat_cross_job_sampled"] = _repeat_verdict(reps.get("cross-T"), "B4 t-bs1 vs t-r")

    bsrep = reps.get("bs1-vs-prod")
    if bsrep is None:
        res["C6_batch_size_consistency"] = {"verdict": "NOT_RUN"}
    else:
        a = bsrep["agreement"]
        res["C6_batch_size_consistency"] = {
            "verdict": "INFORMATIVE", "kind": bsrep["kind"],
            "token_identical": a["token_identical"], "parsed_answer": a["parsed_answer"],
            "correctness": a["correctness"], "answer_disagreements": bsrep["answer_disagreements"],
            "correctness_disagreements": bsrep["correctness_disagreements"]}

    capped = {r: f["length_capped"] for r, f in runs.items() if f["max_new_tokens"] == 4096}
    res["C7_truncation"] = {"verdict": "INFORMATIVE" if capped else "NOT_RUN", "length_capped_at_4096": capped}

    within = reps.get("within")
    if within is None:
        res["C8_throughput"] = {"verdict": "NOT_RUN"}
    else:
        pair = within["runtime"]["paired"]
        d = pair["max_abs_rel_rate_diff"]
        res["C8_throughput"] = {
            "verdict": "INCONCLUSIVE" if d is None else ("PASS" if d <= 0.10 else "FAIL"),
            "max_abs_rel_rate_diff": d, "same_work_batches": pair["same_work_batches"],
            "a": {k: within["runtime"]["a"][k] for k in ("output_tokens_per_s", "decode_steps_per_s",
                                                           "generate_wall_s", "peak_allocated_bytes")},
            "b": {k: within["runtime"]["b"][k] for k in ("output_tokens_per_s", "decode_steps_per_s",
                                                           "generate_wall_s", "peak_allocated_bytes")}}

    codes = {f["generation_code_sha256"] for f in runs.values()}
    res["C9_provenance"] = {
        "verdict": "PASS" if runs and codes == {B4_GENERATION_CODE_SHA256}
        and all(f["hosts"] and f["commits"] for f in runs.values()) else ("NOT_RUN" if not runs else "FAIL"),
        "generation_code_sha256": sorted(codes), "runs": {r: {"config_hash": f["config_hash"], "hosts": f["hosts"],
                                                               "commits": f["commits"]} for r, f in runs.items()}}

    out = {"format": FORMAT + "-result", "finished": now_iso(), "planned_at": plan.get("created"),
           "steps": steps, "production_batch_size": pbs, "criteria": res,
           "runs": runs, "note": "Development items only (n <= 8 per comparison). Verdicts describe "
                                 "this configuration on these items; they are not capability claims."}
    with open(os.path.join(out_dir, "experiment-result.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="b5a_report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("out_dir")
    i.add_argument("--sbatch", required=True)
    i.add_argument("--config", action="append", default=[])
    i.add_argument("--ref", action="append", default=[], metavar="NAME=RUN_DIR")
    f = sub.add_parser("finish")
    f.add_argument("out_dir")
    a = ap.parse_args(argv)
    if a.cmd == "init":
        try:
            init(a.out_dir, a.sbatch, a.config, a.ref)
        except FileExistsError:
            print("error: experiment.json exists; the plan is frozen", file=sys.stderr)
            return 2
        return 0
    out = finish(a.out_dir)
    for k, v in out["criteria"].items():
        print(f"{k:32s} {v['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
