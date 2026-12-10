#!/usr/bin/env python3
"""Option B (O-15) student-trace pipeline: inputs, sliced rollouts, verification, trace ledger, pilot candidates.

    kd_traces.py inputs  --problems problems.jsonl | --statements public.jsonl
                         --pool pool.train.T1.jsonl --split DIR --sets fit,dev,sentinel
                         [--limit N] --procedure HELDOUT_SELECTION_PROCEDURE.json --slices K --out W
        problems.jsonl = tools/kd_screen_inputs.py output (hidden + public tests; read here only to write the grader
        file). Writes, for the chosen split problems (sorted by sha256(problem_id), first N):
          public.jsonl         statement only (kd_pool.py prompts input; FORBIDDEN_FIELDS refused)
          prompts.jsonl        + prompts-<i>.jsonl, K disjoint slices for K single-A30 rollout jobs
          lcb_problems.jsonl   LCB rows with the hidden tests as JSON (tools/kd_grade.py input; never a GPU input)
          isolation.json       PROVISIONAL held-out isolation against the whole held-out candidate pool (a superset of
                               the sealed draw; ids, content hashes and contest ids only, exactly as kd_h4.py exclusion)
          TRACE_INPUTS.json    digests of everything above + the template
    kd_traces.py ledger  --work W --gen DIR[,DIR] --verdicts V.jsonl --pool pool.jsonl --tokenizer DIR
                         --sandbox-record-sha HEX [--max-tokens 12288] [--interim-slices 0,1] --out DIR
        one ledger row per rollout (trace_ledger.jsonl), sealed summary (trace_summary.json) and the eligible
        candidate rows with stop metadata (candidates.jsonl) for kd_pilot.py screen-pool -> kd_pilot_split.py.
        Default: every prompt slice must be present exactly once (the final ledger). --interim-slices i,j (Phase 5.9
        defect S8) is an opt-in INTERIM ledger over exactly the declared subset of slices: the outputs are written as
        INTERIM.candidates.jsonl, INTERIM.trace_ledger.jsonl, INTERIM.trace_summary.json plus the marker INTERIM.json,
        the summary, provenance and every row carry interim=true and interim_slices, and the summary kind ends in
        -INTERIM. An interim ledger is a progress check only: never evidence for the final gate, never merged.
    kd_traces.py synthetic --out DIR
        the whole chain on CPU with the tiny smoke student and the synthetic verifier (executes nothing): rollout ->
        verdicts -> pool -> ledger -> candidates -> D2-hard stop probes. Synthetic evidence only.

No command here loads the 27B model or executes model output: rollouts are tools/kd_drive.py rollout inside
slurm/kd_traces_gen.sbatch; verification is tools/kd_grade.py inside slurm/kd_pool_cpu.sbatch (qualified sandbox).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

# LiveCodeBench OpenAIReasonPreview stdin rendering (tools/lcb_adapter.py, verbatim text), so lcb.extract_code finds
# the program the frozen grader expects. Only {statement} is substituted.
TEMPLATE = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate "
            "a correct Python program that matches the specification and passes all tests.\n\n### Question:\n{statement}"
            "\n\n### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
            "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
            "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE "
            "HERE\n```\n\n### Answer: (use the provided format with backticks)\n\n")
TEMPLATE_ID = "lcb-OpenAIReasonPreview-stdin@28fef95"


def rj(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def lcb_row(p: dict, contest_id: str) -> dict:
    """screen-inputs problem -> an lcb.parse_problem row (stdin; public + hidden tests; JSON-encoded, no pickle)."""
    pub = [{"input": t["input"], "output": t["output"], "testtype": "stdin"} for t in p["public_tests"]]
    hid = [{"input": t["input"], "output": t["output"], "testtype": "stdin"} for t in p["tests"]]
    if not hid:
        raise SystemExit(f"{p['problem_id']}: no hidden tests; cannot verify")
    return {"question_id": p["problem_id"], "question_title": "", "question_content": p["statement"],
            "platform": "codeforces", "difficulty": "", "contest_id": contest_id, "contest_date": "",
            "starter_code": "", "public_test_cases": json.dumps(pub), "private_test_cases": json.dumps(hid),
            "metadata": "{}"}


def cmd_inputs(a):
    import kd_pool
    from verlx_harness.kd import dataset as D, isolation as ISO
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} is not empty (inputs are write-once)")
    out.mkdir(parents=True, exist_ok=True)
    sets = [s for s in a.sets.split(",") if s]
    chosen = []
    for s in sets:
        chosen += [(s, r["problem_id"]) for r in rj(Path(a.split) / f"{s}.jsonl")]
    if len({p for _, p in chosen}) != len(chosen):
        raise SystemExit("a problem appears twice across the chosen split sets")
    chosen.sort(key=lambda x: sha(x[1]))
    if a.limit:
        chosen = chosen[:a.limit]
    want = {p: s for s, p in chosen}
    pool = {r["item_id"]: r for r in rj(a.pool)}
    public_only = bool(a.statements)
    if public_only == bool(a.problems):
        raise SystemExit("give exactly one of --problems (hidden + public: full inputs) or --statements (public only)")
    src = a.statements if public_only else a.problems
    probs = {r["problem_id"]: r for r in rj(src) if r["problem_id"] in want}
    if public_only:
        bad = sorted(p for p, r in probs.items() if set(r) - {"problem_id", "statement"})
        if bad:
            raise SystemExit(f"--statements rows may carry only problem_id and statement: {bad[:3]}")
    miss = sorted(set(want) - set(probs))
    if miss:
        raise SystemExit(f"{len(miss)} chosen problem(s) not in {'--statements' if public_only else '--problems'}, "
                         f"e.g. {miss[:3]}")
    order = [p for _, p in chosen]
    public = [{"problem_id": p, "statement": probs[p]["statement"], "split": "train", "source_id": "code_contests"}
              for p in order]
    wj(out / "public.jsonl", public)
    prompts = kd_pool.make_prompts(public, TEMPLATE)
    wj(out / "prompts.jsonl", prompts)
    k = max(1, a.slices)
    for i in range(k):
        wj(out / f"prompts-{i}.jsonl", prompts[i::k])
    if not public_only:              # the grader file needs the hidden tests: built only where they are held
        wj(out / "lcb_problems.jsonl", [lcb_row(probs[p], pool[p]["contest_id"]) for p in order])
    (out / "train_ids.txt").write_text("".join(p + "\n" for p in order))
    # provisional isolation: identical construction to tools/kd_h4.py cmd_exclusion
    proc = json.loads(Path(a.procedure).read_text())
    items = proc["candidate_pool"]["items"]
    man = out / "EXCLUSION_SUPERSET_MANIFEST.json"
    digest = D.write_eval_manifest(man, [{"item_id": i["item_id"], "content_sha256": i["content_sha256"]} for i in items],
                                   {"kind": "PROVISIONAL Phase 5.4 exclusion superset: the whole held-out candidate pool",
                                    "procedure_sha256": sha_file(a.procedure), "n_candidates": len(items),
                                    "not_the_sealed_manifest": True})
    fam = {p: f"cf-contest:{pool[p]['contest_id']}" for p in order}
    fam.update({i["item_id"]: f"cf-contest:{i['contest_id']}" for i in items})
    (out / "families.json").write_text(json.dumps(fam, indent=1, sort_keys=True))
    try:
        att = ISO.attest(order, man, digest, fam, out / "isolation.json")
    except ISO.IsolationError as e:
        raise SystemExit(f"refusing: {e}") from None
    (out / "EXCLUSION_SUPERSET_MANIFEST.sha256").write_text(digest + "\n")
    files = sorted(f.name for f in out.iterdir() if f.is_file())
    meta = {"kind": "kd-trace-inputs-v1", "template_id": TEMPLATE_ID, "template_sha256": sha(TEMPLATE),
            "sets": {s: sum(1 for x in chosen if x[0] == s) for s in sets}, "n_problems": len(order), "slices": k,
            "split_manifest_sha256": sha_file(Path(a.split) / "PILOT_SPLIT_CANDIDATE_MANIFEST.json")
            if (Path(a.split) / "PILOT_SPLIT_CANDIDATE_MANIFEST.json").exists() else None,
            "problems_sha256": None if public_only else sha_file(a.problems), "pool_sha256": sha_file(a.pool),
            "public_only": public_only, "statements_sha256": sha_file(a.statements) if public_only else None,
            "procedure_sha256": sha_file(a.procedure), "exclusion_manifest_sha256": digest,
            "isolation_self_digest": att["self_digest"], "isolation": "PROVISIONAL (superset; not the custodian's seal)",
            "roles": {p: ("val" if want[p] == "dev" else "train") for p in order},
            "set_of": want, "files": {f: sha_file(out / f) for f in files}}
    (out / "TRACE_INPUTS.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(json.dumps({k2: meta[k2] for k2 in ("n_problems", "sets", "slices", "exclusion_manifest_sha256")}))
    return 0


# Phase 5.9 defect S8: an opt-in INTERIM ledger over a declared subset of the prompt slices (SG-2 S1 = slices 0 and 1
# of 8). Its outputs can never be mistaken for, or merged with, the final ledger: different file names (INTERIM.*),
# a marker file, a distinct summary kind, and interim/interim_slices labels on the summary, provenance and every row.
INTERIM_PREFIX = "INTERIM."
INTERIM_MARKER = "INTERIM.json"
INTERIM_KIND_SUFFIX = "-INTERIM"
FINAL_OUTPUTS = ("candidates.jsonl", "trace_ledger.jsonl", "trace_summary.json")


def parse_interim_slices(spec, n_slices: int):
    """--interim-slices 'i,j,...' -> sorted, duplicate-free slice indices in range(n_slices); None when spec is None
    (final mode). Refuses an empty list, a non-integer, a duplicate, an out-of-range index, or the full set (that is
    the final ledger: run without --interim-slices)."""
    if spec is None:
        return None
    parts = [p.strip() for p in str(spec).split(",")]
    if not parts or any(not p for p in parts):
        raise SystemExit(f"refusing: --interim-slices needs a comma-separated list of slice indices, got {spec!r}")
    try:
        ints = [int(p) for p in parts]
    except ValueError:
        raise SystemExit(f"refusing: --interim-slices must be integers, got {spec!r}") from None
    dups = sorted({i for i in ints if ints.count(i) > 1})
    if dups:
        raise SystemExit(f"refusing: --interim-slices lists slice(s) {dups} more than once")
    bad = sorted(i for i in ints if not 0 <= i < n_slices)
    if bad:
        raise SystemExit(f"refusing: --interim-slices {bad} outside range({n_slices})")
    decl = sorted(ints)
    if decl == list(range(n_slices)):
        raise SystemExit(f"refusing: --interim-slices {decl} is every slice; run the final ledger without it")
    return decl


def bind_slices(got, n_slices: int, declared=None) -> list:
    """Pure slice binding shared by both modes. got: for each generation dir (in --gen order) the slice index its
    prompts_sha256 binds to, or None when it matches no prompts-<i> file. Final mode (declared None): exactly one
    dir per slice (the Fable f78b73a1 T2 checks, messages unchanged). Interim mode (declared = sorted indices):
    exactly one dir per declared slice and nothing else; a dir bound to an undeclared slice or to no slice is
    refused. Returns got."""
    got = list(got)
    if declared is None:
        if len(got) != n_slices:
            raise SystemExit(f"refusing: {len(got)} generation dir(s) for {n_slices} slice(s)")
        if None in got or sorted(got) != list(range(n_slices)):
            raise SystemExit(f"refusing: generation dirs do not match the prompt slices one to one ({got})")
        return got
    decl = list(declared)
    if None in got:
        raise SystemExit(f"refusing: generation dir(s) bound to no prompt slice ({got}); interim slices {decl}")
    extra = sorted(set(got) - set(decl))
    if extra:
        raise SystemExit(f"refusing: generation dir(s) bound to undeclared slice(s) {extra}; interim slices {decl}")
    if len(got) != len(decl):
        raise SystemExit(f"refusing: {len(got)} generation dir(s) for {len(decl)} declared interim slice(s) {decl}")
    if sorted(got) != decl:
        raise SystemExit(f"refusing: generation dirs do not match the declared interim slices one to one "
                         f"({got} vs {decl})")
    return got


def cmd_ledger(a):
    from transformers import AutoTokenizer
    from verlx_harness.kd import student_traces as ST, termination as TM
    w = Path(a.work)
    meta = json.loads((w / "TRACE_INPUTS.json").read_text())
    for f, h in meta["files"].items():
        if sha_file(w / f) != h:
            raise SystemExit(f"refusing: {f} changed since inputs were written")
    decl = parse_interim_slices(getattr(a, "interim_slices", None), meta["slices"])   # None = final mode
    gens, rows, idents, jobs = [], [], [], []
    for g in [x for x in a.gen.split(",") if x]:
        run = json.loads((Path(g) / "run.json").read_text())
        idents.append(run["identity"])
        jobs.append(run.get("job"))
        for rep in run["identity"]["repeats"]:
            rows += rj(Path(g) / f"generations-r{rep}.jsonl")
        gens.append(g)
    # Fable f78b73a1 T2: every slice is present exactly once and bound to its own prompts file
    # (S8 interim mode: every DECLARED slice exactly once, and nothing else)
    want_sha = {}
    for i in range(meta["slices"]):
        ps = rj(w / f"prompts-{i}.jsonl")
        want_sha[sha(json.dumps([[p["item_id"], p["prompt_sha256"]] for p in ps]))] = i
    bind_slices([want_sha.get(x["prompts_sha256"]) for x in idents], meta["slices"], decl)
    if decl is None:
        planned = [p["item_id"] for p in rj(w / "prompts.jsonl")]
    else:                   # S8: only the declared slices are planned here, so unstarted counts are not inflated
        planned = [p["item_id"] for i in decl for p in rj(w / f"prompts-{i}.jsonl")]
    stops = []
    for g in gens:
        run = json.loads((Path(g) / "run.json").read_text())
        st = run.get("stats") or {}
        vc = Path(g) / "verlx_commit.txt"
        mh = sorted(Path(g).glob("model-hashes-*.json"))      # Fable T8: the generating deploy and model integrity
        stops.append({"gen": g, "finished": "finished_at" in run, "memory_stop": st.get("memory_stop"),
                      "errors": st.get("errors"), "gen_commit": vc.read_text().strip() if vc.exists() else None,
                      "model_hashes_sha256": [sha_file(x) for x in mh]})
    pol = {json.dumps(i["policy"], sort_keys=True) for i in idents}
    if len(pol) != 1 or len({i["seed"] for i in idents}) != 1:
        raise SystemExit("refusing: the rollout slices used different policies or seeds")
    ident = dict(idents[0], prompts_sha256=None)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    nl = TM.newline_token_ids(tok)
    prov = {"code_commit": a.code_commit, "student": a.tokenizer, "policy_sha256": sha(sorted(pol)[0]),
            "prompts_sha256": meta["files"]["prompts.jsonl"], "problems_sha256": meta["files"]["lcb_problems.jsonl"],
            "sandbox_record_sha256": a.sandbox_record_sha, "isolation_sha256": meta["isolation_self_digest"],
            "job_ids": jobs, "template_sha256": meta["template_sha256"], "gen_dirs": gens}
    if decl is not None:    # S8: the provenance is inside the seal, so the interim label is sealed with it
        prov.update(interim=True, interim_slices=list(decl), slices_total=meta["slices"],
                    interim_prompt_files={f"prompts-{i}.jsonl": meta["files"][f"prompts-{i}.jsonl"] for i in decl})
    try:
        ledger, summary = ST.build_ledger(rows, rj(a.verdicts), rj(a.pool), ident, prov, newline_ids=nl,
                                          min_gap=a.min_gap, max_tokens=a.max_tokens, planned=planned)
    except ST.TraceError as e:
        raise SystemExit(f"refusing: {e}") from None
    cands = ST.candidate_rows(rj(a.pool), ledger, meta["roles"])
    bad = ST.check_student_rows(cands, ledger)
    if bad:
        raise SystemExit(f"refusing: candidate rows disagree with the ledger: {bad[:3]}")
    out = Path(a.out)
    pre = ""
    if decl is not None:
        pre = INTERIM_PREFIX
        held = [f for f in FINAL_OUTPUTS if (out / f).exists()]
        if held:
            raise SystemExit(f"refusing: {out} already holds final ledger output(s) {held}; "
                             f"write the interim ledger to its own --out")
        for r in ledger:
            r.update(interim=True, interim_slices=list(decl))
        for c in cands:
            c.update(interim=True, interim_slices=list(decl))
        summary.update(interim=True, interim_slices=list(decl), kind=summary["kind"] + INTERIM_KIND_SUFFIX,
                       ledger_sha256=ST.ledger_sha256(ledger))      # rows were relabelled above; resealed below
    out.mkdir(parents=True, exist_ok=True)
    wj(out / f"{pre}candidates.jsonl", cands)
    wj(out / f"{pre}trace_ledger.jsonl", ledger)
    # Fable T5: the candidates are inside the seal; T2: slice completion / memory stops are part of the record
    summary.update(candidates_sha256=sha_file(out / f"{pre}candidates.jsonl"), n_candidates=len(cands), slices=stops)
    summary = ST.seal_summary(summary)
    (out / f"{pre}trace_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    keys = ("planned_problems", "rollouts", "termination", "graded", "passed", "eligible", "by_termination",
            "verdicts", "reasons", "unstarted_or_censored")
    if decl is not None:
        names = [pre + f for f in FINAL_OUTPUTS]
        marker = {"kind": "kd-interim-ledger-marker-v1", "interim": True, "interim_slices": list(decl),
                  "slices_total": meta["slices"], "files": {f: sha_file(out / f) for f in names},
                  "summary_self_digest": summary["self_digest"],
                  "note": "INTERIM ledger over the declared slices only: a progress check, not evidence for the "
                          "final gate; never merge it with, or read it as, the final ledger"}
        (out / INTERIM_MARKER).write_text(json.dumps(marker, indent=1, sort_keys=True))
        keys += ("interim", "interim_slices")
    print(json.dumps({k: summary.get(k) for k in keys}))
    return 0


def cmd_synthetic(a):
    """CPU-only fixture of the whole Option B chain (tiny student, synthetic verifier; nothing executed)."""
    import torch
    import kd_pool
    from verlx_harness.kd import drivers as DR, smoke as SM, student_traces as ST, termination as TM
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tok = SM.CharTokenizer()
    probs, expected = SM.problems(a.n, 0, "train")
    policy = DR.scaled_policy(REPO, think_budget=a.think_budget, answer_budget=48, prefill_chunk=64)
    model = SM.warm_student(tok, probs, expected, steps=a.warm_steps)
    backend = SM.TinyBackend(model, tok, policy)
    prompts = kd_pool.make_prompts([{k: v for k, v in p.items() if k != "item_id"} for p in probs], SM.TEMPLATE)
    st = DR.generate(backend, prompts, policy, out_dir=out / "gen", repeats=[1, 2], seed=7, derive_seed=SM.derive_seed,
                     kind="rollout", arm="T0", synthetic=True, log=lambda *x: None)
    rows = DR.read_rows(out / "gen", [1, 2])
    ver = SM.SynthVerifier(expected)
    verdicts = SM.grade(rows, ver)
    close, end_ids = tok.convert_tokens_to_ids("</think>"), [tok.convert_tokens_to_ids("<|im_end|>")]
    closure_ids = tok.encode("</think>\n\n")
    pool, pstats = kd_pool.build_pool(rows, verdicts, prompts, None, close_id=close, cue_ids=tok.encode(policy.cue),
                                      closure_ids=closure_ids, end_ids=end_ids, stop_ids=backend.stop_ids,
                                      sandbox_record_sha=ver.record_sha, decode=tok.decode)
    run = json.loads((out / "gen" / "run.json").read_text())["identity"]
    prov = {"code_commit": None, "student": "tiny-synthetic", "policy_sha256": sha(json.dumps(run["policy"])),
            "prompts_sha256": None, "problems_sha256": None, "sandbox_record_sha256": ver.record_sha,
            "isolation_sha256": None, "job_ids": []}
    ledger, summary = ST.build_ledger(rows, verdicts, pool, run, prov, newline_ids=[SM.NL_ID], min_gap=a.min_gap,
                                      synthetic=True)
    cands = ST.candidate_rows(pool, ledger)
    bad = ST.check_student_rows(cands, ledger)
    # teacher-free D2-hard on the eligible rows: every heuristic candidate probed by the frozen student, verified;
    # t* = the earliest verified stop (label source teacher_selected_verified needs a teacher: not produced here)
    answerer = TM.HFAnswerer(model, max_new_tokens=48, stop_ids=end_ids)
    guard = TM.LeakageGuard({})
    probes = []
    for e in [x for x in pool if x["example_id"] in {c["example_id"] for c in cands}]:
        rec, pr = TM.plan_probes(e, None, "synthetic", guard, tok.decode, newline_ids=[SM.NL_ID],
                                 close_ids=closure_ids, c=3, min_gap=a.min_gap, probe_all=True)
        answers = {t: answerer.answer(prefix, seed=0) for t, prefix in pr}
        vres = {t: ver.verify(e["problem_id"], tok.decode(ids)) for t, ids in answers.items()}
        d2, rec = TM.resolve_stop(e, rec, answers, vres, guard, tok.decode, close_ids=closure_ids, end_ids=end_ids,
                                  sequential=False)
        probes.append({"example_id": e["example_id"], "candidates": len(rec.candidates), "probed": len(pr),
                       "passed_probes": sum(v.passed for v in vres.values()), "t_star": rec.t_star,
                       "verified_stop": e["verified_stop"], "d2_len": len(d2["ids"]), "d1_len": len(e["ids"]),
                       "label_source": "verification_only_earliest (no teacher)"})
    wj(out / "trace_ledger.jsonl", ledger)
    wj(out / "candidates.jsonl", cands)
    rep = {"SYNTHETIC": "tiny random student + synthetic verifier; not evidence about any real model",
           "generate": st, "pool_stats": pstats, "summary": summary, "candidate_rows": len(cands),
           "row_check_problems": bad, "d2_hard_probe_plans": probes}
    (out / "synthetic_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    print(json.dumps({"rollouts": summary["rollouts"], "termination": summary["termination"], "passed": summary["passed"],
                      "eligible": summary["eligible"], "candidates": len(cands), "probe_plans": len(probes),
                      "row_check_problems": len(bad)}))
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    for f in ("--pool", "--split", "--procedure", "--out"):
        s.add_argument(f, required=True)
    s.add_argument("--problems", help="screen-inputs problems.jsonl (hidden + public tests): full inputs")
    s.add_argument("--statements", help="public-only preview: JSONL {problem_id, statement}; no grader file is written")
    s.add_argument("--sets", default="fit,dev,sentinel")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--slices", type=int, default=1)
    s = sub.add_parser("ledger")
    for f in ("--work", "--gen", "--verdicts", "--pool", "--tokenizer", "--sandbox-record-sha", "--out", "--code-commit"):
        s.add_argument(f, required=True)
    s.add_argument("--max-tokens", type=int, default=12288)
    s.add_argument("--min-gap", type=int, default=256)
    s.add_argument("--interim-slices", default=None,
                   help="S8 opt-in: INTERIM ledger over exactly these prompt slices, e.g. 0,1 (default: every slice, "
                        "the final ledger). Outputs are named INTERIM.* plus INTERIM.json; never the final ledger")
    s = sub.add_parser("synthetic")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--think-budget", type=int, default=64)
    s.add_argument("--warm-steps", type=int, default=300)
    s.add_argument("--min-gap", type=int, default=4)
    a = ap.parse_args(argv)
    return {"inputs": cmd_inputs, "ledger": cmd_ledger, "synthetic": cmd_synthetic}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
