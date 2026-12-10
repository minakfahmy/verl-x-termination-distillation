"""End-to-end stages of the paired S / D1 / D2 study, shared by the CPU synthetic pilot and the GPU pilot.

    pool    verified closure pool from graded rollouts (pass at t_nat, else at the budget point t_B)
    select  matched selection (at most 2 per problem), shared by all arms
    score1  teacher pass 1 over the selected sequences (top-k, p(</think>), target log-prob)
    stops   D2 stop selection (teacher-ranked candidates, frozen-student probes, sandbox verdicts)
    score2  teacher pass 2 over the shortened D2 sequences, with a causal prefix-consistency check against pass 1
    arms    S / D1 / D2 datasets and manifests (matched-arm checks)
    train   the three adapters with identical shared hyper-parameters
    report  pilot statistics for the Nov 5 criteria (pool yield, shortening share, failed selected continuations, initial KL)

run_synthetic_pilot() executes every stage on CPU with a tiny synthetic teacher (Flash-Next layout), a tiny
student and a predicate verifier that executes nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from . import dataset as D, scorestore as S, termination as TM, trainer as TR
from .sandbox import VerifyResult, sha256_text


def build_pool(rollouts: list) -> list:
    """rollouts carry "verdict_natural" (answer at the natural close passed?) and "verdict_budget" (forced answer
    passed?). A rollout enters the pool at its natural close if that passed, else at the budget point if the
    forced answer passed; otherwise it is discarded."""
    pool = []
    for r in rollouts:
        if r.get("verdict_natural"):
            pool.append(dict(r, stop_kind="natural"))
        elif r.get("verdict_budget"):
            pool.append(dict(r, stop_kind="budget"))
    for e in pool:
        e["seq_ids_sha256"] = TM.ids_sha(e["ids"])
    return pool


def score_pass(teacher, seqs, store_dir, close_id, k, code_commit, label, super_batch_tokens=200_000,
               micro_batch_tokens=16384, log=print):
    man = S.run_manifest(teacher, seqs, k=k, close_id=close_id, code_commit=code_commit, extra={"pass": label})
    store = S.ScoreStore(store_dir, man)
    summ = S.run_scoring(teacher, seqs, store, close_id, super_batch_tokens=super_batch_tokens,
                         micro_batch_tokens=micro_batch_tokens, log=log)
    return store, summ


def prefix_consistency(rec1, rec2, upto_pos: int) -> float:
    """Max |difference| of the teacher's top-k log-probs on positions <= upto_pos scored in both passes. By
    causality they must agree up to numerics; a large value means the scorer is not teacher-forcing correctly."""
    p1 = {int(p): i for i, p in enumerate(rec1["positions"])}
    diffs = []
    for j, p in enumerate(rec2["positions"].tolist()):
        if p > upto_pos:
            break
        if p in p1:
            i = p1[p]
            if not torch.equal(rec1["topk_ids"][i], rec2["topk_ids"][j]):
                diffs.append(float((rec1["topk_logp"][i] - rec2["topk_logp"][j]).abs().max()) + 1.0)
            else:
                diffs.append(float((rec1["topk_logp"][i] - rec2["topk_logp"][j]).abs().max()))
    return max(diffs) if diffs else 0.0


def initial_kl(student, examples, store_get, close_id) -> dict:
    """Mean KL_b(p_T || p_S) per response token at initialisation (Nov 5 'teacher signal' criterion)."""
    from . import losses as L
    tot, n = 0.0, 0
    with torch.no_grad():
        for e in examples:
            rec = store_get(e)
            a, m = e["score_from"], len(e["ids"])
            lg = student(input_ids=torch.tensor([e["ids"]])).logits[0, a - 1:m - 1]
            tot += float(L.kl_buckets_sum(lg, rec["topk_ids"], rec["topk_logp"], rec["p_close"], close_id))
            n += m - a
    return {"kl_per_token": tot / max(1, n), "tokens": n}


class PredicateVerifier:
    """Synthetic-pilot verifier: passes iff predicate(answer_text). Executes nothing; is_fake."""
    is_fake = True

    def __init__(self, predicate):
        self.pred = predicate

    def verify(self, problem_id, answer_text, candidate_id="kd"):
        ok = bool(self.pred(answer_text))
        return VerifyResult(problem_id, ok, "success" if ok else "failure", sha256_text(answer_text),
                            sha256_text("synthetic:" + problem_id), "synthetic", sha256_text(f"{candidate_id}:{ok}"))


def run_synthetic_pilot(out_dir, n_rollouts: int = 16, n_select: int = 8, steps: int = 4, log=print) -> dict:
    from . import synth, teacher as T
    from tests import kd_fixtures as FX
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = {"synthetic": True, "stages": {}}

    # teacher checkpoint (tiny qwen4_exp in the real FP8 layout) and frozen tiny student
    cfg = synth.tiny_text_config()
    troot = out / "teacher"
    if not (troot / "config.json").exists():
        synth.write_checkpoint(synth.reference_model(cfg, seed=0), troot)
    teacher = T.StreamedTeacher(troot, dtype=torch.float32)
    student = FX.tiny_student(seed=0)
    for p in student.parameters():
        p.requires_grad_(False)

    # rollouts -> verified pool (synthetic verdicts: deterministic by seed)
    rollouts = []
    for s in range(n_rollouts):
        r = FX.rollout(s, reasoning_len=48, nl_every=6)
        r["verdict_natural"] = s % 4 != 0
        r["verdict_budget"] = s % 8 == 0
        rollouts.append(r)
    pool = build_pool(rollouts)
    rep["stages"]["pool"] = {"rollouts": len(rollouts), "pool": len(pool), "yield": len(pool) / len(rollouts)}

    # dataset bookkeeping: provenance, licence, forbidden-source, family split, contamination
    prov = D.ProvenanceRecord("synthetic-v1", "Synthetic structured rollouts", "local://synthetic", "seed0", "MIT",
                              sha256_text("MIT"), "2026-10-25", n_items=len(pool))
    D.check_license(prov)
    D.check_not_forbidden(prov)
    items = [{"item_id": e["problem_id"], "statement": FX.decode(e["ids"][:e["prompt_len"]])} for e in pool]
    uniq = list({i["item_id"]: i for i in items}.values())
    fam = D.assign_families(uniq, D.find_duplicates(uniq))
    split = D.family_split(fam, {"train": 1.0}, salt="synthetic")
    D.check_family_disjoint(fam, split)
    flagged = D.contamination_screen(uniq, {"eval-synthetic": "completely different evaluation text " * 4})
    for e in pool:
        e["split"] = split[e["problem_id"]]
    selected = D.select_examples([e for e in pool if e["problem_id"] not in flagged], n_select, per_problem=2)
    rep["stages"]["select"] = {"selected": len(selected), "contaminated": len(flagged), "provenance_sha256": prov.sha256()}

    # teacher pass 1
    seqs1 = [{"id": e["example_id"], "ids": e["ids"], "score_from": e["score_from"]} for e in selected]
    store1, s1 = score_pass(teacher, seqs1, out / "scores-pass1", FX.CLOSE, 16, "synthetic", "pass1", log=log)
    rep["stages"]["score1"] = {k: v for k, v in s1.items() if k != "passes"}

    # D2 stop selection
    guard = TM.LeakageGuard({e["problem_id"]: ["hidden synthetic test assert f(1) == 2 and f(2) == 4"] for e in selected})
    answerer = TM.HFAnswerer(student, max_new_tokens=6, stop_ids=[FX.IM_END])
    verifier = PredicateVerifier(lambda txt: (sum(int(w[1:]) for w in txt.split()[:1]) % 2) == 0)
    d2, recs = {}, {}
    for e in selected:
        rec1 = store1.get(e["example_id"], e["ids"])
        x, r = TM.select_stop(e, rec1, store1.done[e["example_id"]]["file_sha256"], answerer, verifier, guard,
                              FX.decode, newline_ids=[FX.NL], close_ids=[FX.CLOSE, FX.NL], end_ids=[FX.IM_END],
                              c=3, min_gap=6, code_commit="synthetic")
        d2[e["example_id"]], recs[e["example_id"]] = x, r
    (out / "stop_records.jsonl").write_text("".join(json.dumps(r.__dict__, sort_keys=True, default=str) + "\n"
                                                    for r in recs.values()))
    rep["stages"]["stops"] = TM.summarise(list(recs.values()))

    # teacher pass 2 on the shortened sequences + causal prefix consistency vs pass 1
    short = [x for k, x in d2.items() if recs[k].t_star is not None]
    seqs2 = [{"id": x["example_id"] + "-d2", "ids": x["ids"], "score_from": x["score_from"]} for x in short]
    store2 = None
    worst = 0.0
    if seqs2:
        store2, s2 = score_pass(teacher, seqs2, out / "scores-pass2", FX.CLOSE, 16, "synthetic", "pass2", log=log)
        for x in short:
            r1 = store1.get(x["example_id"])
            r2 = store2.get(x["example_id"] + "-d2")
            worst = max(worst, prefix_consistency(r1, r2, recs[x["example_id"]].t_star))
    rep["stages"]["score2"] = {"sequences": len(seqs2), "prefix_consistency_max_abs_diff": worst}

    # matched arms
    arms = D.build_matched_arms(selected, pool, d2, recs)

    def teacher_for(ex):
        if ex.get("stop_kind") == "teacher_ranked":
            return store2.get(ex["example_id"] + "-d2", ex["ids"])
        return store1.get(ex["example_id"], ex["ids"])
    cfgs = {a: TR.TrainConfig(arm=a, close_id=FX.CLOSE, total_steps=steps, lr=5e-3, epochs=100, chunk_positions=16)
            for a in ("S", "D1", "D2")}
    rep["stages"]["arms"] = TR.check_matched({a: arms[a][1] for a in arms}, cfgs)
    rep["stages"]["arms"]["tokens"] = {a: arms[a][1]["tokens"] for a in arms}
    for a, (exs, man) in arms.items():
        (out / f"manifest-{a}.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    rep["teacher_signal"] = initial_kl(student, selected, lambda ex: store1.get(ex["example_id"], ex["ids"]), FX.CLOSE)

    # train the three arms
    rep["stages"]["train"] = {}
    import shutil
    for a, (exs, man) in arms.items():
        # a re-run of this synthetic pilot retrains from scratch: the previous run's train dir is removed (it used to
        # be appended to, leaving a log with two step-1 chains that could never verify; Phase 5.6 trainer guard)
        shutil.rmtree(out / f"train-{a}", ignore_errors=True)
        m = FX.with_lora(FX.tiny_student(seed=0))
        tr = TR.DistillTrainer(m, cfgs[a], exs, man, out / f"train-{a}", teacher=None if a == "S" else teacher_for,
                               val_examples=exs[:2])
        hist = tr.fit()
        tr.save()
        rep["stages"]["train"][a] = {"steps": tr.step, "first": hist[0], "last": hist[-1],
                                     "val": tr.validate(), "identity": tr.identity}
    rep["seconds"] = round(time.time() - t0, 2)
    (out / "pilot_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
    return rep


# ---- real-rollout adapter (tools/sdgen_bench.py e2e rows) ------------------------------------------------------
def example_from_sdgen(row: dict, prompt_ids: list, *, close_id: int, cue_ids: list, closure_ids: list,
                       end_ids: list, verdict_natural: bool, verdict_budget: bool, budget_closure: str = "plain"):
    """One verified-pool example from an sdgen generation row (meta.output_token_ids, meta.sdgen accounting).

    natural close  ids = prompt + reasoning + </think> ... answer (as generated)
    budget close   the C4096 cue is replaced by `closure_ids` (the model's own "</think>\\n\\n") when
                   budget_closure == "plain" (default; the student must learn to emit closure itself, report 6.6),
                   or kept verbatim with "cue". The forced answer tokens are kept unchanged in both cases.
    Returns None when neither closure verified (the rollout is discarded)."""
    out = list(row["meta"]["output_token_ids"])
    s = row["meta"]["sdgen"]
    P = len(prompt_ids)
    if len(prompt_ids) != row["n_prompt_tokens"]:
        raise ValueError(f"{row['item_id']}: prompt has {len(prompt_ids)} tokens, row says {row['n_prompt_tokens']}")
    base = {"problem_id": row["item_id"], "example_id": f"{row['item_id']}#r{row['repeat']}s{row['meta']['seed']}",
            "prompt_len": P, "think_start": P, "score_from": P, "seed": row["meta"]["seed"]}
    if s["closed_naturally"] and verdict_natural:
        k = out.index(close_id)
        ids = list(prompt_ids) + out
        return dict(base, ids=ids, verified_stop=P + k, close_pos=P + k, stop_kind="natural",
                    answer_ids=out[k + 1:])
    if s["forced"] and verdict_budget:
        t = s["think_tokens"]
        if out[t:t + len(cue_ids)] != list(cue_ids):
            raise ValueError(f"{row['item_id']}: forced row does not carry the cue at the budget point")
        answer = out[t + len(cue_ids):]
        mid = list(closure_ids) if budget_closure == "plain" else list(cue_ids)
        ids = list(prompt_ids) + out[:t] + mid + answer
        if end_ids and ids[-len(end_ids):] != list(end_ids):
            ids = ids + list(end_ids)
        close_at = P + t + (mid.index(close_id) if close_id in mid else 0)
        return dict(base, ids=ids, verified_stop=P + t, close_pos=close_at, stop_kind="budget",
                    budget_closure=budget_closure, answer_ids=answer)
    return None
