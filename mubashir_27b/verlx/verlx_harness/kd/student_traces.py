"""Option B (owner decision O-15, 2026-10-29): verified STUDENT traces as the pilot and study rows.

One ledger row per student rollout, correct or not, so yield and stopping behaviour are measured over every attempt,
never only over the survivors. The chain it records:

    problem (public statement only) -> base student rollout under the frozen C4096 policy (tools/kd_drive.py rollout)
    -> sandboxed verification of the final program (tools/kd_grade.py, qualified Apptainer record)
    -> verified-pool row (tools/kd_pool.py build: pipeline.example_from_sdgen)
    -> stop labels -> eligibility -> pilot candidate rows (screen-pool -> kd_pilot_split -> calpilot)

Stop labels keep three sources apart, and nothing downstream may present one as another:
  observed      what the student actually did under the frozen policy: it closed </think> itself (natural_close)
                or the budget cue closed it at T (budget_forced). Position = verified_stop.
  heuristic     candidate stop positions (line ends spaced >= min_gap, termination.candidate_stops). Candidates
                only: they are never a training label on their own.
  teacher_selected_verified
                D2's t*: the earliest teacher-ranked candidate whose frozen-student continuation passes the sandbox
                (kd_pilot.py probe-gen -> grade -> resolve). Added later from sealed StopRecords, never here.

What verification means here, and what it does not: the sandbox ran the FINAL program against the problem's tests
(public + private + generated). A pass is evidence about that program only. It is not evidence that the reasoning
trace is valid, consistent with the program, or free of lucky guesses (`reasoning_validated` is always False, and
`verification_scope` says so). No generated code is executed in this module.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

LEDGER_KIND = "kd-student-trace-ledger-v1"
VERIFICATION_SCOPE = "final_program_vs_hidden_tests"
OBSERVED = ("natural_close", "budget_forced")
ANSWER_CAP = "answer_cap"           # drivers.accounting: the answer phase ended on the token cap (finish_reason length)
LABEL_SOURCES = ("observed", "heuristic", "teacher_selected_verified")
ROW_PROVENANCE = ("student_rollout: base student under the frozen C4096 policy; final program verified in the qualified "
                  "sandbox; observed stop = the student's own </think> (natural) or the budget cue (forced). Tests "
                  "passing is not evidence that the reasoning is valid")


class TraceError(RuntimeError):
    pass


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def rollout_id(row) -> str:
    """Same id as tools/kd_pool.py and drivers.candidate_id."""
    seed = (row.get("meta") or {}).get("seed")
    if seed is None:                    # independent review f78b73a1 T1: never a bare KeyError on an error row
        raise TraceError(f"{row.get('item_id')} r{row.get('repeat')}: rollout row carries no seed")
    return f"{row['item_id']}#r{row['repeat']}s{seed}"


def observed_termination(row) -> str:
    if row.get("error") is not None:
        return "error"
    s = row["meta"]["sdgen"]
    if s["closed_naturally"]:
        return "natural_close"
    if s["forced"]:
        return "budget_forced"
    return "no_close"                      # stop inside the thinking block, or truncated with force off


def _quantiles(xs):
    if not xs:
        return None
    xs = sorted(xs)

    def q(p):
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return {"n": len(xs), "min": xs[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "max": xs[-1],
            "mean": round(sum(xs) / len(xs), 1)}


def build_ledger(gen_rows, verdicts, pool, run_identity: dict, provenance: dict, *, newline_ids=(), min_gap: int = 256,
                 max_tokens: int | None = None, synthetic: bool = False, planned=None) -> tuple:
    """(ledger rows, summary). verdicts: kd_grade rows (candidate_id + VerifyResult fields). pool: kd_pool build rows
    (the verified examples). provenance: {"code_commit", "student", "policy_sha256", "prompts_sha256", "problems_sha256",
    "sandbox_record_sha256", "isolation_sha256", "job_ids"}; every key is required so a ledger never claims
    provenance it does not carry (None is allowed only in synthetic runs)."""
    from . import termination as TM
    need = ("code_commit", "student", "policy_sha256", "prompts_sha256", "problems_sha256", "sandbox_record_sha256",
            "isolation_sha256", "job_ids")
    miss = [k for k in need if k not in provenance or (provenance[k] in (None, "", []) and not synthetic)]
    if miss:
        raise TraceError(f"provenance lacks {miss}")
    if not synthetic and not run_identity.get("policy", {}).get("frozen"):
        raise TraceError("real student traces must come from the frozen C4096 policy")
    if bool(run_identity.get("synthetic")) != bool(synthetic):
        raise TraceError("the generation run's synthetic flag differs from this ledger's")
    v = {}
    for x in verdicts:
        if x["candidate_id"] in v:
            raise TraceError(f"duplicate verdict {x['candidate_id']}")
        if x.get("verdict") == "blocked_isolation":
            raise TraceError(f"{x['candidate_id']}: not graded (sandbox not qualified)")
        v[x["candidate_id"]] = x
    by_ex = {}
    for e in pool:
        if e["example_id"] in by_ex:
            raise TraceError(f"duplicate pool example {e['example_id']}")
        by_ex[e["example_id"]] = e
    ledger, seen = [], set()
    for r in gen_rows:
        cid = rollout_id(r)
        if cid in seen:
            raise TraceError(f"duplicate rollout {cid}")
        seen.add(cid)
        term = observed_termination(r)
        s = (r.get("meta") or {}).get("sdgen") or {}
        x = v.get(cid)
        e = by_ex.get(cid)
        rec = {"trace_id": cid, "problem_id": r["item_id"], "repeat": r["repeat"], "seed": (r.get("meta") or {}).get("seed"),
               "observed_termination": term, "think_tokens": s.get("think_tokens"), "answer_tokens": s.get("answer_tokens"),
               "finish": s.get("finish"), "n_prompt_tokens": r.get("n_prompt_tokens"),
               "output_ids_sha256": _sha([int(i) for i in (r.get("meta") or {}).get("output_token_ids", [])]),
               "prompt_sha256": r.get("prompt_sha256"), "error": r.get("error"),
               "verification": None, "passed": None, "labels": [], "eligible": False, "reasons": []}
        if x is not None:
            if x["problem_id"] != r["item_id"]:
                raise TraceError(f"{cid}: verdict problem differs from the rollout")
            if "text" in r and x["answer_sha256"] != hashlib.sha256(r["text"].encode("utf-8")).hexdigest():
                raise TraceError(f"{cid}: verdict was produced for another answer text")       # independent review 825d31c6 F4
            if provenance.get("sandbox_record_sha256") and x["sandbox_record_sha256"] != provenance["sandbox_record_sha256"]:
                raise TraceError(f"{cid}: verdict produced under another sandbox record")
            rec["verification"] = {"scope": VERIFICATION_SCOPE, "reasoning_validated": False, "verdict": x["verdict"],
                                   "graded": "natural" if term == "natural_close" else "forced",
                                   "tests_sha256": x["tests_sha256"], "sandbox_record_sha256": x["sandbox_record_sha256"],
                                   "answer_sha256": x["answer_sha256"], "evidence_sha256": x.get("evidence_sha256")}
            rec["passed"] = bool(x["passed"])
        if e is not None:
            if not rec["passed"]:
                raise TraceError(f"{cid}: pool holds a rollout whose verdict did not pass")
            want = {"natural_close": "natural", "budget_forced": "budget"}.get(term)
            out_ids = [int(i) for i in (r.get("meta") or {}).get("output_token_ids", [])]
            P = int(e["prompt_len"])
            if e["problem_id"] != r["item_id"] or (r.get("n_prompt_tokens") is not None and P != r["n_prompt_tokens"]):
                raise TraceError(f"{cid}: pool row problem or prompt length differs from the rollout")   # independent review T4
            if want == "natural" and [int(i) for i in e["ids"][P:]] != out_ids:
                raise TraceError(f"{cid}: pool ids are not the rollout's own output tokens")
            if want == "budget" and ([int(i) for i in e["ids"][P:P + s["think_tokens"]]] != out_ids[:s["think_tokens"]]
                                     or int(e["verified_stop"]) != P + s["think_tokens"]):
                raise TraceError(f"{cid}: pool budget row is not derived from the rollout's thinking tokens")
            if e["stop_kind"] != want:
                raise TraceError(f"{cid}: pool stop_kind {e['stop_kind']} disagrees with observed {term}")
            lab = {"source": "observed", "kind": term, "position": int(e["verified_stop"]),
                   "think_start": int(e["think_start"])}
            if term == "budget_forced":
                # independent review 825d31c6 F2: the budget stop is a policy-conditioned target; the training row replaces the
                # frozen cue by the plain closure (budget_closure "plain") and keeps the cue-conditioned answer
                lab.update(budget_closure=e.get("budget_closure", "plain"), cue_replaced=e.get("budget_closure", "plain") == "plain",
                           answer_regenerated=False)
            rec["labels"].append(lab)
            if newline_ids:
                cands = TM.candidate_stops(e["ids"], e["think_start"], e["verified_stop"], newline_ids, min_gap)
                rec["labels"].append({"source": "heuristic", "kind": "candidate_stops", "positions": cands,
                                      "min_gap": min_gap, "used_as_label": False})
            rec["seq_ids_sha256"] = TM.ids_sha(e["ids"])
            rec["n_tokens"] = len(e["ids"])
        # eligibility for teacher scoring / the pilot: verified, observed stop, within the trained length
        if term == "error":
            rec["reasons"].append("generation_error")
        elif term == "no_close":
            rec["reasons"].append("no_closure")
        if x is None and term in OBSERVED:
            rec["reasons"].append("ungraded")
        elif x is not None and not rec["passed"]:
            rec["reasons"].append("failed_verification")
        if e is None and rec["passed"]:
            rec["reasons"].append("not_in_pool")
        if e is not None and max_tokens is not None and len(e["ids"]) > max_tokens:
            rec["reasons"].append("too_long")
        # Phase 5.8 defect S4: the answer phase hit its token cap (drivers.accounting finish "answer_cap"), so the
        # answer never reached its own end-of-turn. Even if the extracted program passed, the row's answer span is
        # truncated and would teach a capped ending; such rows are never eligible (pass or fail).
        if term in OBSERVED and s.get("finish") == ANSWER_CAP:
            rec["reasons"].append("answer_truncated")
        rec["eligible"] = e is not None and not rec["reasons"]
        ledger.append(rec)
    extra = sorted(set(by_ex) - seen)
    if extra:
        raise TraceError(f"pool examples without a rollout in this ledger: {extra[:3]}")
    summary = summarise(ledger)
    if planned is not None:          # independent review 825d31c6 F7: attempts cut off by the wall cap are censored, not dropped
        done = {r["problem_id"] for r in ledger}
        extra_p = sorted(done - set(planned))
        if extra_p:
            raise TraceError(f"rollouts for unplanned problems: {extra_p[:3]}")
        summary["planned_problems"] = len(set(planned))
        summary["unstarted_or_censored"] = sorted(set(planned) - done)
    summary.update(kind=LEDGER_KIND, synthetic=bool(synthetic), provenance=provenance,
                   run_identity_sha256=_sha(run_identity), verification_scope=VERIFICATION_SCOPE,
                   reasoning_validated=False, ledger_sha256=ledger_sha256(ledger))
    summary["self_digest"] = _sha({k: v for k, v in summary.items() if k != "self_digest"})
    return ledger, summary


def seal_summary(summary: dict) -> dict:
    summary = {k: v for k, v in summary.items() if k != "self_digest"}
    summary["self_digest"] = _sha(summary)
    return summary


def ledger_sha256(ledger) -> str:
    return _sha(ledger)


def summarise(ledger) -> dict:
    """Counts over EVERY rollout (the denominator is attempts, not survivors)."""
    term = Counter(r["observed_termination"] for r in ledger)
    graded = [r for r in ledger if r["passed"] is not None]
    by_term = {}
    for t in ("natural_close", "budget_forced"):
        g = [r for r in graded if r["observed_termination"] == t]
        by_term[t] = {"graded": len(g), "passed": sum(r["passed"] for r in g)}
    probs = sorted({r["problem_id"] for r in ledger})
    solved = sorted({r["problem_id"] for r in ledger if r["passed"]})
    return {"rollouts": len(ledger), "problems": len(probs), "termination": dict(sorted(term.items())),
            "graded": len(graded), "passed": sum(bool(r["passed"]) for r in graded), "by_termination": by_term,
            "problems_solved": len(solved), "eligible": sum(r["eligible"] for r in ledger),
            "reasons": dict(sorted(Counter(x for r in ledger for x in r["reasons"]).items())),
            "verdicts": dict(sorted(Counter(r["verification"]["verdict"] for r in ledger if r["verification"]).items())),
            "think_tokens_all": _quantiles([r["think_tokens"] for r in ledger if r["think_tokens"] is not None]),
            "think_tokens_natural": _quantiles([r["think_tokens"] for r in ledger
                                                if r["observed_termination"] == "natural_close"]),
            "think_tokens_eligible": _quantiles([r["think_tokens"] for r in ledger if r["eligible"]]),
            "heuristic_candidates_eligible": _quantiles([len(l["positions"]) for r in ledger if r["eligible"]
                                                         for l in r["labels"] if l["source"] == "heuristic"])}


def verify_summary(summary: dict, ledger) -> None:
    body = {k: v for k, v in summary.items() if k != "self_digest"}
    if _sha(body) != summary.get("self_digest"):
        raise TraceError("trace summary self_digest does not verify (edited)")
    if summary.get("ledger_sha256") != ledger_sha256(ledger):
        raise TraceError("trace summary was made for another ledger")


def candidate_rows(pool, ledger, roles: dict | None = None) -> list:
    """Eligible verified traces -> screen-pool / kd_pilot_split candidate rows, stop metadata kept (STOP_FIELDS),
    plus the label source. roles: {problem_id: "train" | "val"} (default train)."""
    ok = {r["trace_id"]: r for r in ledger if r["eligible"]}
    out = []
    for e in pool:
        r = ok.get(e["example_id"])
        if r is None:
            continue
        out.append({"example_id": e["example_id"], "problem_id": e["problem_id"], "ids": e["ids"],
                    "score_from": e["score_from"], "split": "train", "role": (roles or {}).get(e["problem_id"], "train"),
                    "prompt_len": e["prompt_len"], "think_start": e["think_start"], "verified_stop": e["verified_stop"],
                    "stop_kind": e["stop_kind"], "close_pos": e["close_pos"], "answer_ids": e["answer_ids"],
                    "label_source": "observed", "observed_termination": r["observed_termination"],
                    "row_provenance": "student_rollout", "trace_id": r["trace_id"],
                    "budget_closure": e.get("budget_closure")})
    return out


def check_student_rows(rows, ledger) -> list:
    """Problems that would let a non-student or unverified row pass as an Option B row (empty = fine)."""
    from .termination import ids_sha
    led = {r["trace_id"]: r for r in ledger}
    bad = []
    for x in rows:
        r = led.get(x.get("trace_id"))
        if x.get("row_provenance") != "student_rollout" or r is None:
            bad.append(f"{x.get('example_id')}: not a ledgered student rollout")
        elif not r["eligible"]:
            bad.append(f"{x['example_id']}: ledger marks it ineligible {r['reasons']}")
        elif x.get("label_source") not in LABEL_SOURCES:
            bad.append(f"{x['example_id']}: unknown label source {x.get('label_source')}")
        elif r["seq_ids_sha256"] != ids_sha(x["ids"]):
            bad.append(f"{x['example_id']}: ids differ from the ledgered trace")
        elif x.get("problem_id") != r["problem_id"]:
            bad.append(f"{x['example_id']}: problem differs from the ledgered trace")
        else:
            obs = [l for l in r["labels"] if l["source"] == "observed"]
            if (not obs or obs[0]["position"] != x.get("verified_stop") or obs[0]["think_start"] != x.get("think_start")
                    or x.get("observed_termination") != r["observed_termination"]):
                bad.append(f"{x['example_id']}: stop fields differ from the ledgered observed stop")
    return bad
