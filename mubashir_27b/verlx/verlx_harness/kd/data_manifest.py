"""Training-data manifest for verified student traces (Phase 5.6, Agent B). Pure functions; tools/kd_data_manifest.py
is the CLI that reads the sealed SG-1 ledger and writes the manifest.

What the manifest binds, per row (every row the ledger holds, eligible or not):
  provenance        trace id, problem id, rollout (repeat, seed), generation slice and jobs, grade job, verdict, tests
                    and sandbox-record digests, the ledger seal it came from
  tokens            ids sha256 (termination.ids_sha, = ledger seq_ids_sha256 = clearance entry hash), total / prompt /
                    think / answer / scored-position counts, score_from, think span (think_start .. verified_stop)
  termination       observed_termination (natural_close | budget_forced), stop_kind, label_source, budget_closure; the
                    label is re-derived from the ledger's observed label and the token ids (close token at close_pos,
                    verified_stop == close_pos, natural <-> "natural", forced <-> "budget" with the plain closure);
                    a row whose label cannot be re-derived is refused, never relabelled
  role              train | dev (the candidate row's role "val" maps to dev) | excluded (with the reason). Rows of one
                    problem never straddle roles. Frozen evaluation: any row whose problem id, Codeforces key or
                    contest is in the held-out candidate pool is excluded (screening.partition's heldout rule, on the
                    ids / keys / contest ids of the pinned procedure; no held-out content is read)
  duplicates        exact (same ids sha256 or same response-span sha256) and near (word 13-gram containment of the
                    response span between rows of different problems; token-id 13-grams when no tokenizer is given)
  contamination     only through the existing leakage clearance (clearance.ClearanceSet, made by kd_pilot leakcheck /
                    LeakageGuard against each problem's hidden tests): every row must be cleared; hits clear nothing
The manifest is self-digested (sha256 of canonical JSON without self_digest) and verify() re-checks it.
"""
from __future__ import annotations

import hashlib
import json

from . import dataset as D, screening as SC, termination as TM

KIND = "kd-training-data-manifest-v1"
NGRAM = 13
NEAR_THRESHOLD = 0.5              # share of the smaller row's response 13-grams found in the other row


class ManifestError(RuntimeError):
    pass


def digest(obj) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in obj.items() if k != "self_digest"}, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def seal(m: dict) -> dict:
    return dict(m, self_digest=digest(m))


def verify(m: dict) -> None:
    if m.get("kind") != KIND or m.get("self_digest") != digest(m):
        raise ManifestError("data manifest self_digest does not verify (edited or not a data manifest)")
    rows = m["rows"]
    if [r["trace_id"] for r in rows] != sorted(r["trace_id"] for r in rows):
        raise ManifestError("rows are not in canonical (trace id) order")
    roles = {}
    for r in rows:
        if r["role"] != "excluded":
            roles.setdefault(r["problem_id"], set()).add(r["role"])
    split = sorted(p for p, s in roles.items() if len(s) > 1)
    if split:
        raise ManifestError(f"problems in more than one role: {split[:3]}")


# -- termination labels -----------------------------------------------------------------------------------------
def termination_problems(cand: dict, led: dict, close_id: int) -> list:
    """Why the candidate row's stop label is not the ledger's observed one, re-derived from the ids (empty = kept)."""
    bad, ids = [], cand["ids"]
    obs = [x for x in led["labels"] if x["source"] == "observed"]
    term = led["observed_termination"]
    if len(obs) != 1:
        return [f"{len(obs)} observed labels in the ledger"]
    o = obs[0]
    if cand.get("label_source") != "observed" or cand.get("observed_termination") != term or o["kind"] != term:
        bad.append("label source / observed termination differ from the ledger")
    if int(cand["verified_stop"]) != int(o["position"]) or int(cand["think_start"]) != int(o["think_start"]):
        bad.append("stop position / think start differ from the ledger's observed label")
    cp = cand.get("close_pos")
    if cp is None or not 0 <= int(cp) < len(ids) or int(ids[int(cp)]) != int(close_id):
        bad.append("no close token at close_pos")
    elif int(cand["verified_stop"]) != int(cp):
        bad.append("verified_stop is not the close position")
    if not int(cand["score_from"]) <= int(cand["think_start"]) + 1 <= int(cand["verified_stop"]) + 1:
        bad.append("think span outside the scored span")
    n_close = sum(1 for t in ids[int(cand["score_from"]):] if int(t) == int(close_id))
    if n_close != 1:
        bad.append(f"{n_close} close tokens in the response (exactly one required)")
    want = {"natural_close": "natural", "budget_forced": "budget"}.get(term)
    if cand.get("stop_kind") != want:
        bad.append(f"stop_kind {cand.get('stop_kind')} does not match observed {term}")
    if term == "budget_forced" and (cand.get("budget_closure") != "plain" or o.get("cue_replaced") is not True):
        bad.append("budget-forced row without the plain closure replacing the cue")
    if term == "natural_close" and cand.get("budget_closure") is not None:
        bad.append("natural row carries a budget closure")
    return bad


# -- duplicates -------------------------------------------------------------------------------------------------
def _grams(seq, n: int) -> set:
    return {hashlib.blake2b(repr(tuple(seq[i:i + n])).encode(), digest_size=8).digest()
            for i in range(len(seq) - n + 1)}


def duplicates(rows: list, texts: dict | None = None, n: int = NGRAM, threshold: float = NEAR_THRESHOLD) -> dict:
    """rows: [{"trace_id", "problem_id", "ids", "score_from"}]. texts: trace_id -> decoded response text (word 13-grams,
    dataset.words normalisation); without texts, token-id 13-grams of the response span. Pairs are reported in sorted
    order; `near` lists pairs at or above threshold (same-problem pairs are reported separately: they share a family
    by construction and never straddle roles)."""
    rows = sorted(rows, key=lambda r: r["trace_id"])
    by_ids, by_resp = {}, {}
    for r in rows:
        by_ids.setdefault(TM.ids_sha(r["ids"]), []).append(r["trace_id"])
        by_resp.setdefault(TM.ids_sha(r["ids"][int(r["score_from"]):]), []).append(r["trace_id"])
    unit = "word" if texts is not None else "token_id"
    grams = {r["trace_id"]: (_grams(D.words(texts[r["trace_id"]]), n) if texts is not None
                             else _grams([int(i) for i in r["ids"][int(r["score_from"]):]], n)) for r in rows}
    index = {}
    for tid, gs in grams.items():
        for g in gs:
            index.setdefault(g, []).append(tid)
    shared = {}
    for tids in index.values():
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                key = tuple(sorted((tids[i], tids[j])))
                shared[key] = shared.get(key, 0) + 1
    prob = {r["trace_id"]: r["problem_id"] for r in rows}
    pairs = []
    for (a, b), c in sorted(shared.items()):
        m = min(len(grams[a]), len(grams[b]))
        pairs.append({"a": a, "b": b, "shared": c, "containment": round(c / m, 4) if m else 0.0,
                      "same_problem": prob[a] == prob[b]})
    near = [p for p in pairs if p["containment"] >= threshold]
    return {"unit": f"{unit} {n}-gram", "threshold": threshold, "pairs_compared": len(rows) * (len(rows) - 1) // 2,
            "pairs_sharing_any_ngram": len(pairs),
            "max_containment": max((p["containment"] for p in pairs), default=0.0),
            "exact_ids": sorted(sorted(v) for v in by_ids.values() if len(v) > 1),
            "exact_response": sorted(sorted(v) for v in by_resp.values() if len(v) > 1),
            "near": [p for p in near if not p["same_problem"]],
            "near_same_problem": [p for p in near if p["same_problem"]],
            "top_pairs": sorted(pairs, key=lambda p: (-p["containment"], p["a"], p["b"]))[:5]}


# -- held-out exclusion (screening.partition's rule, ids / keys / contests only) ----------------------------------
def heldout_overlap(problem_ids, provenance: dict, heldout: dict) -> dict:
    """problem id -> why it overlaps the held-out candidate pool ([] = clear; None = no provenance)."""
    out = {}
    for pid in sorted(set(problem_ids)):
        prov = provenance["items"].get(pid)
        if prov is None:
            out[pid] = None
            continue
        why = []
        if pid in heldout["ids"]:
            why.append("problem_id")
        if prov["canon_key"] and prov["canon_key"] in heldout["canon_keys"]:
            why.append("canon_key")
        if SC._contest(prov["canon_key"]) in heldout["contests"]:
            why.append("contest")
        out[pid] = why
    return out


# -- rows and roles ---------------------------------------------------------------------------------------------
ROLE_OF = {"train": "train", "val": "dev"}


def build_rows(ledger: list, cands: list, *, close_id: int, grade_job: str, slice_of: dict, slice_jobs: dict,
               overlap: dict, cleared: set) -> tuple:
    """(manifest rows in trace-id order, refusals). One row per ledger rollout."""
    cand = {c["trace_id"]: c for c in cands}
    if len(cand) != len(cands):
        raise ManifestError("duplicate trace id among candidate rows")
    extra = sorted(set(cand) - {r["trace_id"] for r in ledger})
    if extra:
        raise ManifestError(f"candidate rows without a ledger rollout: {extra[:3]}")
    rows, refusals = [], []
    for led in sorted(ledger, key=lambda r: r["trace_id"]):
        tid, pid = led["trace_id"], led["problem_id"]
        v = led.get("verification") or {}
        s = slice_of.get(pid)
        row = {"trace_id": tid, "problem_id": pid, "repeat": led["repeat"], "seed": str(led["seed"]),
               "gen_slice": s, "gen_jobs": slice_jobs.get(s, []), "grade_job": grade_job,
               "observed_termination": led["observed_termination"], "think_tokens": led["think_tokens"],
               "answer_tokens": led["answer_tokens"], "n_prompt_tokens": led["n_prompt_tokens"],
               "verdict": v.get("verdict"), "passed": led["passed"], "tests_sha256": v.get("tests_sha256"),
               "sandbox_record_sha256": v.get("sandbox_record_sha256"), "answer_sha256": v.get("answer_sha256"),
               "reasoning_validated": False, "ledger_eligible": bool(led["eligible"]),
               "ledger_reasons": list(led["reasons"]), "heldout_overlap": overlap.get(pid)}
        c = cand.get(tid)
        reasons = list(led["reasons"])
        if c is not None:
            n, a = len(c["ids"]), int(c["score_from"])
            row.update(example_id=c["example_id"], ids_sha256=TM.ids_sha(c["ids"]),
                       response_ids_sha256=TM.ids_sha(c["ids"][a:]), n_tokens=n, score_from=a,
                       scored_positions=n - a, prompt_len=int(c["prompt_len"]),
                       think_span=[int(c["think_start"]), int(c["verified_stop"])], close_pos=c["close_pos"],
                       answer_len=len(c["answer_ids"]), stop_kind=c["stop_kind"], label_source=c["label_source"],
                       budget_closure=c.get("budget_closure"), candidate_role=c.get("role", "train"),
                       row_provenance=c.get("row_provenance"))
            if row["ids_sha256"] != led.get("seq_ids_sha256"):
                refusals.append(f"{tid}: candidate ids differ from the ledgered sequence")
            if not led["eligible"]:
                refusals.append(f"{tid}: candidate row for an ineligible rollout")
            tp = termination_problems(c, led, close_id)
            if tp:
                refusals.append(f"{tid}: termination label not preserved: {tp}")
            row["termination_label_preserved"] = not tp
            if f"{pid}:{row['ids_sha256']}" not in cleared:
                reasons.append("not_cleared")
            if overlap.get(pid) is None:
                reasons.append("no_provenance")
            elif overlap[pid]:
                reasons.append("heldout_overlap")
        elif led["eligible"]:
            refusals.append(f"{tid}: eligible in the ledger but no candidate row")
        if c is not None and not reasons:
            row["role"] = ROLE_OF.get(row["candidate_role"])
            if row["role"] is None:
                refusals.append(f"{tid}: unknown candidate role {row['candidate_role']}")
        else:
            row["role"] = "excluded"
        row["exclusion_reasons"] = sorted(set(reasons)) if row["role"] == "excluded" else []
        rows.append(row)
    roles = {}
    for r in rows:
        if r["role"] != "excluded":
            roles.setdefault(r["problem_id"], set()).add(r["role"])
    refusals += [f"{p}: rows in roles {sorted(s)} (train / dev must be problem-disjoint)"
                 for p, s in sorted(roles.items()) if len(s) > 1]
    return rows, refusals


def counts(rows: list) -> dict:
    used = [r for r in rows if r["role"] != "excluded"]
    by = lambda key, rs: {k: sum(1 for r in rs if r.get(key) == k) for k in sorted({r.get(key) for r in rs}, key=str)}  # noqa: E731
    return {"rollouts": len(rows), "roles": by("role", rows), "problems_by_role":
            {role: len({r["problem_id"] for r in rows if r["role"] == role}) for role in ("train", "dev")},
            "tokens_by_role": {role: sum(r["n_tokens"] for r in rows if r["role"] == role) for role in ("train", "dev")},
            "scored_positions_by_role": {role: sum(r["scored_positions"] for r in rows if r["role"] == role)
                                         for role in ("train", "dev")},
            "termination_used": by("observed_termination", used), "termination_all": by("observed_termination", rows),
            "exclusion_reasons": {k: sum(k in r["exclusion_reasons"] for r in rows)
                                  for k in sorted({x for r in rows for x in r["exclusion_reasons"]})},
            "heldout_overlap_problems": sorted({r["problem_id"] for r in rows if r["heldout_overlap"]})}


def pilot_shortfall(rows: list, fit: int, dev: int, sentinel: int) -> dict:
    """What the calibration-pilot split (tools/kd_pilot_split.py sizes) still needs beyond these rows."""
    tr = [r for r in rows if r["role"] == "train"]
    dv = [r for r in rows if r["role"] == "dev"]
    return {"need": {"fit": fit, "dev": dev, "sentinel": sentinel},
            "have": {"train_rows": len(tr), "train_problems": len({r["problem_id"] for r in tr}),
                     "dev_rows": len(dv), "dev_problems": len({r["problem_id"] for r in dv})},
            "missing": {"fit_or_sentinel_rows": max(0, fit + sentinel - len(tr)), "dev_rows": max(0, dev - len(dv))},
            "note": "fit, dev and sentinel must be problem- and contest-disjoint; dev rows must come from val-role "
                    "problems (kd_pilot_split). Sentinel rows are train-role rows from contests outside fit and dev."}
