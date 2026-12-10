"""Candidate screening for training AND validation rows (Phase 5.1): provenance, held-out isolation, train/val
separation and hidden-material leakage in one fail-closed pass, with the public-statement-example policy of
docs/KD_H4_PLAN.md section 9 (verlx_harness/kd/leakage.py) wired in. tools/kd_pilot.py screen-pool is the CLI.

Every candidate row ({example_id, problem_id, ids, score_from, role?}) ends in exactly one category:
  accepted                               passes every rule below under the chosen policy
  rejected:heldout_overlap               problem id, Codeforces key or contest shared with a held-out candidate
  rejected:train_val_overlap             the problem has both train and val rows (val must be problem-disjoint)
  rejected:leak_prompt|leak_response|leak_both|leak_boundary
                                         13-gram / verbatim hit on the problem's hidden material (after the strip
                                         when policy == "strip"); the suffix says where (statement, model text,
                                         both, or only across their boundary)
  rejected:public_example_only           policy "keep" only: every hit is one of the problem's own public examples
                                         (the ~15% of H4 prep). Kept OUT under "keep"; the report says how many
                                         "strip" would admit and how many it would leave unresolved (emptied)
  unresolved:malformed                   missing / ill-typed fields or an unknown role
  unresolved:no_provenance               problem id not in the pinned training-source manifest pool
  unresolved:licence                     the source's declared licence is not on dataset.ALLOWED_LICENSES
  unresolved:content_mismatch            the row's text is not bound to its problem id: the problems file must give
                                         the statement, its digest must reproduce the manifest's content_sha256 for
                                         this id, and the decoded prompt must contain it verbatim (independent review 61aca2e6 item 2;
                                         surrounding whitespace excepted: chat templates trim the user turn)
  unresolved:no_hidden_material          no hidden material for the problem and no "hidden_schema": "none"
  unresolved:public_example_only_emptied policy "strip": every hidden string was a public example, so nothing is
                                         left to screen against (independent review c4d61a00 High 2): never cleared
Rejected and unresolved rows are never cleared, so no consumer (select, seqs, teacher score, resolve, kd_train
train incl. --val) can use them: each one calls Clearance.require. Policy "strip" is opt-in; "keep" (strict,
the H4 behaviour) is the default. A public example embedded inside a longer private test still trips the
screen (conservative; independent review c4d61a00 High 2 point 1). Nothing here reads the sealed held-out content: the
held-out procedure holds ids, Codeforces keys, contest ids and hashes only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import dataset as D, leakage as LK, termination as TM

POLICIES = ("keep", "strip")
ROLES = ("train", "val")
CATEGORIES = ("accepted", "rejected:heldout_overlap", "rejected:train_val_overlap", "rejected:leak_prompt",
              "rejected:leak_response", "rejected:leak_both", "rejected:leak_boundary",
              "rejected:public_example_only", "unresolved:malformed", "unresolved:no_provenance",
              "unresolved:licence", "unresolved:content_mismatch", "unresolved:no_hidden_material", "unresolved:public_example_only_emptied")


class ScreenError(RuntimeError):
    pass


def _self_digest(obj: dict) -> str:
    """The manifests' own rule (kd-tools write_manifests.py): sha256 of dataset.canon (sorted keys, compact,
    UTF-8, ensure_ascii False) of the object without its self_digest."""
    return hashlib.sha256(D.canon({k: v for k, v in obj.items() if k != "self_digest"})).hexdigest()


def load_source_manifest(path, expected_self_digest: str, pool: str = "T1") -> dict:
    """item_id -> {canon_key, content_sha256, source, licence} from the pinned TRAIN_SOURCE_MANIFEST (ids and
    hashes only). Refuses an edited manifest or one other than the pinned digest."""
    m = json.loads(Path(path).read_text())
    got = _self_digest(m)
    if m.get("self_digest") != got or got != expected_self_digest:
        raise ScreenError(f"{path}: source manifest self_digest {got} is not the pinned {expected_self_digest}")
    if pool not in m.get("pools", {}):
        raise ScreenError(f"{path}: no pool {pool}")
    items = m["pools"][pool]["items"]
    ids_sha = hashlib.sha256(json.dumps(sorted(i["item_id"] for i in items)).encode()).hexdigest()
    out = {}
    for it in items:
        src = it["item_id"].split(":", 1)[0]
        lic = (m.get("candidates", {}).get(src, {}).get("licence", {}) or {}).get("spdx_declared")
        out[it["item_id"]] = {"canon_key": it.get("canon_key"), "content_sha256": it.get("content_sha256"),
                              "source": src, "licence": lic}
    return {"items": out, "pool": pool, "self_digest": got, "ids_sha256": ids_sha}


def load_heldout(path, expected_self_digest: str) -> dict:
    """Held-out candidate pool -> ids, Codeforces keys and contest ids (the exclusion superset of the sealed draw)."""
    h = json.loads(Path(path).read_text())
    got = _self_digest(h)
    if h.get("self_digest") != got or got != expected_self_digest:
        raise ScreenError(f"{path}: held-out procedure self_digest {got} is not the pinned {expected_self_digest}")
    items = h["candidate_pool"]["items"]
    return {"ids": {i["item_id"] for i in items}, "canon_keys": {i["canon_key"] for i in items if i.get("canon_key")},
            "contests": {str(i["contest_id"]) for i in items if i.get("contest_id")}, "self_digest": got,
            "n": len(items)}


def content_sha256(item_id: str, canon_key, statement: str) -> str:
    """The manifests' content digest (kd-tools select_and_screen.item_hash)."""
    return hashlib.sha256(D.canon({"item_id": item_id, "canon_key": canon_key,
                                   "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest()})).hexdigest()


def statements_of(rows) -> dict:
    """problem id -> statement text, from the problems file's "statement" field (absent -> content_mismatch)."""
    return {(r.get("question_id") or r["problem_id"]): r["statement"] for r in rows if isinstance(r.get("statement"), str)}


def _contest(canon_key) -> str | None:
    """cf:1101/A -> 1101."""
    if not canon_key or not str(canon_key).startswith("cf:") or "/" not in canon_key:
        return None
    return canon_key[3:].split("/", 1)[0]


def public_material(rows) -> dict:
    """problem id -> public example strings, in BOTH serialisations kd_pilot.hidden_material uses for hidden tests
    (json.dumps(test, sort_keys=True) and each field value except testtype), so the JSON form of a public example
    is stripped too (leakage.py serialisation caveat). Sources: `public_tests` as a list of {input, output} or the
    CodeContests {input: [...], output: [...]} form; LiveCodeBench-style rows (private_test_cases) take the first
    n_public parsed tests."""
    pub = {}
    for r in rows:
        if "private_test_cases" in r:
            from verlx_harness.graders import lcb
            p = lcb.parse_problem(r)
            pid, tests = p["question_id"], p["tests"][:p["n_public"]]
        else:
            pid = r.get("question_id") or r["problem_id"]
            t = r.get("public_tests") or []
            if isinstance(t, dict):
                if len(t.get("input", [])) != len(t.get("output", [])):
                    raise ScreenError(f"{pid}: public_tests input / output lengths differ (no silent truncation)")
                t = [{"input": i, "output": o} for i, o in zip(t.get("input", []), t.get("output", []))]
            tests = list(t)
        s = pub.setdefault(pid, [])
        s += [json.dumps(t, sort_keys=True) for t in tests]
        s += [str(v) for t in tests for k, v in (t.items() if isinstance(t, dict) else [("x", t)]) if k != "testtype"]
    return pub


def apply_policy(hidden: dict, public: dict, policy: str) -> tuple:
    """(hidden material to screen against, strip record). "keep": unchanged; "strip": leakage.strip_public_examples."""
    if policy not in POLICIES:
        raise ScreenError(f"public-example policy must be one of {POLICIES}")
    if policy == "keep":
        return hidden, {"public_examples_removed": {}, "emptied_by_public_examples": []}
    filtered, removed = LK.strip_public_examples(hidden, {p: v for p, v in public.items() if p in hidden})
    return filtered, LK.strip_report(hidden, filtered, removed)


def _hit(guard, pid, text) -> bool:
    try:
        guard.check(pid, text, "screen")
        return False
    except TM.LeakageError:
        return True


def _where(guard, pid, decode, ids, score_from) -> str | None:
    if not _hit(guard, pid, decode(ids)):
        return None
    p, r = _hit(guard, pid, decode(ids[:score_from])), _hit(guard, pid, decode(ids[score_from:]))
    return "both" if p and r else "prompt" if p else "response" if r else "boundary"


def _well_formed(r) -> bool:
    try:
        ok = (isinstance(r["example_id"], str) and isinstance(r["problem_id"], str) and isinstance(r["ids"], list)
              and all(isinstance(i, int) for i in r["ids"]) and isinstance(r["score_from"], int)
              and 1 <= r["score_from"] < len(r["ids"]) and r.get("role", "train") in ROLES)
    except (KeyError, TypeError):
        return False
    return ok


def partition(cands, hidden: dict, public: dict, decode, policy: str, provenance: dict, heldout: dict,
              declared_none=(), statements: dict | None = None) -> tuple:
    """(accepted rows, report). Pure: no file I/O. `decode` maps ids -> text exactly as the clearance screen does."""
    if policy not in POLICIES:
        raise ScreenError(f"public-example policy must be one of {POLICIES}")
    declared_none = set(declared_none)
    screened, strip = apply_policy(hidden, public, policy)
    emptied = set(strip["emptied_by_public_examples"])
    g_policy = TM.LeakageGuard(screened)
    g_strip, strip_emptied = None, set()
    if policy == "keep":                      # only to label public-example-only rejections; never admits a row
        s_hidden, s_rec = apply_policy(hidden, public, "strip")
        g_strip, strip_emptied = TM.LeakageGuard(s_hidden), set(s_rec["emptied_by_public_examples"])
    roles = {}
    for r in cands:
        if _well_formed(r):
            roles.setdefault(r["problem_id"], set()).add(r.get("role", "train"))
    seen, cat_of, accepted, keep_emptied = set(), [], [], []
    items = provenance["items"]
    for r in cands:
        if not _well_formed(r) or r["example_id"] in seen:          # a duplicate id is never screened twice
            eid = str(r.get("example_id")) if isinstance(r, dict) else "?"
            cat_of.append((eid + (" (duplicate)" if eid in seen else ""), "unresolved:malformed",
                           r.get("problem_id") if isinstance(r, dict) else None,
                           r.get("role", "train") if isinstance(r, dict) else "train"))
            continue
        seen.add(r["example_id"])
        pid, role = r["problem_id"], r.get("role", "train")
        prov = items.get(pid)
        if prov is None:
            c = "unresolved:no_provenance"
        elif prov["licence"] not in D.ALLOWED_LICENSES:
            c = "unresolved:licence"
        elif (pid not in (statements or {})
              or content_sha256(pid, prov["canon_key"], statements[pid]) != prov["content_sha256"]
              or not statements[pid].strip()
              or statements[pid].strip() not in decode(r["ids"][:r["score_from"]])):   # templates trim the turn
            c = "unresolved:content_mismatch"
        elif (pid in heldout["ids"] or prov["canon_key"] in heldout["canon_keys"]
              or _contest(prov["canon_key"]) in heldout["contests"]):
            c = "rejected:heldout_overlap"
        elif len(roles[pid]) > 1:
            c = "rejected:train_val_overlap"
        elif not hidden.get(pid) and pid not in declared_none:
            c = "unresolved:no_hidden_material"
        elif pid in emptied:
            c = "unresolved:public_example_only_emptied"
        else:
            w = _where(g_policy, pid, decode, r["ids"], r["score_from"])
            if w is None:
                c = "accepted"
            elif g_strip is not None and (pid in strip_emptied
                                          or _where(g_strip, pid, decode, r["ids"], r["score_from"]) is None):
                c = "rejected:public_example_only"           # every hit is one of the problem's public examples
                if pid in strip_emptied:
                    keep_emptied.append(r["example_id"])     # ...but "strip" would leave it unresolved, not accepted
            else:
                c = f"rejected:leak_{w}"
        cat_of.append((r["example_id"], c, pid, role))
        if c == "accepted":
            accepted.append(r)
    counts = {c: 0 for c in CATEGORIES}
    by_role = {role: {c: 0 for c in CATEGORIES} for role in ROLES}
    problems = {c: set() for c in CATEGORIES}
    for _, c, pid, role in cat_of:
        counts[c] += 1
        by_role[role if role in ROLES else "train"][c] += 1
        problems[c].add(str(pid))
    total = len(cands)
    counts_poe = counts["rejected:public_example_only"]
    rep = {"policy": policy, "n_candidates": total,
           "n_accepted": counts["accepted"],
           "n_rejected": sum(v for k, v in counts.items() if k.startswith("rejected:")),
           "n_unresolved": sum(v for k, v in counts.items() if k.startswith("unresolved:")),
           "counts": counts, "counts_by_role": by_role,
           "problems_by_category": {c: len(problems[c]) for c in CATEGORIES},
           "example_ids_by_category": {c: sorted(e for e, k, _, _ in cat_of if k == c) for c in CATEGORIES},
           "strip": {"public_examples_removed_total": sum(strip["public_examples_removed"].values()),
                     "emptied_by_public_examples": strip["emptied_by_public_examples"]},
           # policy "keep": public-example-only rejections that "strip" would ADMIT (the rest it leaves unresolved)
           "public_example_only_admissible_under_strip": counts_poe - len(keep_emptied),
           "public_example_only_emptied_under_strip": sorted(keep_emptied),
           "provenance": {"pool": provenance["pool"], "manifest_self_digest": provenance["self_digest"],
                          "pool_ids_sha256": provenance["ids_sha256"]},
           "heldout": {"procedure_self_digest": heldout["self_digest"], "n_candidates": heldout["n"]}}
    if rep["n_accepted"] + rep["n_rejected"] + rep["n_unresolved"] != total:
        raise ScreenError("screen accounting does not add up")                 # every row in exactly one category
    return accepted, rep
