"""Teacher-signal coverage for the real-teacher calibration pilot (Phase 5.3; independent review a1946c4c B3).

Every row the pilot reads teacher scores for must have exactly one compatible signal BEFORE any GPU is allocated:
    fit rows       D1 (pass 1, key = example_id) and D2 (pass 2 '<id>-d2' for teacher-ranked stops, else pass 1)
    dev rows       pass 1, key = example_id (the step-0 and every later dev check of D1 / D2 reads them)
    sentinel rows  pass 1, key = example_id (every sentinel check of D1 / D2 probes them)
Arm S reads no teacher signal.

build_manifest() writes the signal manifest: per required row its role, key, store, ledger content hash, input
(token) hash and position count, the provenance of every store (teacher revision, tokenizer, k, close id, vocab),
the binding to the exact dataset manifest, and a self_digest. preflight() re-derives all of it from the stores and
the rows and refuses (SignalError, with every problem listed) on: a schema or self-digest mismatch, a manifest bound to
another dataset, a missing or duplicated signal (a key in two stores, or two ledger lines for one key), a record whose
token hash, positions, sequence length, normalisation (top-k mass in (0, 1] and equal to the sum of the top-k
probabilities, sorted non-positive log-probs) or finiteness is wrong (scorestore.get -> teacher.validate_scores), an
incompatible tokenizer or provenance, and, for a real run, any store that is synthetic, mock, an H4 placeholder or a
source corpus. Mock signals (mock_store) are labelled as such in the store manifest and in the signal manifest; a real
preflight refuses them, so a mock can never be represented as teacher output.

Scoring statistics (STATISTICS, check_statistic): what the teacher interface must provide for a statistic to be
computed, checked against the stores that exist. "topk_mass_k64" is the frozen calibration input (sum of the stored
top-64 probabilities per position). "top20_mass" is a PROPOSAL: it is the sum of the first 20 of the stored, sorted
full-vocabulary log-probabilities, so it exists only for a backend that returns normalised full-vocabulary log-probs
with k >= 20 (the local streamed FP8 runner does; a hosted API that returns a renormalised or truncated top-N list
does not). Using it in an acceptance rule is an owner amendment of the frozen calibration rule.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA = 1
MOCK_LABEL = "MOCK TEACHER SIGNALS: produced by a tiny random CPU model for engineering tests; NOT teacher outputs"
ROLES = ("fit", "dev", "sentinel")
# backend -> what it returns (docs/kd_phase5_3_20261029/TEACHER_STATISTIC.md)
BACKENDS = {
    "local-fp8-stream": {"full_vocab_logprobs": True, "max_k": None, "allowed_for_training": True,
                         "note": "tools/kd_teacher.py score: full-vocabulary softmax per position, top-k stored"},
    "mock-cpu": {"full_vocab_logprobs": True, "max_k": None, "allowed_for_training": False,
                 "note": "tiny random CPU model (tests and dry runs only)"},
    "hosted-api": {"full_vocab_logprobs": False, "max_k": 20, "allowed_for_training": False,
                   "note": "this project's hosted teacher endpoint: a capped top-log-prob list whose normalisation is "
                           "not verifiable here, under terms that forbid distillation (project record); never a pilot "
                           "backend. Not a claim about every API"},
}
STATISTICS = {
    "topk_mass_k64": {"min_k": 64, "exact_k": 64, "needs_full_vocab": True, "status": "FROZEN calibration input "
                      "(CALIBRATION_RULES min_median_topk_mass on the stored topk_mass)"},
    "top20_mass": {"min_k": 20, "needs_full_vocab": True, "status": "PROPOSED (Phase 5.3); reported only"},
    "target_nll": {"min_k": 1, "needs_full_vocab": True, "status": "PROPOSED alternative: teacher NLL of the "
                   "verified target token (stored target_logp); reported only"},
}


class SignalError(RuntimeError):
    def __init__(self, problems):
        self.problems = list(problems) if isinstance(problems, (list, tuple)) else [str(problems)]
        super().__init__("; ".join(self.problems[:8]) + (f" (+{len(self.problems) - 8} more)"
                                                          if len(self.problems) > 8 else ""))


def _digest(d: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "self_digest"}, sort_keys=True,
                                     default=str).encode()).hexdigest()


def sign(d: dict) -> dict:
    return dict(d, self_digest=_digest(d))


def store_manifest_sha256(root) -> str:
    return hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()


def is_mock(manifest: dict) -> bool:
    return bool(manifest.get("synthetic") or manifest.get("mock_teacher") or manifest.get("h4_placeholder")
                or manifest.get("source_corpus"))


def required_signals(fit, dev, sentinel, d2=None) -> list:
    """[(role, example_id, key, ids, score_from)] every teacher arm of the pilot reads. d2: the D2 arm rows (same ids
    as fit, possibly shortened; a teacher-ranked stop is scored in pass 2 under '<id>-d2')."""
    out = [("fit", e["example_id"], e["example_id"], e["ids"], int(e["score_from"])) for e in fit]
    for e in d2 or []:            # the key kd_train's teacher() reads; an unshortened row must equal its pass-1 tokens
        key = e["example_id"] + ("-d2" if e.get("stop_kind") == "teacher_ranked" else "")
        out.append(("fit-d2", e["example_id"], key, e["ids"], int(e["score_from"])))
    out += [("dev", e["example_id"], e["example_id"], e["ids"], int(e["score_from"])) for e in dev]
    out += [("sentinel", e["example_id"], e["example_id"], e["ids"], int(e["score_from"])) for e in sentinel]
    return out


def _ledger_counts(root) -> dict:
    """Ledger lines per key, read raw (ScoreStore keeps only the last line of a key, which would hide a duplicate)."""
    counts = {}
    p = Path(root) / "done.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    k = json.loads(line)["id"]
                except (ValueError, KeyError):
                    continue
                counts[k] = counts.get(k, 0) + 1
    return counts


def qualification_record(report_path) -> dict:
    """What a real scoring run binds into its store manifest (tools/kd_teacher.py score --require-qual; Phase 5.6):
    the sha256 of the J-T1 report file, its pre-registration digest and qualification identity."""
    raw = Path(report_path).read_bytes()
    rep = json.loads(raw)
    return {"report_sha256": hashlib.sha256(raw).hexdigest(), "prereg_sha256": rep.get("prereg_sha256"),
            "qual_identity": rep.get("qual_identity"), "schema": rep.get("schema")}


def qualification_binding_problems(stores, report_sha256) -> list:
    """Real runs: every store must record the qualification it was scored under (manifest "qualification"), and
    that record must name exactly the report this run was given. Missing digest, or a different one, is refused.
    stores: ScoreStore objects, or {name: store manifest}."""
    if not report_sha256:
        return ["no J-T1 qualification report digest was given for this real run"]
    out = []
    items = stores.items() if isinstance(stores, dict) else [(Path(st.root).name, st.manifest) for st in stores]
    for name, m in items:
        q = m.get("qualification") or {}
        if not q.get("report_sha256"):
            out.append(f"store {name}: records no qualification report digest (scored without a bound J-T1 report)")
        elif q["report_sha256"] != report_sha256:
            out.append(f"store {name}: scored under qualification report {q['report_sha256'][:12]}, "
                       f"this run was given {report_sha256[:12]}")
    return out


def _provenance(st) -> dict:
    m, t = st.manifest, st.manifest.get("teacher") or {}
    return {"root_name": Path(st.root).name, "manifest_sha256": store_manifest_sha256(st.root), "k": int(m["k"]),
            "close_id": int(m["close_id"]), "vocab_size": int(m["vocab_size"]), "mock": is_mock(m),
            "label": m.get("label"), "backend": m.get("backend", "mock-cpu" if is_mock(m) else "unknown"),  # L12
            "teacher_revision": t.get("revision"), "tokenizer_sha256": t.get("sha256:tokenizer.json"),
            "input_set_sha256": m.get("input_set_sha256"), "code_commit": m.get("code_commit")}


def build_manifest(stores, fit, dev, sentinel, d2=None, dataset_binding: dict | None = None,
                   max_tokens: int = 12288) -> dict:
    """The signal manifest (signed). Raises SignalError listing every row it cannot cover."""
    from .dataset import examples_sha256
    req = required_signals(fit, dev, sentinel, d2)
    rep = _scan(stores, req, max_tokens)
    if rep["problems"]:
        raise SignalError(rep["problems"])
    provs = [_provenance(st) for st in stores]
    m = {"schema": SCHEMA, "label": "MOCK" if any(p["mock"] for p in provs) else "REAL",
         "mock_label": MOCK_LABEL if any(p["mock"] for p in provs) else None, "stores": provs,
         "dataset": dict(dataset_binding or {}, fit_examples_sha256=examples_sha256(fit),
                         dev_examples_sha256=examples_sha256(dev), sentinel_examples_sha256=examples_sha256(sentinel),
                         d2_examples_sha256=examples_sha256(d2) if d2 else None),
         "max_tokens": max_tokens, "entries": rep["entries"],
         "coverage": {r: sum(e["role"] == r for e in rep["entries"]) for r in ("fit", "fit-d2", "dev", "sentinel")}}
    return sign(m)


def record_consistency(rec: dict, ids, score_from: int, close_id: int, tol: float = 1e-4,
                       require_close: bool = False) -> list:
    """Checks teacher.validate_scores does not make, on one record against its row (Phase 5.6; empty = consistent):
      positions     integer, exactly score_from - 1 .. len(ids) - 2 in order (contiguity vs score_from)
      p_close       with </think> outside the stored top-k its probability cannot exceed the k-th stored probability
                    (the top-k is the k largest); KL_b's </think> bucket and tail then stay consistent
      target close  where the scored token IS </think>, target_logp and p_close describe the same probability
      close token   (require_close: real pilot rows) exactly one </think> in the scored span, the label the D1 / D2
                    KL_b close bucket is about"""
    import torch
    bad = []
    pos, n = rec["positions"], len(ids)
    if pos.is_floating_point():
        return ["positions are not integers"]
    if not torch.equal(pos.long().cpu(), torch.arange(score_from - 1, n - 1)):
        return [f"positions are not exactly {score_from - 1}..{n - 2} (score_from {score_from})"]
    tid, lp = rec["topk_ids"].long(), rec["topk_logp"].double()
    pc = rec["p_close"].double()
    outside = ~(tid == int(close_id)).any(-1)
    if pos.numel() and (outside & (pc > lp[:, -1].exp() + tol)).any():
        bad.append("p_close exceeds the k-th top-k probability with </think> outside the top-k")
    tgt = torch.as_tensor(list(ids[score_from:]), dtype=torch.long)
    at_close = tgt == int(close_id)
    if at_close.any() and ((rec["target_logp"].double()[at_close].exp() - pc[at_close]).abs() > tol).any():
        bad.append("target_logp at a </think> target differs from p_close")
    if require_close and int(at_close.sum()) != 1:
        bad.append(f"{int(at_close.sum())} </think> tokens in the scored span (exactly one required)")
    return bad


def _scan(stores, req, max_tokens, real: bool = False) -> dict:
    from .scorestore import StoreError, content_sha256, ids_sha256
    from .teacher import TeacherNumericsError
    problems, entries, seen = [], [], {}
    ledgers = [_ledger_counts(st.root) for st in stores]
    for role, eid, key, ids, a in req:
        if (role, key) in seen:
            problems.append(f"{key}: required twice for role {role} (duplicate row id)")
            continue
        seen[(role, key)] = True
        n = len(ids)
        if n > max_tokens:
            problems.append(f"{key}: sequence length {n} > {max_tokens} (the qualified memory path)")
        if not 1 <= a < n:
            problems.append(f"{key}: score_from {a} outside [1, {n})")
            continue
        where = [i for i, st in enumerate(stores) if key in st.done]
        if not where:
            problems.append(f"{key} ({role}): no teacher signal in any store")
            continue
        if len(where) > 1:
            problems.append(f"{key} ({role}): signals in {len(where)} stores (ambiguous source)")
            continue
        st = stores[where[0]]
        # independent review R1 L1: a key re-scored after a corrupted file has several ledger lines; only the LAST counts (the
        # ScoreStore keeps it, and get() verifies that line's file hash). Earlier lines are listed as superseded.
        superseded = ledgers[where[0]].get(key, 1) - 1
        e = st.done[key]
        if e["input_sha256"] != ids_sha256(ids):
            problems.append(f"{key} ({role}): the signal was scored for another token sequence")
            continue
        try:
            rec = st.get(key, ids)                    # file hash + validate_scores (shape, dtype, finite, normalised)
        except (StoreError, TeacherNumericsError) as x:
            problems.append(f"{key} ({role}): {type(x).__name__}: {x}")
            continue
        if rec["positions"].numel() != n - a or int(e["positions"]) != n - a:
            problems.append(f"{key} ({role}): {rec['positions'].numel()} scored positions, the row has {n - a}")
            continue
        if not st.manifest.get("h4_placeholder"):
            bad = record_consistency(rec, ids, a, int(st.manifest["close_id"]), require_close=real)
            if bad:
                problems += [f"{key} ({role}): {x}" for x in bad]
                continue
        meta = {"id": key, "input_sha256": e["input_sha256"], "score_from": str(a)}
        if real and not e.get("content_sha256"):            # independent review 6dac8a15 L15: required for a real run
            problems.append(f"{key} ({role}): ledger entry has no content hash")
            continue
        if e.get("content_sha256") and content_sha256(rec, meta) != e["content_sha256"]:
            problems.append(f"{key} ({role}): record content differs from its ledger content hash")
            continue
        mass = rec["topk_mass"].double()
        entries.append({"role": role, "example_id": eid, "key": key, "store": where[0],
                        "content_sha256": e.get("content_sha256"), "input_sha256": e["input_sha256"],
                        "positions": n - a, "topk_mass_mean": float(mass.mean()), "topk_mass_min": float(mass.min()),
                        **({"superseded_ledger_lines": superseded} if superseded else {})})
    return {"problems": problems, "entries": entries}


def c4check_problems(stores, reports, min_fraction: float = 1.0) -> list:
    """independent review R1 M1: every store needs a passing B-3 c4check report (tools/kd_teacher.py c4check) bound to it: the
    report's store_manifest_sha256 equals the store's manifest digest, it is non-synthetic, not refused, passed under
    both C4 rules, its sample fraction is >= min_fraction (1.0: the sample is the whole scored population), and every
    sampled id is scored in that store with the input hash the report recorded. reports: paths or dicts."""
    out = []
    reps = []
    for r in reports or []:
        reps.append(json.loads(Path(r).read_text()) if not isinstance(r, dict) else r)
    items = [(Path(st.root).name, st) for st in stores]
    for name, st in items:
        msha = store_manifest_sha256(st.root)
        mine = [r for r in reps if r.get("store_manifest_sha256") == msha]
        if not mine:
            out.append(f"store {name}: no c4check report bound to this store (B-3 fidelity re-check, independent review R1 M1)")
            continue
        r = mine[-1]
        smp = r.get("sample") or {}
        dec = r.get("decision") or {}
        if r.get("synthetic") is not False or r.get("refused") is not False or r.get("passed") is not True:
            out.append(f"store {name}: c4check report is synthetic, refused or not passed")
            continue
        if not ((dec.get("v3_rule") or {}).get("pass") and (dec.get("v2_rule") or {}).get("pass")):
            out.append(f"store {name}: c4check report does not pass both C4 rules")
        if float(smp.get("fraction") or 0) < min_fraction:
            out.append(f"store {name}: c4check sample fraction {smp.get('fraction')} < required {min_fraction}")
        ids, hs = smp.get("ids") or [], smp.get("input_sha256") or []
        if not ids or len(ids) != len(hs) or len(ids) != smp.get("n"):
            out.append(f"store {name}: c4check sample record is incomplete")
            continue
        if min_fraction >= 1.0 and smp.get("n") != smp.get("population"):
            out.append(f"store {name}: c4check sampled {smp.get('n')} of {smp.get('population')} (all required)")
        bad = [i for i, h in zip(ids, hs) if (st.done.get(i) or {}).get("input_sha256") != h]
        if bad:
            out.append(f"store {name}: c4check sampled ids not scored in this store as recorded, e.g. {bad[:3]}")
    return out


def preflight(manifest: dict, stores, fit, dev, sentinel, d2=None, *, real: bool, student_tokenizer_sha256=None,
              expect: dict | None = None, dataset_binding: dict | None = None, statistic: str = "topk_mass_k64",
              max_tokens: int = 12288, qualification_report_sha256: str | None = None, c4check_reports=None,
              c4check_fraction: float = 1.0) -> dict:
    """Complete coverage check before training (module doc). expect: {"k", "close_id", "vocab_size", "revision"}.
    qualification_report_sha256: real runs only, required; every store must record exactly this J-T1 report digest.
    c4check_reports: real runs only, required (independent review R1 M1): a passing B-3 c4check report bound to each store
    (c4check_problems); c4check_fraction is the minimum sample fraction (1.0 = every sequence: the pilot).
    Returns a report; raises SignalError with every problem found."""
    from .dataset import examples_sha256
    problems = []
    if manifest.get("schema") != SCHEMA:
        problems.append(f"signal manifest schema {manifest.get('schema')} != {SCHEMA}")
    if manifest.get("self_digest") != _digest(manifest):
        problems.append("signal manifest self_digest does not verify (edited or unsigned)")
    ds = manifest.get("dataset") or {}
    want = dict(dataset_binding or {}, fit_examples_sha256=examples_sha256(fit),
                dev_examples_sha256=examples_sha256(dev), sentinel_examples_sha256=examples_sha256(sentinel),
                d2_examples_sha256=examples_sha256(d2) if d2 else None)
    for k, v in want.items():
        if ds.get(k) != v:
            problems.append(f"signal manifest is bound to another dataset ({k})")
    provs = [_provenance(st) for st in stores]
    if [p["manifest_sha256"] for p in provs] != [p.get("manifest_sha256") for p in manifest.get("stores", [])]:
        problems.append("the stores differ from the stores the signal manifest was built from")
    for p in provs:
        if real and p["mock"]:
            problems.append(f"store {p['root_name']}: synthetic / mock / placeholder signals cannot feed a real run")
        if real and not BACKENDS.get(p["backend"], {}).get("allowed_for_training"):
            problems.append(f"store {p['root_name']}: backend {p['backend']} is not allowed for training")
        for k in ("k", "close_id", "vocab_size"):
            if expect and k in expect and p[k] != expect[k]:
                problems.append(f"store {p['root_name']}: {k} {p[k]} != expected {expect[k]}")
        if real:
            if expect and expect.get("revision") and p["teacher_revision"] != expect["revision"]:
                problems.append(f"store {p['root_name']}: teacher revision {p['teacher_revision']} is not the pinned one")
            if student_tokenizer_sha256 is None or p["tokenizer_sha256"] != student_tokenizer_sha256:
                problems.append(f"store {p['root_name']}: teacher tokenizer differs from the student's")
    if real:
        problems += qualification_binding_problems(stores, qualification_report_sha256)
        problems += c4check_problems(stores, c4check_reports, c4check_fraction)
    if real and manifest.get("label") != "REAL":
        problems.append(f"signal manifest is labelled {manifest.get('label')}, a real run needs REAL")
    if not real and manifest.get("label") != "MOCK" and any(p["mock"] for p in provs):
        problems.append("mock stores in a manifest not labelled MOCK")
    try:
        check_statistic(statistic, provs)
    except SignalError as e:
        problems += e.problems
    req = required_signals(fit, dev, sentinel, d2)
    rep = _scan(stores, req, max_tokens, real=real)
    problems += rep["problems"]
    have = {(e["role"], e["key"]): e for e in manifest.get("entries", [])}
    now = {(e["role"], e["key"]): e for e in rep["entries"]}
    if not rep["problems"]:
        for k, e in now.items():
            m = have.get(k)
            if m is None:
                problems.append(f"{k[1]} ({k[0]}): not in the signal manifest")
            elif (m["content_sha256"], m["input_sha256"], m["store"]) != (e["content_sha256"], e["input_sha256"],
                                                                          e["store"]):
                problems.append(f"{k[1]} ({k[0]}): signal differs from the one the manifest bound")
            elif m.get("superseded_ledger_lines", 0) != e.get("superseded_ledger_lines", 0):
                problems.append(f"{k[1]} ({k[0]}): {e.get('superseded_ledger_lines', 0)} superseded ledger line(s), "
                                f"the manifest bound {m.get('superseded_ledger_lines', 0)} (re-scored since)")
        extra = sorted(set(have) - set(now))
        if extra:
            problems.append(f"{len(extra)} manifest entries for rows the pilot does not use, e.g. {extra[0]}")
    if problems:
        raise SignalError(problems)
    return {"ok": True, "label": manifest["label"], "signal_manifest_sha256": manifest["self_digest"],
            "coverage": {r: sum(e["role"] == r for e in rep["entries"]) for r in ("fit", "fit-d2", "dev", "sentinel")},
            "required": len(req), "statistic": statistic,
            "topk_mass_min": min((e["topk_mass_min"] for e in rep["entries"]), default=None)}


def check_statistic(name: str, provs: list) -> dict:
    """Can every store provide the statistic? Raises SignalError naming why not (never assumes availability)."""
    if name not in STATISTICS:
        raise SignalError([f"unknown teacher-scoring statistic {name!r}; known: {sorted(STATISTICS)}"])
    s, bad = STATISTICS[name], []
    for p in provs:
        b = BACKENDS.get(p.get("backend"))
        if b is None:
            bad.append(f"{name}: store {p.get('root_name')} has unknown backend {p.get('backend')!r}")
            continue
        if s["needs_full_vocab"] and not b["full_vocab_logprobs"]:
            bad.append(f"{name}: backend {p['backend']} does not return normalised full-vocabulary log-probs")
        k = int(p.get("k") or 0)
        if b["max_k"] is not None:
            k = min(k, b["max_k"])
        if k < s["min_k"]:
            bad.append(f"{name}: needs k >= {s['min_k']}, store {p.get('root_name')} has k = {k}")
        elif s.get("exact_k") and k != s["exact_k"]:     # independent review 480fa7d1 F4: a k = 128 store must not pass as m64
            bad.append(f"{name}: the frozen gate is defined at exactly k = {s['exact_k']}, store "
                       f"{p.get('root_name')} has k = {k}")
    if bad:
        raise SignalError(bad)
    return s


def statistic_values(rec: dict, name: str):
    """Per-position values of a supported statistic from one stored record (float64)."""
    import torch
    lp = rec["topk_logp"].double()
    if name == "topk_mass_k64":
        if lp.shape[-1] != 64:
            raise SignalError([f"topk_mass_k64: record has k = {lp.shape[-1]}, the frozen gate needs exactly 64"])
        return rec["topk_mass"].double()
    if name == "top20_mass":
        if lp.shape[-1] < 20:
            raise SignalError([f"top20_mass: record has k = {lp.shape[-1]}"])
        return lp[:, :20].exp().sum(-1)
    if name == "target_nll":
        return -rec["target_logp"].double()
    raise SignalError([f"unknown statistic {name}"])


def statistic_summary(stores, rows, name: str) -> dict:
    """Per-example mean and per-position median of a statistic, and their medians (independent review B16: both aggregations)."""
    import statistics as ST
    from .scorestore import StoreError
    means, medians, by_role = [], [], {}
    for e in rows:
        st = next((s for s in stores if e["key"] in s.done), None)
        if st is None:
            raise StoreError(f"{e['key']}: no signal")
        v = statistic_values(st.get(e["key"], e.get("ids")), name)
        means.append(float(v.mean()))
        medians.append(float(v.median()))
        by_role.setdefault(e.get("role", "all"), []).append(float(v.mean()))
    return {"statistic": name, "n": len(means), "median_of_example_means": ST.median(means) if means else None,
            "median_of_example_medians": ST.median(medians) if medians else None,
            "min_example_mean": min(means) if means else None, "max_example_mean": max(means) if means else None,
            "by_role": {r: {"n": len(v), "median_of_example_means": ST.median(v), "min": min(v), "max": max(v)}
                        for r, v in sorted(by_role.items())},
            "aggregation": "per example: mean (and median) over response positions; then median over examples; "
                           "an unchanged D2 row is a separate fit-d2 entry",
            "finite": all(math.isfinite(x) for x in means + medians)}


def mock_store(root, rows, k: int, close_id: int, vocab: int, seed: int = 7, scorer=None):
    """A store of MOCK signals for CPU tests and dry runs: rows [(key, ids, score_from)] scored by `scorer`
    (default: a tiny random CPU model, tests/kd_fixtures.tiny_student(seed)). Labelled mock in its manifest."""
    from .scorestore import ScoreStore, input_set_sha256
    if scorer is None:
        from tests import kd_fixtures as FX
        from .teacher import reference_scores
        model = FX.tiny_student(seed=seed)
        scorer = lambda seqs: reference_scores(model, seqs, close_id=close_id, k=k)  # noqa: E731
    seqs = [{"id": key, "ids": list(ids), "score_from": int(a)} for key, ids, a in rows]
    man = {"synthetic": True, "mock_teacher": True, "label": MOCK_LABEL, "backend": "mock-cpu",
           "teacher": {"name": f"mock-tiny-student-seed{seed}"}, "k": k, "close_id": int(close_id),
           "vocab_size": int(vocab), "code_commit": "mock", "input_set_sha256": input_set_sha256(seqs),
           "n_sequences": len(seqs)}
    st = ScoreStore(root, man)
    for s, r in zip(seqs, scorer(seqs)):
        st.put(s, r)
    st.close()
    return ScoreStore.open_existing(root)


def arm_required(arm: str, examples, val, sentinel) -> list:
    """The signals ONE kd_train process reads: its training rows (D1: pass-1 keys; D2: the D2 key rule), dev, sentinel."""
    if arm == "S":
        return []
    if arm == "D2":
        req = [r for r in required_signals([], val, sentinel, examples)]
    else:
        req = required_signals(examples, val, sentinel)
    return req


def check_arm_coverage(manifest: dict, stores, arm: str, examples, val, sentinel, *, real: bool,
                       max_tokens: int = 12288, c4check_reports=None, c4check_fraction: float = 1.0) -> dict:
    """kd_train's per-process check (the launcher runs the complete preflight once): the signal manifest verifies, was
    built from exactly these stores, and binds every signal this arm reads, each re-read and re-validated now."""
    problems = []
    if manifest.get("schema") != SCHEMA or manifest.get("self_digest") != _digest(manifest):
        problems.append("signal manifest schema or self_digest does not verify")
    provs = [_provenance(st) for st in stores]
    if [p["manifest_sha256"] for p in provs] != [p.get("manifest_sha256") for p in manifest.get("stores", [])]:
        problems.append("the stores differ from the stores the signal manifest was built from")
    if real and (manifest.get("label") != "REAL" or any(p["mock"] for p in provs)):
        problems.append("mock or unlabelled signals cannot feed a real run")
    req = arm_required(arm, examples, val, sentinel)
    rep = _scan(stores, req, max_tokens, real=real)
    if real and any(p["backend"] != "local-fp8-stream" for p in provs):
        problems.append("a store's backend is not the recorded local-fp8-stream runner (L12)")
    if real:
        problems += c4check_problems(stores, c4check_reports, c4check_fraction)
    problems += rep["problems"]
    have = {(e["role"], e["key"]): e for e in manifest.get("entries", [])}
    for e in rep["entries"]:
        m = have.get((e["role"], e["key"]))
        if m is None or (m["content_sha256"], m["input_sha256"], m["store"]) != (e["content_sha256"],
                                                                               e["input_sha256"], e["store"]):
            problems.append(f"{e['key']} ({e['role']}): not bound by the signal manifest")
        elif m.get("superseded_ledger_lines", 0) != e.get("superseded_ledger_lines", 0):
            problems.append(f"{e['key']} ({e['role']}): superseded ledger lines differ from the signal manifest")
    if problems:
        raise SignalError(problems)
    return {"ok": True, "arm": arm, "signals": len(req), "signal_manifest_sha256": manifest["self_digest"]}
