"""D2 stop-point selection (report section 6).

1. Candidates: reasoning positions t whose token is a newline, spaced >= min_gap tokens apart, strictly before the
   example's verified stop (t_nat = position of the natural </think>, or t_B = the budget point).
2. Teacher ranking: q_T(t) = p_T(</think> | x, y<=t), read from the pass-1 teacher scores at position t. By
   causality that position saw only the prompt and the reasoning prefix y<=t: never hidden tests, verdicts,
   reference solutions or the answer. The top c candidates by q_T are probed in increasing position order.
3. Probe: the frozen student continues from y<=t + close_ids ("</think>\\n\\n") and writes an answer; the
   qualified sandbox verifies it. t* = the earliest probed candidate whose answer passes.
4. Failed probes are premature-closure candidates: logged, never trained on. No pass -> D2 example = D1 example.

LeakageGuard checks the prompt and every teacher/student input against the problem's hidden material (tests,
reference solution) by word 13-gram overlap and refuses on a hit. StopRecord carries every hash needed to audit
a label afterwards.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field


class LeakageError(RuntimeError):
    pass


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def ids_sha(ids) -> str:
    return _sha([int(i) for i in ids])


# ---- 1. candidates ----------------------------------------------------------------------------------------
def candidate_stops(ids, think_start: int, verified_stop: int, newline_ids, min_gap: int = 256,
                    min_reasoning: int = 1) -> list:
    """Positions t (index of the newline token, so the prefix is ids[:t + 1]) with think_start + min_reasoning <=
    t < verified_stop - 1, greedily spaced at least min_gap apart from the left. `verified_stop` is the index where
    the verified closure begins (the natural </think> index, or the budget point)."""
    if not 0 <= think_start < verified_stop <= len(ids):
        raise ValueError(f"bad reasoning span [{think_start}, {verified_stop}) for length {len(ids)}")
    nl = set(int(x) for x in newline_ids)
    out, last = [], None
    for t in range(think_start + min_reasoning, verified_stop - 1):
        if int(ids[t]) in nl and (last is None or t - last >= min_gap):
            out.append(t)
            last = t
    return out


def newline_token_ids(tokenizer) -> list:
    """Every vocabulary id whose decoded text ends with a newline (byte-level BPE merges many, e.g. '):\\n'),
    so a candidate stop is any position that ends a line. The Qwen3.8 tokenizer has "\\n" = 198, "\\n\\n" = 271."""
    out = []
    for i in range(len(tokenizer)):
        t = tokenizer.decode([i])
        if t.endswith("\n"):
            out.append(i)
    return out


QWEN38_IDS = {"think_open": 248068, "think_close": 248069, "im_start": 248045, "im_end": 248046,
              "endoftext": 248044, "newline": 198, "double_newline": 271}   # read from tokenizer.json 2026-10-25


# ---- 2. teacher ranking -----------------------------------------------------------------------------------
def rank_candidates(cands, teacher_rec, c: int = 3) -> dict:
    """q_T(t) from the stored teacher scores; top c by q_T (ties -> earlier), probe order = increasing t.
    teacher_rec None = the no-teacher fallback D2-hard (report section 11, fallback a): every candidate is probed in
    increasing order and t* is the verification-only earliest stop; q is recorded as None."""
    if teacher_rec is None:
        return {"q": {t: None for t in cands}, "ranked": list(cands), "probe_order": list(cands)}
    pos = teacher_rec["positions"].tolist()
    index = {p: i for i, p in enumerate(pos)}
    q = {}
    for t in cands:
        if t not in index:
            raise ValueError(f"candidate {t} not covered by the teacher scores (scored from {pos[0] if pos else None})")
        q[t] = float(teacher_rec["p_close"][index[t]])
    ranked = sorted(cands, key=lambda t: (-q[t], t))
    top = ranked[:c]
    return {"q": q, "ranked": ranked, "probe_order": sorted(top)}


# ---- leakage guard -----------------------------------------------------------------------------------------
_WORD = re.compile(r"\w+|[^\w\s]")


def word_ngrams(text: str, n: int = 13) -> set:
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


class LeakageGuard:
    """hidden: problem_id -> list of hidden strings (test inputs/outputs serialised, reference solutions)."""

    def __init__(self, hidden: dict, n: int = 13, min_chars: int = 24):
        self.n = n
        self.grams = {pid: set().union(*[word_ngrams(h, n) for h in hs]) if hs else set() for pid, hs in hidden.items()}
        self.raw = {pid: [h for h in hs if len(h.strip()) >= min_chars] for pid, hs in hidden.items()}

    def check(self, problem_id: str, text: str, where: str) -> None:
        for h in self.raw.get(problem_id, []):
            if h.strip() and h.strip() in text:
                raise LeakageError(f"{problem_id}: hidden material appears verbatim in {where}")
        hit = word_ngrams(text, self.n) & self.grams.get(problem_id, set())
        if hit:
            raise LeakageError(f"{problem_id}: {len(hit)} hidden {self.n}-gram(s) in {where}, e.g. {' '.join(next(iter(hit)))!r}")


# ---- records ----------------------------------------------------------------------------------------------
@dataclass
class Probe:
    t: int
    q_T: float
    answer_sha256: str
    answer_tokens: int
    verdict: str
    passed: bool
    evidence_sha256: str
    tests_sha256: str
    sandbox_record_sha256: str


@dataclass
class StopRecord:
    example_id: str
    problem_id: str
    seq_ids_sha256: str
    teacher_scores_sha256: str
    verified_stop: int
    stop_kind: str                       # "natural" | "budget"
    candidates: list
    q_T: dict
    probe_order: list
    probes: list = field(default_factory=list)
    t_star: int | None = None
    premature: list = field(default_factory=list)
    unshortened: bool = True
    d2_ids_sha256: str | None = None
    tokens_saved: int = 0
    answerer: dict = field(default_factory=dict)
    code_commit: str = ""
    record_sha256: str = ""

    def seal(self) -> "StopRecord":
        d = asdict(self)
        d.pop("record_sha256")
        self.record_sha256 = _sha(d)
        return self


# ---- 3-4. probing and the D2 example ------------------------------------------------------------------------
def plan_probes(example: dict, teacher_rec: dict, teacher_scores_sha: str, guard: LeakageGuard, decode, *,
                newline_ids, close_ids, c: int = 3, min_gap: int = 256, probe_all: bool = False,
                code_commit: str = "", answerer_desc: dict | None = None) -> tuple:
    """Candidates, teacher ranking and the probe inputs (prefix + closure ids), with leakage checks on the
    prompt, the reasoning and every probe input. Executes nothing. Returns (StopRecord without probes, probes)
    where probes = [(t, prefix_ids)] in increasing t."""
    ids, pid = list(example["ids"]), example["problem_id"]
    guard.check(pid, decode(ids[:example["prompt_len"]]), "prompt")
    guard.check(pid, decode(ids[example["prompt_len"]:example["verified_stop"]]), "reasoning")
    cands = candidate_stops(ids, example["think_start"], example["verified_stop"], newline_ids, min_gap)
    if teacher_rec is None and not probe_all:
        raise ValueError("without teacher scores only the D2-hard fallback (probe_all=True) is defined")
    rk = rank_candidates(cands, teacher_rec, c=len(cands) if probe_all else c)
    rec = StopRecord(example["example_id"], pid, ids_sha(ids), teacher_scores_sha, example["verified_stop"],
                     example["stop_kind"], cands, {str(k): v for k, v in rk["q"].items()}, rk["probe_order"],
                     answerer=answerer_desc or {}, code_commit=code_commit)
    probes = []
    for t in rk["probe_order"]:
        prefix = ids[:t + 1] + list(close_ids)
        guard.check(pid, decode(prefix), f"student probe input at t={t}")
        probes.append((t, prefix))
    return rec.seal(), probes


def d2_sequence(ids, t: int, answer_ids, close_ids, end_ids) -> list:
    """The D2 training sequence for a stop at t: prefix ids[:t+1] + closure + verified answer (+ end of turn).
    One definition, used by resolve_stop and by the leakage screen, so the screened and the trained token
    sequences are the same bytes."""
    new = list(ids[:t + 1]) + list(close_ids) + list(answer_ids)
    if list(end_ids) and new[-len(end_ids):] != list(end_ids):
        new = new + list(end_ids)
    return new


def verify_seal(rec: StopRecord) -> None:
    d = asdict(rec)
    want = d.pop("record_sha256")
    if not want or _sha(d) != want:
        raise ValueError(f"{rec.example_id}: stop record seal does not verify (edited or unsealed)")


def resolve_stop(example: dict, rec: StopRecord, answers: dict, verdicts: dict, guard: LeakageGuard, decode, *,
                 close_ids, end_ids, sequential: bool = True) -> tuple:
    """t* = the earliest probed candidate whose answer passed. answers / verdicts: t -> ids / VerifyResult for the
    probes that were run (sequential probing stops at the first pass, so later t may be absent; batched probing
    answers every probe; both give the same t*). Failed probes before t* are premature-closure candidates."""
    ids, pid = list(example["ids"]), example["problem_id"]
    rec.probes, rec.premature = [], []
    for t in rec.probe_order:
        if t not in verdicts:
            if sequential:
                break
            raise ValueError(f"{example['example_id']}: no verdict for probe t={t}")
        r = verdicts[t]
        if r.verdict == "blocked_isolation":
            raise RuntimeError(f"{example['example_id']}: sandbox qualification lapsed during probing")
        rec.probes.append(asdict(Probe(t, rec.q_T[str(t)], r.answer_sha256, len(answers[t]), r.verdict, r.passed,
                                       r.evidence_sha256, r.tests_sha256, r.sandbox_record_sha256)))
    passing = [p["t"] for p in rec.probes if p["passed"]]
    t_star = min(passing) if passing else None
    rec.premature = [p["t"] for p in rec.probes if not p["passed"] and (t_star is None or p["t"] < t_star)]
    if t_star is None:
        d2 = dict(example)
        rec.unshortened, rec.t_star = True, None
        rec.d2_ids_sha256 = ids_sha(ids)
    else:
        ans = list(answers[t_star])
        new = d2_sequence(ids, t_star, ans, close_ids, end_ids)
        # stop_kind "teacher_ranked" marks a shortened D2 row everywhere downstream; stop_label_source says what chose
        # t*: real teacher q_T, or (no teacher scores, D2-hard fallback) verification alone (Phase 5.4, O-15)
        src = ("teacher_selected_verified" if any(v is not None for v in rec.q_T.values())
               else "verification_only_earliest")
        d2 = dict(example, ids=new, verified_stop=t_star + 1, stop_kind="teacher_ranked", answer_ids=ans,
                  close_pos=t_star + 1, stop_label_source=src)
        rec.t_star, rec.unshortened = t_star, False
        rec.d2_ids_sha256 = ids_sha(new)
        rec.tokens_saved = len(ids) - len(new)
        guard.check(pid, decode(new), "D2 training input")
    d2["score_from"] = example["score_from"]
    return d2, rec.seal()


def select_stop(example: dict, teacher_rec: dict, teacher_scores_sha: str, answerer, verifier, guard: LeakageGuard,
                decode, *, newline_ids, close_ids, end_ids, c: int = 3, min_gap: int = 256, seed: int = 0,
                probe_all: bool = False, code_commit: str = "") -> tuple:
    """Sequential probing (plan -> answer -> verify in increasing t, stop at the first pass; with probe_all every
    candidate is probed). example: {"example_id", "problem_id", "ids", "prompt_len", "think_start",
    "verified_stop", "stop_kind", "score_from"}. Returns (d2_example, StopRecord)."""
    rec, probes = plan_probes(example, teacher_rec, teacher_scores_sha, guard, decode, newline_ids=newline_ids,
                              close_ids=close_ids, c=c, min_gap=min_gap, probe_all=probe_all, code_commit=code_commit,
                              answerer_desc=getattr(answerer, "describe", lambda: {})())
    answers, verdicts = {}, {}
    for t, prefix in probes:
        answers[t] = answerer.answer(prefix, seed=seed)
        verdicts[t] = verifier.verify(example["problem_id"], decode(answers[t]),
                                      candidate_id=f"{example['example_id']}@{t}")
        if verdicts[t].verdict == "blocked_isolation":
            raise RuntimeError(f"{example['example_id']}: sandbox qualification lapsed during probing")
        if verdicts[t].passed and not probe_all:
            break
    return resolve_stop(example, rec, answers, verdicts, guard, decode, close_ids=close_ids, end_ids=end_ids,
                        sequential=not probe_all)


class HFAnswerer:
    """The frozen student writing an answer after a forced closure. Seeded; greedy when temperature is None."""

    def __init__(self, model, max_new_tokens: int, stop_ids, temperature=None, top_p=None, top_k=None, pad_id=0):
        self.model, self.max_new, self.stop = model, int(max_new_tokens), list(stop_ids)
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        self.pad = pad_id
        for p in model.parameters():
            if p.requires_grad:
                raise RuntimeError("the probing student must be frozen")

    def describe(self) -> dict:
        return {"kind": "hf", "max_new_tokens": self.max_new, "stop_ids": self.stop, **self.sampling}

    def answer(self, prefix_ids, seed: int = 0) -> list:
        import torch
        torch.manual_seed(seed)
        x = torch.tensor([list(prefix_ids)])
        kw = dict(max_new_tokens=self.max_new, eos_token_id=self.stop, pad_token_id=self.pad)
        if self.sampling["temperature"] is None:
            kw["do_sample"] = False
        else:
            kw.update(do_sample=True, **{k: v for k, v in self.sampling.items() if v is not None})
        with torch.inference_mode():
            out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
        return out[0, x.shape[1]:].tolist()


# independent review R1 R2 / readiness defect D6: a failed probe is a selected candidate stop whose greedy continuation failed
# verification; it is not shown to be a "false closure" of the teacher. The report key is therefore
# failed_selected_continuations_rate; teacher_false_closure_rate is kept as a DEPRECATED alias with the same value so
# existing readers keep working (new reports and docs must use the new name).
FAILED_SELECTED_KEY = "failed_selected_continuations_rate"
DEPRECATED_ALIASES = {"teacher_false_closure_rate": FAILED_SELECTED_KEY}


def failed_selected_continuations_rate(summary: dict):
    """The rate from a summary written before or after the rename."""
    if FAILED_SELECTED_KEY in summary:
        return summary[FAILED_SELECTED_KEY]
    return summary.get("teacher_false_closure_rate")


def summarise(records) -> dict:
    """Pilot statistics the Nov 5 criteria use: shortening availability and the share of failed selected
    continuations (probes at selected candidate stops whose continuation failed verification)."""
    n = len(records)
    short = [r for r in records if not r.unshortened]
    probes = [p for r in records for p in r.probes]
    fails = [p for p in probes if not p["passed"]]
    rate = len(fails) / len(probes) if probes else None
    return {"examples": n, "shortened": len(short), "shortened_share": len(short) / n if n else 0.0,
            "probes": len(probes), "failed_selected_continuations": len(fails), FAILED_SELECTED_KEY: rate,
            "teacher_false_closure_rate": rate,          # DEPRECATED alias (DEPRECATED_ALIASES); same value
            "tokens_saved_mean": sum(r.tokens_saved for r in short) / len(short) if short else 0.0,
            "premature_total": sum(len(r.premature) for r in records)}
