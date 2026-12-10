"""ULTRON reasoning-budget forensics over saved generation traces (P3 readiness, opus, 2026-10-15).

Reads the hf_local generation rows (text + output token ids) of a finished run and, optionally,
its graded results. It never executes model output: code drafts found inside unclosed reasoning are
checked with ast.parse only, which compiles nothing and runs nothing. Whether a draft passes the
hidden tests can only be measured in the qualified sandbox (a separate, owner-approved CPU job).

Every attempt gets exactly one class:

  SUCCESS
  MODEL_CAPABILITY_FAILURE          the model answered and was wrong, or degenerated into a loop
  REASONING_BUDGET_EXHAUSTION       the token cap ended generation while the model was still
                                    reasoning (or still answering), with no loop
  OUTPUT_FORMAT_FAILURE             the model answered but the answer could not be parsed
  INFERENCE_CONFIGURATION_FAILURE   a row-level defect in the inference path (stop token inside the
                                    output, token count mismatch, wrong assistant prefix, error row)

Budget exhaustion is the proximate cause only. Whether the model could have solved the item with
more tokens is a separate question: `corroborate` marks an exhausted attempt `solvable_elsewhere`
when the same model solved the same item in another attempt or another configuration, and
`unresolved` otherwise. Unresolved attempts are not counted as capability failures or as fixable.

Run-level configuration findings (sampling parameters against the vendor guidance, budget against
the context limit, decode speed) are reported by `config_audit`; they are contributing factors, not
per-row classes.
"""
from __future__ import annotations

import ast
import re
import statistics
import zlib

# Qwen3.8 special token ids (ULTRON-Core configs/models/qwen3.8-27b-nf4.json; tokenizer_config.json).
THINK_OPEN, THINK_CLOSE = 248068, 248069
IM_END, ENDOFTEXT = 248046, 248044
STOP_IDS = (IM_END, ENDOFTEXT)

CLASSES = ("SUCCESS", "MODEL_CAPABILITY_FAILURE", "REASONING_BUDGET_EXHAUSTION",
           "OUTPUT_FORMAT_FAILURE", "INFERENCE_CONFIGURATION_FAILURE")

DRAFT = re.compile(r"^BEGIN FILE[ \t]+(\S+)[ \t]*\n(.*?)^END FILE[ \t]*$", re.S | re.M)
HEDGE = re.compile(r"\b(Wait|But|Actually|Alternatively|However|Hmm|maybe|Maybe|double-check)\b")

# Loop detector thresholds. A loop is an exact token cycle covering the tail window, or a tail whose
# 16-grams nearly all occurred earlier. Both thresholds are far from the non-loop rows observed in the
# P3 calibration run (tail repeat fraction <= 0.45 for every row without a cycle).
LOOP_WINDOW = 2048
LOOP_MAX_PERIOD = 1024
LOOP_NGRAM = 16
LOOP_REPEAT_FRACTION = 0.8

# Vendor guidance read from the checkpoint's README.md (Qwen3.8-27B, revision 1d4bf0f2), 2026-10-15.
VENDOR = {
    "source": "Qwen3.8-27B README.md in the checkpoint directory, revision 1d4bf0f2 (read 2026-10-15)",
    "thinking_sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                          "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "instruct_sampling": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                          "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "reasoning_output_tokens": 262144,
    "final_response_tokens": 131072,
    "vendor_swe_eval_max_tokens": 32768,
    "native_context_tokens": 262144,
    "efforts": {"xhigh": "default; adds a system instruction to validate assumptions and consider alternatives",
                "medium": "no system instruction", "low": "adds a system instruction to keep thinking brief"},
}


def tail_period(ids, max_period=LOOP_MAX_PERIOD, window=LOOP_WINDOW):
    """Smallest p <= max_period such that the last `window` ids repeat with period p, else None."""
    t = list(ids[-window:])
    if len(t) < window:
        return None
    for p in range(1, max_period + 1):
        if all(t[i] == t[i - p] for i in range(p, len(t))):
            return p
    return None


def tail_repeat_fraction(ids, n=LOOP_NGRAM, tail=LOOP_WINDOW):
    """Share of positions in the last `tail` ids whose preceding n-gram already occurred earlier."""
    ids = list(ids)
    if len(ids) <= n:
        return 0.0
    start = max(n, len(ids) - tail)
    seen, rep = set(), 0
    for i in range(n, len(ids)):
        g = tuple(ids[i - n:i])
        if i >= start and g in seen:
            rep += 1
        seen.add(g)
    return rep / (len(ids) - start)


def compression_ratio(text: str) -> float:
    b = text.encode()
    return round(len(zlib.compress(b)) / len(b), 4) if b else 1.0


def drafts(reasoning: str) -> list:
    """Complete BEGIN FILE ... END FILE blocks inside the reasoning, with a syntax check for .py files.
    ast.parse only builds a syntax tree; nothing is compiled to bytecode or executed."""
    out = []
    for m in DRAFT.finditer(reasoning):
        path, body = m.group(1), m.group(2)
        ok = None
        if path.endswith(".py"):
            try:
                ast.parse(body)
                ok = True
            except (SyntaxError, ValueError):
                ok = False
        out.append({"path": path, "chars": len(body), "end_char": m.end(), "python_syntax_ok": ok})
    return out


def split_reasoning(row: dict):
    """(reasoning_text, answer_text or None, think_close_index or None) of one generation row."""
    ids = (row.get("meta") or {}).get("output_token_ids") or []
    text = row.get("text") or ""
    k = ids.index(THINK_CLOSE) if THINK_CLOSE in ids else None
    if "</think>" in text:
        reasoning, answer = text.split("</think>", 1)
    else:
        reasoning, answer = text, None
    return reasoning, answer, k


def defects(row: dict) -> list:
    """Row-level inference-path defects. An empty list means the row is internally consistent."""
    meta = row.get("meta") or {}
    ids = meta.get("output_token_ids")
    out = []
    if row.get("finish_reason") == "error" or row.get("error"):
        out.append("error_row")
        return out
    if ids is None:
        return ["no_token_ids"]
    injected = (meta.get("continuation") or {}).get("injected_tokens") or 0   # forced CUE (hf_continue)
    if len(ids) != (row.get("n_output_tokens") or 0) + injected:
        out.append("token_count_mismatch")
    if any(t in STOP_IDS for t in ids[:-1]):
        out.append("stop_token_inside_output")
    if row.get("finish_reason") == "stop" and (not ids or ids[-1] not in STOP_IDS):
        out.append("stop_without_stop_token")
    if row.get("finish_reason") == "length" and ids and ids[-1] in STOP_IDS:
        out.append("length_ending_on_stop_token")
    prefix = meta.get("assistant_prefix")
    if prefix is not None and not (row.get("text") or "").startswith(prefix):
        out.append("text_lacks_assistant_prefix")
    if ids.count(THINK_CLOSE) > 1 or THINK_OPEN in ids:
        out.append("extra_think_tags")
    return out


def analyse_row(row: dict, terminal=None, thinking: bool = True) -> dict:
    """Forensic record of one generation row. `terminal` is the graded terminal, if graded. With
    thinking off the template already closed the think block in the prompt, so the whole output is
    the answer: think_closed is None and think_tokens 0."""
    meta = row.get("meta") or {}
    ids = meta.get("output_token_ids") or []
    n = len(ids)
    stop_tail = 1 if ids and ids[-1] in STOP_IDS else 0
    if thinking:
        reasoning, answer, k = split_reasoning(row)
        think_tokens = k if k is not None else n
        answer_tokens = (n - k - 1 - stop_tail) if k is not None else 0
        closed = k is not None
    else:
        reasoning, k, closed, think_tokens, answer_tokens = "", None, None, 0, n - stop_tail
    period = tail_period(ids) if not closed else None
    rep = tail_repeat_fraction(ids)
    ds = drafts(reasoning)
    first = None
    if ds and reasoning:
        first = round(ds[0]["end_char"] / max(1, len(row.get("text") or "")) * n)   # ESTIMATE (char ratio)
    batch = meta.get("batch") or {}
    rec = {
        "item_id": row["item_id"], "repeat": row.get("repeat"), "finish_reason": row.get("finish_reason"),
        "n_output_tokens": n, "think_closed": closed, "think_tokens": think_tokens,
        "answer_tokens": answer_tokens, "defects": defects(row),
        "loop": {"tail_period": period, "tail_repeat_fraction": round(rep, 4),
                 "degenerate": bool(period is not None or rep >= LOOP_REPEAT_FRACTION)},
        "tail_compression_ratio": compression_ratio((row.get("text") or "")[-6000:]),
        "hedges_per_1k_tokens": round(len(HEDGE.findall(reasoning)) / max(1, n) * 1000, 1),
        "drafts_in_reasoning": len(ds), "drafts_python_syntax_ok": sum(d["python_syntax_ok"] is True for d in ds),
        "first_draft_token_est": first, "wall_s": row.get("wall_s"),
        "tokens_per_s": batch.get("output_tokens_per_s"), "peak_allocated_bytes": batch.get("peak_allocated_bytes"),
        "terminal": terminal,
    }
    rec.update(classify(rec))
    return rec


def classify(rec: dict) -> dict:
    """One class per attempt, from the forensic record (see module docstring)."""
    if rec["defects"]:
        return {"class": "INFERENCE_CONFIGURATION_FAILURE", "subclass": rec["defects"][0]}
    t = rec.get("terminal")
    if t == "success":
        return {"class": "SUCCESS", "subclass": None}
    if rec["finish_reason"] == "length":
        if rec["think_closed"] is None:     # thinking off: the cap ended the answer itself
            if rec["loop"]["degenerate"]:
                return {"class": "MODEL_CAPABILITY_FAILURE", "subclass": "degenerate_loop"}
            return {"class": "REASONING_BUDGET_EXHAUSTION", "subclass": "answer_truncated"}
        if not rec["think_closed"]:
            if rec["loop"]["degenerate"]:
                return {"class": "MODEL_CAPABILITY_FAILURE", "subclass": "degenerate_loop"}
            sub = "draft_in_reasoning" if rec["drafts_in_reasoning"] else "no_draft"
            return {"class": "REASONING_BUDGET_EXHAUSTION", "subclass": sub}
        return {"class": "REASONING_BUDGET_EXHAUSTION", "subclass": "answer_truncated"}
    if t in ("malformed", "no_file_block", "invalid"):
        return {"class": "OUTPUT_FORMAT_FAILURE", "subclass": t}
    if t is None:
        return {"class": None, "subclass": "ungraded"}
    return {"class": "MODEL_CAPABILITY_FAILURE", "subclass": t}


def corroborate(records: list, other_success: dict | None = None) -> None:
    """Mark each REASONING_BUDGET_EXHAUSTION record `solvable_elsewhere` when the same model solved the
    same item in another attempt of this run or in another configuration (`other_success`: item_id ->
    True), else `unresolved`. Mutates the records in place."""
    solved = {r["item_id"] for r in records if r["class"] == "SUCCESS"}
    solved |= {i for i, ok in (other_success or {}).items() if ok}
    for r in records:
        if r["class"] == "REASONING_BUDGET_EXHAUSTION":
            r["capability_evidence"] = "solvable_elsewhere" if r["item_id"] in solved else "unresolved"


def _dist(xs: list) -> dict | None:
    xs = sorted(xs)
    if not xs:
        return None
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "max": xs[-1],
            "mean": round(sum(xs) / len(xs), 1)}


def summarise(records: list, groups: dict | None = None) -> dict:
    """Counts by class, subclass and item group, plus token, loop, draft and timing distributions."""
    groups = groups or {}
    by_class, by_sub, by_group = {}, {}, {}
    for r in records:
        c, s = r["class"], r.get("subclass")
        by_class[c] = by_class.get(c, 0) + 1
        key = f"{c}/{s}" + (f"/{r['capability_evidence']}" if r.get("capability_evidence") else "")
        by_sub[key] = by_sub.get(key, 0) + 1
        g = groups.get(r["item_id"], "all")
        by_group.setdefault(g, {}).setdefault(c, 0)
        by_group[g][c] += 1
    closed = [r for r in records if r["think_closed"] is True]
    trunc = [r for r in records if r["finish_reason"] == "length"]
    return {
        "attempts": len(records), "by_class": by_class, "by_subclass": by_sub, "by_group": by_group,
        "finish_reasons": {f: sum(r["finish_reason"] == f for r in records) for f in ("stop", "length", "timeout", "error")},
        "think_closed": len(closed),
        "success_given_think_closed": [sum(r["class"] == "SUCCESS" for r in closed), len(closed)],
        "think_tokens_when_closed": _dist([r["think_tokens"] for r in closed]),
        "answer_tokens_when_closed": _dist([r["answer_tokens"] for r in closed]),
        "truncated": len(trunc),
        "truncated_degenerate_loops": sum(r["loop"]["degenerate"] for r in trunc),
        "truncated_with_draft": sum(r["drafts_in_reasoning"] > 0 for r in trunc),
        "truncated_with_python_syntax_ok_draft": sum(r["drafts_python_syntax_ok"] > 0 for r in trunc),
        "first_draft_token_est_truncated": _dist([r["first_draft_token_est"] for r in trunc
                                                  if r["first_draft_token_est"] is not None]),
        "tail_repeat_fraction_truncated": _dist([r["loop"]["tail_repeat_fraction"] for r in trunc]),
        "tail_compression_truncated_vs_closed": [
            statistics.median([r["tail_compression_ratio"] for r in trunc]) if trunc else None,
            statistics.median([r["tail_compression_ratio"] for r in closed]) if closed else None],
        "wall_s": _dist([r["wall_s"] for r in records if r["wall_s"] is not None]),
        "tokens_per_s": _dist([r["tokens_per_s"] for r in records if r["tokens_per_s"] is not None]),
        "peak_allocated_bytes_max": max((r["peak_allocated_bytes"] or 0 for r in records), default=None),
        "defect_rows": sum(bool(r["defects"]) for r in records),
    }


def config_audit(run: dict, model_cfg: dict | None = None) -> list:
    """Run-level findings: each {"check", "status": ok|deviation|limit|efficiency, "detail"}."""
    gen = run.get("generation") or {}
    be = run.get("backend") or {}
    tok = be.get("tokenizer") or {}
    fmt = be.get("formatting") or {}
    rt = be.get("runtime") or {}
    out = []

    def add(check, status, detail):
        out.append({"check": check, "status": status, "detail": detail})

    add("stop_tokens", "ok" if tok.get("stop_token_ids") == [IM_END, ENDOFTEXT] else "deviation",
        f"stop ids {tok.get('stop_token_ids')} (expected [<|im_end|>, <|endoftext|>])")
    if gen.get("enable_thinking"):
        add("assistant_prefix", "ok" if fmt.get("assistant_prefixes") == ["<think>\n"] else "deviation",
            f"template generation prompt ends with {fmt.get('assistant_prefixes')}")
        vt = VENDOR["thinking_sampling"]
        diffs = {k: [gen.get(k), vt[k]] for k in ("temperature", "top_p", "top_k") if gen.get(k) != vt[k]}
        add("thinking_sampling_vs_vendor", "deviation" if diffs else "ok",
            f"[used, vendor] {diffs}" if diffs else "matches the vendor thinking-mode values")
        eff = gen.get("reasoning_effort")
        add("reasoning_effort", "ok", f"{eff}: {VENDOR['efforts'].get(eff, 'unknown')}")
    if model_cfg is not None:
        ctx = model_cfg.get("max_context_tokens")
        add("context_limit", "limit",
            f"ULTRON-Core max_context_tokens {ctx} (config choice; model native {VENDOR['native_context_tokens']}); "
            f"max_new_tokens {gen.get('max_new_tokens')} vs vendor SWE eval {VENDOR['vendor_swe_eval_max_tokens']}")
    add("single_shared_budget", "limit",
        "one max_new_tokens covers thinking and answer; no tokens are reserved for the final answer")
    if rt.get("linear_attention_fast_path") is False:
        add("linear_attention_fast_path", "efficiency",
            "flash-linear-attention / causal-conv1d absent: the 48 linear-attention layers use the torch fallback")
    return out


def budget_bound(row: dict) -> dict:
    """How the budget bound one generation row (prereg A5.2 cap-hit metric; review e8144eec).

    truncated: the cap ended the row without a usable end (finish "length").
    forced:    a budget-forcing harness closed the thinking (hf_continue meta.continuation.forced); such a
               row can end with finish "stop", so finish_reason alone undercounts budget binding.
    cap_hit:   truncated or forced.
    missing:   error rows are missing measurements, not cap hits."""
    if row.get("finish_reason") == "error":
        return {"truncated": False, "forced": False, "cap_hit": False, "missing": True}
    forced = bool(((row.get("meta") or {}).get("continuation") or {}).get("forced"))
    truncated = row.get("finish_reason") == "length"
    return {"truncated": truncated, "forced": forced, "cap_hit": truncated or forced, "missing": False}
