"""P3 attempt outcomes and failure causes (owner: opus, 2026-10-13; revised after mission ab58b919).

Two layers, kept separate so a cause label can never change a denominator:

1. Measurement status, from outcome(): exactly one per attempt row.
     SUCCESS                  graded and passed
     MODEL_FAILURE            graded and failed (wrong value, crash, resource limit, tool misuse)
     INVALID_RESPONSE         a response arrived but broke the output contract (malformed, refusal,
                              protected-file violation); counts as the model's attempt
     TIMEOUT                  generation or execution wall exceeded; counts as an attempt
     MISSING_RESPONSE         no response text and no provider error to explain it (null or empty text
                              with finish stop or none, or p2_grade's response_empty flag); missing
     PROVIDER_FAILURE         the model provider failed (finish_reason "error"), or a finish reason the
                              harness does not know (fail closed); missing measurement
     INFRASTRUCTURE_FAILURE   our platform failed or refused (infra_error, blocked_isolation, not_run,
                              unknown terminal: fail closed); missing measurement
   counts_as_attempt is True exactly for SUCCESS, MODEL_FAILURE, INVALID_RESPONSE and TIMEOUT
   (docs/P3_PREREGISTRATION.md section 5.1). Missing measurements are reported, never dropped.

2. Failure cause, from classify(): one of the owner's seven classes with a subcode and a confidence.
     rule         decided by a mechanical signal (exit code, the grader's raised:<Exc> flag, parse error)
     provisional  needs blinded human adjudication before it is reported as a cause (a wrong value)
   Executable subcodes: syntax_error, import_error, runtime_exception, incorrect_output,
   memory_limit, recursion_limit, execution_timeout, generation_timeout, sandbox_infra.
   A cause is a symptom-level label; MODEL_REASONING_FAILURE vs CODING_FAILURE on a wrong value is
   exactly what the provisional confidence says it is: unproven.
"""
from __future__ import annotations

import re

CLASSES = (
    "MODEL_REASONING_FAILURE",
    "CODING_FAILURE",
    "INSTRUCTION_FAILURE",
    "TOOL_USE_FAILURE",
    "TIMEOUT",
    "RESOURCE_LIMIT",
    "INFRASTRUCTURE_FAILURE",
)
STATUSES = ("SUCCESS", "MODEL_FAILURE", "INVALID_RESPONSE", "TIMEOUT", "MISSING_RESPONSE",
            "PROVIDER_FAILURE", "INFRASTRUCTURE_FAILURE")
ATTEMPT_STATUSES = frozenset({"SUCCESS", "MODEL_FAILURE", "INVALID_RESPONSE", "TIMEOUT"})
MISSING_TERMINALS = ("infra_error", "blocked_isolation", "not_run")
KNOWN_TERMINALS = ("success", "failure", "timeout", "truncation", "malformed",
                   "unauthorized_side_effect", "agent_crash") + MISSING_TERMINALS

# Exception names reported by the v3 recorder (flag "raised:<Name>") or found in a traceback.
SYNTAX_EXC = frozenset({"SyntaxError", "IndentationError", "TabError"})
IMPORT_EXC = frozenset({"ImportError", "ModuleNotFoundError"})
NAME_EXC = frozenset({"NameError", "UnboundLocalError", "AttributeError"})
MEMORY_EXC = frozenset({"MemoryError"})
RECURSION_EXC = frozenset({"RecursionError"})
_CODING_EXC = re.compile(r"\b(SyntaxError|IndentationError|TabError|NameError|ImportError|"
                         r"ModuleNotFoundError|AttributeError|UnboundLocalError)\b")
# Measured step-OOM shape (record qual-<job-id>): rc 1 with "OOM Killed" / "Out Of Memory" on stderr.
_RESOURCE_EXC = re.compile(r"\b(MemoryError|RecursionError|OverflowError: cannot fit|"
                           r"File size limit exceeded|Killed|Out Of Memory|oom_kill)\b")
# Exit codes that mean a resource limit: SIGKILL (-9, 137), srun step OOM (125, MEASURED in sacct),
# SIGXCPU (-24, 152) and SIGXFSZ (-25, 153). tools/p2_grade.MEMORY_RC must stay a subset.
_RESOURCE_RC = frozenset({-9, -24, -25, 125, 137, 152, 153})
_TOOL_FLAGS = {"invalid_tool_call", "unknown_tool", "tool_schema_error", "no_submit",
               "visible_tests_never_run", "repeated_identical_call"}
_STEP_BUDGET_FLAGS = {"step_budget_exhausted"}


def is_resource_kill(returncode, stderr: str) -> bool:
    """Shared memory/CPU/file-size kill predicate (p2_grade.category uses it too)."""
    return returncode in _RESOURCE_RC or bool(_RESOURCE_EXC.search(stderr or ""))


def raised_names(flags) -> list:
    return sorted(f.split(":", 1)[1] for f in flags or () if f.startswith("raised:"))


KNOWN_FINISH = frozenset({None, "stop", "length", "timeout", "refusal", "error"})


def _empty_response(row: dict) -> bool:
    """No response text: a null or empty text field, or p2_grade's response_empty flag."""
    return bool(row.get("response_empty")) or ("text" in row and row["text"] in (None, ""))


def outcome(row: dict, fmt: str = "M-files") -> dict:
    """Measurement status + cause for one attempt row. The status is derived from the single
    decision in classify(), so the two layers can never disagree (verify N1)."""
    cause = classify(row, fmt)
    terminal, fin, sub = row.get("terminal"), row.get("finish_reason"), cause["subcode"]
    if not cause["counts_as_attempt"]:
        status = ("PROVIDER_FAILURE" if sub.startswith("provider_") else
                  "MISSING_RESPONSE" if sub == "missing_response" else "INFRASTRUCTURE_FAILURE")
    elif cause["class"] is None:
        status = "SUCCESS"
    elif cause["class"] == "TIMEOUT":
        status = "TIMEOUT"
    elif terminal in ("malformed", "unauthorized_side_effect") or fin == "refusal":
        status = "INVALID_RESPONSE"
    else:
        status = "MODEL_FAILURE"
    evidence = {k: row.get(k) for k in ("terminal", "flags", "finish_reason", "returncode", "category",
                                        "failed_cases", "observed_exc", "response_empty", "text_sha256")
                if k in row}
    return {"status": status, "counts_as_attempt": cause["counts_as_attempt"], "class": cause["class"],
            "subcode": sub, "confidence": cause["confidence"], "evidence": evidence}


def classify(row: dict, fmt: str = "M-files") -> dict:
    """row: grading result (terminal, flags, returncode, stderr_tail, finish_reason, ...).
    fmt: blueprint format of the item (M-files, M-repo, M-answer, A-agent)."""
    terminal = row.get("terminal")
    flags = set(row.get("flags") or ())
    stderr = row.get("stderr_tail") or ""
    rc = row.get("returncode")
    fin = row.get("finish_reason")

    def out(cls, sub, conf="rule", attempt=True):
        return {"class": cls, "subcode": sub, "confidence": conf, "counts_as_attempt": attempt}

    # 1. Missing measurements, decided before anything else, including before "success": nothing
    #    below may turn them into a model attempt.
    if fin == "error":
        return out("INFRASTRUCTURE_FAILURE", "provider_error", attempt=False)
    if fin not in KNOWN_FINISH:
        return out("INFRASTRUCTURE_FAILURE", f"provider_unknown_finish:{str(fin)[:40]}", attempt=False)
    if terminal in MISSING_TERMINALS:
        return out("INFRASTRUCTURE_FAILURE", terminal if not flags else f"{terminal}:{','.join(sorted(flags))}",
                   attempt=False)
    if terminal not in KNOWN_TERMINALS:
        return out("INFRASTRUCTURE_FAILURE", f"unknown_terminal:{terminal}", attempt=False)
    if _empty_response(row) and fin in (None, "stop"):
        return out("INFRASTRUCTURE_FAILURE", "missing_response", attempt=False)
    # 2. Generation-side outcomes override grading, including a graded "success" (prereg 5.1: an
    #    exhausted token budget or a generation timeout is an unsuccessful attempt).
    if fin == "timeout":
        return out("TIMEOUT", "generation_timeout")
    if fin == "refusal":
        return out("INSTRUCTION_FAILURE", "refusal")
    if fin == "length":
        return out("RESOURCE_LIMIT", "generation_token_budget")
    if terminal == "success":
        return {"class": None, "subcode": "success", "confidence": "rule", "counts_as_attempt": True}
    # 3. Grading-side signals.
    if terminal == "timeout":
        return out("TIMEOUT", "execution_timeout")
    if terminal == "truncation":
        return out("RESOURCE_LIMIT", "output_cap" if "output_cap" in flags else "truncation")
    if terminal == "malformed":
        return out("INSTRUCTION_FAILURE", ",".join(sorted(flags)) or "malformed")
    if terminal == "unauthorized_side_effect":
        return out("INSTRUCTION_FAILURE", "workdir_overflow" if "workdir_overflow" in flags
                   else "protected_or_side_effect")
    if terminal == "agent_crash":
        return out("TOOL_USE_FAILURE", "agent_crash")
    if fmt == "A-agent":
        if flags & _STEP_BUDGET_FLAGS:
            return out("RESOURCE_LIMIT", "step_budget_exhausted")
        if flags & _TOOL_FLAGS:
            return out("TOOL_USE_FAILURE", ",".join(sorted(flags & _TOOL_FLAGS)))
    # terminal == "failure"
    crashed = bool(flags & {"nonzero_exit", "missing_cases", "bad_record"})
    if crashed:
        # Stderr is only trusted as a cause signal when the run did not finish cleanly (F12).
        if is_resource_kill(rc, stderr):
            return out("RESOURCE_LIMIT", "memory_limit")
        m = _CODING_EXC.search(stderr)
        if m:
            return out("CODING_FAILURE", "syntax_error" if m.group(1) in SYNTAX_EXC else
                       "import_error" if m.group(1) in IMPORT_EXC else "runtime_exception:" + m.group(1))
        return out("CODING_FAILURE", ",".join(sorted(flags & {"nonzero_exit", "missing_cases", "bad_record"})))
    names = set(raised_names(flags))
    if names & SYNTAX_EXC:
        return out("CODING_FAILURE", "syntax_error")
    if names & IMPORT_EXC:
        return out("CODING_FAILURE", "import_error")
    if names & MEMORY_EXC:
        return out("RESOURCE_LIMIT", "memory_limit")
    if names & RECURSION_EXC:
        return out("RESOURCE_LIMIT", "recursion_limit")
    if names & NAME_EXC:
        return out("CODING_FAILURE", "runtime_exception:" + sorted(names & NAME_EXC)[0])
    if names:
        # Any other exception (IndexError, TypeError, ...) is a runtime crash of the candidate, but
        # whether it comes from a wrong algorithm or a slip is not mechanically decidable.
        return out("CODING_FAILURE", "runtime_exception:" + sorted(names)[0], "provisional")
    if fmt == "M-answer":
        return out("MODEL_REASONING_FAILURE", "wrong_answer")
    return out("MODEL_REASONING_FAILURE", "incorrect_output", "provisional")


def tally(classified: list) -> dict:
    """Counts per class, with provisional labels kept separate so reports can show both."""
    out = {c: {"rule": 0, "provisional": 0} for c in CLASSES}
    for c in classified:
        if c["class"] is not None:
            out[c["class"]][c["confidence"]] += 1
    return out


def tally_status(outcomes: list) -> dict:
    out = {s: 0 for s in STATUSES}
    for o in outcomes:
        out[o["status"]] += 1
    return out
