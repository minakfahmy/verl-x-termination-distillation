"""Provider invocation outcomes for the frontier contestant runners (2026-10-15).

One contract for every contestant CLI (claude for Opus 5.5 and Fable 5.1, codex for GPT-6 Astra).
Each provider invocation gets exactly one class:

  SUCCESS                     the provider delivered a complete response; correctness is graded later
  PROVIDER_TIMEOUT            the provider (or its transport) timed out before a response was delivered
  PROVIDER_RATE_LIMIT         rate or usage limit; retry timing only from a structured field
  PROVIDER_TEMPORARY_FAILURE  overload, 5xx, dropped stream or connection
  AUTHENTICATION_FAILURE      not logged in, expired or revoked login, account or billing block
  INVALID_RESPONSE            the provider protocol stream is unusable: no final result, no message,
                              an isolation breach or a model substitution (NOT the grader's
                              INVALID_RESPONSE status, which is a model answer that broke the contract)
  MODEL_OUTPUT_FAILURE        a model-attributable terminal outcome at the runner: the wall clock ran
                              out while the model was working (a TIMEOUT attempt, prereg A1.6)
  LOCAL_PROCESS_FAILURE       our side: the CLI could not start, was killed, or the runner died
  USER_INTERRUPTION           the operator interrupted the invocation
  UNKNOWN_FAILURE             an error without a recognised signal (fail closed: never retried)

Only PROVIDER_TIMEOUT, PROVIDER_RATE_LIMIT and PROVIDER_TEMPORARY_FAILURE are retryable. No class
here judges the model's answer: a refusal or a wrong program is SUCCESS at this layer.

Signals come from the event stream first and the exit status second, because codex 0.162.1 exits 0
after a failed turn (MEASURED: a P3 calibration row). HTTP codes are matched
only as standalone tokens (a path such as /tmp/claude-501 once read as a 5xx in the supervisor).
"""
from __future__ import annotations

import json
import re
import time

SUCCESS = "SUCCESS"
PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
PROVIDER_RATE_LIMIT = "PROVIDER_RATE_LIMIT"
PROVIDER_TEMPORARY_FAILURE = "PROVIDER_TEMPORARY_FAILURE"
AUTHENTICATION_FAILURE = "AUTHENTICATION_FAILURE"
INVALID_RESPONSE = "INVALID_RESPONSE"
MODEL_OUTPUT_FAILURE = "MODEL_OUTPUT_FAILURE"
LOCAL_PROCESS_FAILURE = "LOCAL_PROCESS_FAILURE"
USER_INTERRUPTION = "USER_INTERRUPTION"
UNKNOWN_FAILURE = "UNKNOWN_FAILURE"

CLASSES = (SUCCESS, PROVIDER_TIMEOUT, PROVIDER_RATE_LIMIT, PROVIDER_TEMPORARY_FAILURE, AUTHENTICATION_FAILURE,
           INVALID_RESPONSE, MODEL_OUTPUT_FAILURE, LOCAL_PROCESS_FAILURE, USER_INTERRUPTION, UNKNOWN_FAILURE)
RETRYABLE = frozenset({PROVIDER_TIMEOUT, PROVIDER_RATE_LIMIT, PROVIDER_TEMPORARY_FAILURE})
# Classes whose invocation reached the provider and consumed one of the logical attempt's provider
# invocations (prereg A1.2/A2.2: one retry). A rate limit is a refusal before the model ran, and local
# or operator events never reached a model, so none of those consume the budget.
BUDGETED = frozenset({SUCCESS, PROVIDER_TIMEOUT, PROVIDER_TEMPORARY_FAILURE, INVALID_RESPONSE,
                      MODEL_OUTPUT_FAILURE, UNKNOWN_FAILURE})
# Generation finish_reason written for a terminal row of each class. "error" is a missing measurement
# (p3failure PROVIDER_FAILURE); "timeout" is a counted TIMEOUT attempt.
FINISH = {SUCCESS: "stop", MODEL_OUTPUT_FAILURE: "timeout"}

_CODE = lambda pat: r"(?<![\w/.-])" + pat + r"(?![\w/.-])"   # noqa: E731
AUTH_TEXT = re.compile(r"(?i)(not logged in|login expired|oauth token (revoked|expired)|" + _CODE("401") + r"|"
                       r"invalid authentication|unauthori[sz]ed|authentication_failed|please run /login|"
                       r"codex login|account (is )?(on hold|suspended|disabled))")
USAGE_TEXT = re.compile(r"(?i)(hit your (session|weekly|usage|opus|sonnet|fable)[\w ]*limit|usage limit|"
                        r"limit reached|quota (exceeded|exhausted)|insufficient_quota)")
RATE_TEXT = re.compile(r"(?i)(" + _CODE("429") + r"|rate[ _-]?limit|too many requests|temporarily limiting requests)")
TIMEOUT_TEXT = re.compile(r"(?i)(timed out|\btimeout\b|ETIMEDOUT|deadline exceeded|" + _CODE("408") + "|"
                          + _CODE("504") + ")")
TEMP_TEXT = re.compile(r"(?i)(overloaded|" + _CODE(r"5\d\d") + r"|service unavailable|internal server error|"
                       r"bad gateway|stream (disconnected|closed|error)|connection (reset|refused|closed|error)|"
                       r"ECONNRESET|ECONNREFUSED|EPIPE|socket hang up|network error|reconnecting|"
                       r"temporarily unavailable|try again later)")
STARTUP_TEXT = re.compile(r"(?i)(\bEPERM\b|\bEACCES\b|operation not permitted|permission denied|sandbox_apply|"
                          r"command not found|no such file or directory)")
# Claude CLI usage-limit text carrying a unix reset time ("Claude AI usage limit reached|1760000000").
PIPE_RESET = re.compile(r"limit reached\|(\d{10})\b")

# Structured error categories on Claude assistant messages (SDK-documented; docs/PROVIDER_SIGNALS.md in
# ULTRON-Supervisor). invalid_request is a permanent request error: never retried.
CLAUDE_ERROR_CATS = {"authentication_failed": AUTHENTICATION_FAILURE, "billing_error": AUTHENTICATION_FAILURE,
                     "account_on_hold": AUTHENTICATION_FAILURE, "rate_limit": PROVIDER_RATE_LIMIT,
                     "overloaded": PROVIDER_TEMPORARY_FAILURE, "server_error": PROVIDER_TEMPORARY_FAILURE,
                     "api_error": PROVIDER_TEMPORARY_FAILURE, "invalid_request": UNKNOWN_FAILURE}

_SECRET = [
    (re.compile(r"(?i)\b(sk|rk|pk)-[A-Za-z0-9_\-]{12,}"), "<redacted-key>"),
    (re.compile(r"\b(hf_|ghp_|gho_|ghs_|github_pat_|xox[a-z]-|glpat-)[A-Za-z0-9_\-]{10,}"), "<redacted-key>"),
    (re.compile(r"\bAKIA[0-9A-Z]{12,}"), "<redacted-key>"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._\-~+/=]{8,}"), r"\1 <redacted>"),
    # name = value, name: value, "name": "value" and the JSON-escaped \"name\": \"value\" form; env-style
    # names such as HF_TOKEN= or AWS_SECRET_ACCESS_KEY= match through the (?<![a-z]) boundary.
    (re.compile(r"(?i)(?<![a-z])([a-z_]*(?:api[_-]?key|access[_-]?key|secret[_-]?key|access[_-]?token|"
                r"refresh[_-]?token|id[_-]?token|auth[_-]?token|token|secret|password|passwd|cookie)"
                r"|authorization)(\\?\"?\s*[:=]\s*\\?\"?)(?!\s*(?:bearer|basic)\b)[^\s\"\\,}]+"),
     r"\1\2<redacted>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"), "<redacted-jwt>"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "<redacted-email>"),
]
TAIL = 4000


def redact(text) -> str:
    """Strip anything shaped like a key, token, password or e-mail before evidence is stored."""
    s = text.decode("utf-8", "replace") if isinstance(text, bytes) else str(text or "")
    for pat, rep in _SECRET:
        s = pat.sub(rep, s)
    return s


def tail(text, n: int = TAIL) -> str:
    """Redacted tail of a stream. Redacted before cutting, so a cut can never expose half a secret."""
    return redact(text)[-n:]


def outcome(cls: str, subcode: str, evidence=(), retry_after_s=None, message=None) -> dict:
    assert cls in CLASSES, cls
    return {"class": cls, "subcode": subcode, "retryable": cls in RETRYABLE,
            "retry_after_s": retry_after_s, "evidence": list(evidence)[:12],
            "message": redact(message)[-300:] if message else None}


def _events(lines):
    for ln in lines:
        ln = ln.strip() if isinstance(ln, str) else ""
        if ln.startswith("{"):
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if isinstance(e, dict):
                yield e


def classify_text(text: str, evidence: list, default: str = UNKNOWN_FAILURE, now=None) -> dict:
    """Classify a provider error message (never model output). Order: auth, usage, rate, timeout, temp."""
    text = text or ""
    if AUTH_TEXT.search(text):
        return outcome(AUTHENTICATION_FAILURE, "auth_text", evidence + ["text:auth"], message=text)
    if USAGE_TEXT.search(text) or RATE_TEXT.search(text):
        m = PIPE_RESET.search(text)
        ra = max(0.0, float(m.group(1)) - (time.time() if now is None else now)) if m else None
        sub = "usage_limit" if USAGE_TEXT.search(text) else "rate_limit"
        return outcome(PROVIDER_RATE_LIMIT, sub, evidence + [f"text:{sub}"], retry_after_s=ra, message=text)
    if TIMEOUT_TEXT.search(text):
        return outcome(PROVIDER_TIMEOUT, "timeout_text", evidence + ["text:timeout"], message=text)
    if TEMP_TEXT.search(text):
        return outcome(PROVIDER_TEMPORARY_FAILURE, "temporary_text", evidence + ["text:temporary"], message=text)
    return outcome(default, "unrecognised", evidence + ["text:none"], message=text or None)


def startup_failure(lines, stderr: str, exit_code) -> dict | None:
    """The CLI died before it printed its first event (claude system/init, codex thread.started)."""
    if exit_code not in (0, None) and not any(True for _ in _events(lines)) and STARTUP_TEXT.search(tail(stderr)):
        return outcome(LOCAL_PROCESS_FAILURE, "startup_denied", ["stderr:startup"], message=tail(stderr, 300))
    return None


def signal_exit(exit_code) -> dict | None:
    """A negative return code means the CLI was killed by a signal (subprocess convention)."""
    if isinstance(exit_code, int) and exit_code < 0:
        sig = -exit_code
        if sig in (2, 15):          # SIGINT, SIGTERM: someone stopped it
            return outcome(USER_INTERRUPTION, f"signal_{sig}", [f"exit:{exit_code}"])
        return outcome(LOCAL_PROCESS_FAILURE, f"signal_{sig}", [f"exit:{exit_code}"])
    return None


# ---------------------------------------------------------------- claude (Opus 5.5, Fable 5.1)
# Precedence, identical for both CLIs (review P1):
#   1. structured provider evidence (Claude rate_limit_info rejected or an error category; codex turn.failed
#      or an unresolved error notice) when it maps to a known class;
#   2. the process signal (killed, interrupted);
#   3. the provider's own error text (Claude result text when is_error; stderr);
#   4. start-up denial, then INVALID_RESPONSE / UNKNOWN_FAILURE.
def claude_signal(e: dict, now=None) -> dict | None:
    """Provider evidence carried by ONE claude event, read only from provider metadata: the event's own
    rate_limit_info and its top-level "error" category. Message content (text, tool input) is never read
    (review C1), so model output can never look like a provider signal."""
    info = e.get("rate_limit_info")
    if isinstance(info, dict) and info.get("status") == "rejected":
        ra = info.get("resetsAt", info.get("resets_at"))
        wait = max(0.0, float(ra) - (time.time() if now is None else now)) if isinstance(ra, (int, float)) and ra > 0 \
            else None
        kind = str(info.get("rateLimitType") or info.get("rate_limit_type") or "unknown")[:32]
        return outcome(PROVIDER_RATE_LIMIT, f"rejected:{kind}", ["rate_limit_info:rejected"], retry_after_s=wait)
    err = e.get("error")
    if e.get("type") in ("assistant", "result", "system") and isinstance(err, str) and err in CLAUDE_ERROR_CATS:
        sub = "permanent_request_error" if err == "invalid_request" else err
        return outcome(CLAUDE_ERROR_CATS[err], sub, [f"error:{err}"])
    return None


def claude_error(lines, stderr: str = "", exit_code=None, now=None) -> dict:
    """Classify a claude stream that did NOT end in a successful result (the caller checks success)."""
    structured, result, retries = None, None, []
    for e in _events(lines):
        got = claude_signal(e, now)
        if got is not None and (structured is None or got["class"] == PROVIDER_RATE_LIMIT
                                or structured["class"] != PROVIDER_RATE_LIMIT):
            structured = got           # a rejection outranks a later category; otherwise the last one wins
        if e.get("type") == "result":
            result = e
        if e.get("type") == "system" and "retry" in str(e.get("subtype", "")):
            retries.append(e)        # the CLI's own transport retries (lenient match; wire name unprobed)
    if structured is not None:
        return structured
    sig = signal_exit(exit_code)
    if sig:
        return sig
    if result is not None:
        st = result.get("subtype")
        ev = [f"result:{st}"]
        txt = result.get("result") if isinstance(result.get("result"), str) else ""
        if st == "error_max_turns":
            return outcome(INVALID_RESPONSE, "error_max_turns", ev)
        got = classify_text(txt + "\n" + tail(stderr), ev, now=now)
        if got["class"] != UNKNOWN_FAILURE:
            return got
        return outcome(UNKNOWN_FAILURE, f"result_{st}", ev, message=txt or None)
    start = startup_failure(lines, stderr, exit_code)
    if start:
        return start
    blob = tail(stderr) + "\n" + "\n".join(json.dumps(r)[:300] for r in retries[-2:])
    got = classify_text(blob, ["no-result-event"] + (["system:retry"] if retries else []), now=now)
    if got["class"] != UNKNOWN_FAILURE:
        return got
    if exit_code == 0:
        return outcome(INVALID_RESPONSE, "no_result_event", ["no-result-event", "exit:0"])
    return outcome(UNKNOWN_FAILURE, "no_result_event", ["no-result-event", f"exit:{exit_code}"],
                   message=tail(stderr, 300) or None)


# ---------------------------------------------------------------- codex (GPT-6 Astra)
def codex_stream(lines) -> dict:
    """Read a codex exec --json stream. An "error" event is a notice ("Reconnecting... n/5") unless no
    turn.completed follows it; turn.failed is always fatal (the turn is over)."""
    text, usage, tools, notices, failed, completed_after_error = None, {}, [], [], None, True
    completed = False
    for e in _events(lines):
        t, it = e.get("type"), e.get("item") or {}
        if t == "item.completed" and it.get("type") == "agent_message":
            text = it.get("text")
        elif t == "item.completed" and it.get("type") not in ("agent_message", "reasoning", "error"):
            tools.append(it.get("type"))
        elif t == "turn.completed":
            usage, completed, completed_after_error = e.get("usage") or {}, True, True
        elif t == "turn.failed":
            failed = str((e.get("error") or {}).get("message", "") or json.dumps(e)[:300])
        elif t == "error":
            notices.append(str(e.get("message", "") or json.dumps(e)[:300]))
            completed_after_error = False
    return {"text": text, "usage": usage, "tools": tools, "notices": notices, "failed": failed,
            "completed": completed, "ok": completed and completed_after_error and failed is None and text is not None}


def codex_error(lines, stderr: str = "", exit_code=None, now=None) -> dict:
    """Classify a codex stream that did NOT complete (the caller checks codex_stream()["ok"]). Same
    precedence as claude_error: structured provider evidence, then the signal, then stderr text."""
    s = codex_stream(lines)
    structured = None
    if s["failed"] is not None:
        structured = classify_text(s["failed"], ["turn.failed"], now=now)
    elif s["notices"]:
        # The last notice is what the stream ended on, e.g. "Reconnecting... 2/5 (request timed out)".
        structured = classify_text(s["notices"][-1], ["error-event-unresolved"], now=now)
        if structured["class"] == UNKNOWN_FAILURE:
            structured = classify_text("\n".join(s["notices"]), ["error-event-unresolved"], now=now)
    if structured is not None and structured["class"] != UNKNOWN_FAILURE:
        return structured
    sig = signal_exit(exit_code)
    if sig:
        return sig
    if structured is not None:
        got = classify_text(tail(stderr), structured["evidence"], now=now)
        return got if got["class"] != UNKNOWN_FAILURE else structured
    start = startup_failure(lines, stderr, exit_code)
    if start:
        return start
    got = classify_text(tail(stderr), [], default=UNKNOWN_FAILURE, now=now)
    if got["class"] != UNKNOWN_FAILURE:
        return got
    if s["completed"] and s["text"] is None:
        return outcome(INVALID_RESPONSE, "no_agent_message", ["turn.completed", "no-agent-message"])
    if exit_code == 0:
        return outcome(INVALID_RESPONSE, "stream_ended", ["no-turn-completed", "exit:0"])
    return outcome(UNKNOWN_FAILURE, "stream_ended", ["no-turn-completed", f"exit:{exit_code}"],
                   message=tail(stderr, 300) or None)


# ---------------------------------------------------------------- wall timeout (both CLIs)
def wall_timeout(cli: str, partial_lines, wall_s: int, now=None) -> dict:
    """The harness wall ran out. Prereg A1.6 counts it as a TIMEOUT attempt (the model was working),
    UNLESS the partial stream ENDS on provider evidence. Then the trusted classifier decides (review W1, W2):
    a rejection stays a rate limit, an auth error stays an auth failure (exit 6, not retried), a
    permanent error stays unknown, and transient trouble (a reconnect or retry notice) is a provider
    timeout. Anything after the provider event means the model was working again: the model's TIMEOUT."""
    last = None
    for e in _events(partial_lines):
        last = e
    if last is not None:
        t = last.get("type")
        ev = [f"wall:{wall_s}s", f"last-event:{t}"]
        got = None
        if cli == "codex" and t in ("error", "turn.failed"):
            msg = str(last.get("message") or (last.get("error") or {}).get("message", "") or "")
            got = classify_text(msg, ev, default=PROVIDER_TIMEOUT, now=now)
        elif cli == "claude":
            got = claude_signal(last, now)
            if got is None and t == "system" and "retry" in str(last.get("subtype", "")):
                got = outcome(PROVIDER_TIMEOUT, "wall_during_provider_retry", ev)
        if got is not None:
            if got["class"] == PROVIDER_TEMPORARY_FAILURE:
                got = outcome(PROVIDER_TIMEOUT, "wall_during_provider_retry", ev + got["evidence"],
                              message=got["message"])
            elif got["class"] == PROVIDER_TIMEOUT and got["subcode"] == "unrecognised":
                got = outcome(PROVIDER_TIMEOUT, "wall_during_provider_retry", ev, message=got["message"])
            got["evidence"] = list(dict.fromkeys(ev + got["evidence"]))[:12]
            return got
    return outcome(MODEL_OUTPUT_FAILURE, "generation_wall", [f"wall:{wall_s}s",
                   f"last-event:{last.get('type') if last else None}"])


def classify_legacy_row(row: dict) -> dict:
    """Class of a generation row written without one (runner v1, the P3 calibration evidence, or a
    test double): from finish_reason and the stored error string only."""
    meta = row.get("meta") or {}
    if meta.get("failure_class") in CLASSES:
        return {"class": meta["failure_class"], "subcode": meta.get("failure_subcode") or "recorded",
                "retryable": meta["failure_class"] in RETRYABLE, "retry_after_s": meta.get("retry_after_s"),
                "evidence": ["recorded"], "message": None}
    fin = row.get("finish_reason")
    if fin == "stop":
        return outcome(SUCCESS, "stop")
    if fin == "timeout":
        return outcome(MODEL_OUTPUT_FAILURE, "generation_wall", ["finish:timeout"])
    err = str(row.get("error") or "")
    if err.startswith("isolation check failed"):
        return outcome(INVALID_RESPONSE, "isolation_breach", ["setup"], message=err)
    if err.startswith("model mismatch"):
        return outcome(INVALID_RESPONSE, "model_mismatch", ["setup"], message=err)
    msg = err
    try:
        e = json.loads(err)
        if isinstance(e, dict):
            msg = str(e.get("message") or (e.get("error") or {}).get("message", "") or err)
    except ValueError:
        pass
    return classify_text(msg, [f"finish:{fin}"])
