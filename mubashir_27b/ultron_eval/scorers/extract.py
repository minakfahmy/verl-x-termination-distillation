"""Answer extraction shared by all scorers.

Protocol (stated in every prompt): the response ends with a line "FINAL ANSWER:" followed by the
answer.

STRICT (primary score):
  - thinking is removed: text after the last "</think>"; an unclosed "<think>" means the
    response was truncated inside thinking -> no answer;
  - the answer is the text after the LAST "FINAL ANSWER:" marker (case-insensitive; markdown
    bold around the marker is tolerated);
  - one surrounding markdown code fence is tolerated. In the reasoning and planning families the
    capability is the answer, not the formatting. Fences are scored strictly only in the
    structured-output family, which is designed to measure them.
LENIENT (diagnostic only, never merged into the primary score):
  - no marker required; the last parseable JSON object / the action tokens anywhere in the text.
"""
import json
import re

MARKER_RE = re.compile(r"(?:\*\*|__)?\s*final\s+answer\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?", re.I)
FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n?```$", re.S)

OK = "ok"
NO_ANSWER = "no_answer"          # empty / truncated inside thinking
NO_MARKER = "no_marker"
PARSE_ERROR = "parse_error"
SCHEMA_ERROR = "schema_error"


def strip_thinking(text):
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text


def after_marker(text):
    """Text after the last marker, or None if there is no marker."""
    last = None
    for m in MARKER_RE.finditer(text):
        last = m
    return None if last is None else text[last.end():]


def strip_fence(s):
    s = s.strip()
    m = FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def strict_answer(response):
    """(answer_text, status). status is OK when a marker was found."""
    body = strip_thinking(response or "")
    if not body.strip():
        return None, NO_ANSWER
    ans = after_marker(body)
    if ans is None:
        return None, NO_MARKER
    return strip_fence(ans), OK


def strict_json(response):
    """(obj, status): the answer must be exactly one JSON value (nothing after it)."""
    ans, status = strict_answer(response)
    if status != OK:
        return None, status
    try:
        obj, end = json.JSONDecoder().raw_decode(ans)
    except ValueError:
        return None, PARSE_ERROR
    if ans[end:].strip():
        return None, PARSE_ERROR
    return obj, OK


def lenient_json(response):
    """(obj, status): the last top-level JSON object anywhere in the (thinking-stripped) text."""
    body = strip_thinking(response or "")
    if not body.strip():
        return None, NO_ANSWER
    dec, i, last = json.JSONDecoder(), 0, None
    while True:
        i = body.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(body, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            last = obj
        i = end
    return (last, OK) if last is not None else (None, PARSE_ERROR)
