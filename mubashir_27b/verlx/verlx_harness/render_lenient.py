"""DIAGNOSTIC ONLY lenient output parser (2026-10-12 P2 diagnostic validation).

Never used for official scores: tools/p2_grade.py and every official path call render.parse_output().
This module answers a different question ("would the code have passed if the format had been
accepted?") and labels every payload with the rule that produced it, so a diagnostic row can never
be mistaken for an official one.

It runs the strict parser first and only acts on a strict "malformed" result for a files contract:

  unterminated_file_block  The text has BEGIN FILE <path> lines but no complete block. The body of
                           the LAST such line runs to the end of the text (a trailing ``` fence is
                           dropped as in the strict parser). Refused if any line starting END FILE follows it.
  fenced_code              No BEGIN FILE line at all, the contract allows exactly one path and it is
                           a .py file, and the text has ```python / ```py / ``` fences. fence="last"
                           (default) takes the last fence, matching the strict "last block wins"
                           rule; fence="first" is a sensitivity variant.

Anything else keeps the strict terminal. Paths must still be allowed by the contract.
"""
from __future__ import annotations

import re

from .render import THINK, _strip_fence, parse_output
from .schema import Item

LENIENT_VERSION = "1"
OPEN_LINE = re.compile(r"^BEGIN FILE[ \t]+(\S+)[ \t]*$", re.M)
END_LINE = re.compile(r"^END FILE\b", re.M)       # any END FILE-like line: refuse, never guess
PY_FENCE = re.compile(r"^```(?:python3?|py)?[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


def parse_output_lenient(item: Item, text: str, *, truncated: bool = False, fence: str = "last"):
    """Return (payload, err, rule). rule is "strict" when the strict parser accepted the text,
    a lenient rule name when a lenient rule did, and None when the strict error stands."""
    if fence not in ("last", "first"):
        raise ValueError("fence must be 'last' or 'first'")
    payload, err = parse_output(item, text, truncated=truncated)
    if err is None:
        return payload, None, "strict"
    contract = item.output_contract
    if err[0] != "malformed" or contract["kind"] != "files":
        return None, err, None
    allowed = list(contract.get("allowed_paths", ()))
    clean = THINK.sub("", text.replace("\r\n", "\n"))

    opens = list(OPEN_LINE.finditer(clean))
    if opens:
        last = opens[-1]
        body = clean[last.end() + 1:]
        if END_LINE.search(body) or last.group(1) not in allowed:
            return None, err, None
        return {"files": {last.group(1): _strip_fence(body.rstrip() + "\n")}}, None, "unterminated_file_block"

    if len(allowed) == 1 and allowed[0].endswith(".py"):
        blocks = PY_FENCE.findall(clean)
        if blocks:
            body = blocks[-1] if fence == "last" else blocks[0]
            return {"files": {allowed[0]: body}}, None, "fenced_code"
    return None, err, None
