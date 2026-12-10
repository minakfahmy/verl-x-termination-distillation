"""M-track prompt rendering and output parsing.

Every arm (ULTRON 27B, the 9B proxy and the frontier comparators) receives the
byte-identical prompt from render_prompt(); backends must not add their own task
wording (chat templates and system-role placement are backend concerns, recorded
in the backend config). parse_output() maps raw model text to a Candidate payload,
or to a terminal label when the output contract is not met.

Output contracts:
  files  ->  one or more blocks
               BEGIN FILE <relative/path>
               ...file text...
               END FILE
  json   ->  one block
               BEGIN ANSWER
               {...a single JSON object...}
               END ANSWER
The last block wins (models may draft and then revise). <think>...</think> spans
are removed before parsing.
"""
from __future__ import annotations

import json
import re

from .schema import Item, sha256_hex

RENDER_VERSION = "1"

PREAMBLE = (
    "You are completing one self-contained evaluation task. You get a single response: "
    "there are no tools, no follow-up turns and no clarifications. Read the task, then "
    "produce the required output exactly in the format described at the end. Anything "
    "outside the required blocks is ignored by the grader."
)

FILES_FORMAT = (
    "OUTPUT FORMAT. For each file you create or replace, emit:\n"
    "BEGIN FILE <relative/path>\n<complete file contents>\nEND FILE\n"
    "Emit complete files, not diffs. Allowed paths: {allowed}.{protected}"
)
JSON_FORMAT = (
    "OUTPUT FORMAT. Emit exactly one block:\nBEGIN ANSWER\n<one JSON object>\nEND ANSWER\n"
    "The JSON object must follow this shape: {shape}"
)

THINK = re.compile(r"<think>.*?</think>", re.S)
FILE_BLOCK = re.compile(r"^BEGIN FILE[ \t]+(\S+)[ \t]*\n(.*?)^END FILE[ \t]*$", re.S | re.M)
ANSWER_BLOCK = re.compile(r"^BEGIN ANSWER[ \t]*\n(.*?)^END ANSWER[ \t]*$", re.S | re.M)
FENCE = re.compile(r"^```[\w.+-]*[ \t]*\n(.*?)\n?```[ \t]*\n?\Z", re.S)
MAX_JSON_BYTES = 1 << 16


def render_prompt(item: Item) -> str:
    v = item.visible
    parts = [PREAMBLE, "", f"TASK ({item.area})", v["prompt"].strip()]
    for name in ("context", "tools", "state"):
        if name in v:
            body = v[name] if isinstance(v[name], str) else json.dumps(v[name], indent=1, sort_keys=True)
            parts += ["", name.upper(), body.strip()]
    files = v.get("files", {})
    if files:
        parts += ["", "REPOSITORY FILES"]
        for path in sorted(files):
            parts += [f"BEGIN FILE {path}", files[path].rstrip("\n"), "END FILE"]
    c = item.output_contract
    parts.append("")
    if c["kind"] == "files":
        prot = c.get("protected", [])
        prot_txt = f" Do not modify: {', '.join(prot)}." if prot else ""
        parts.append(FILES_FORMAT.format(allowed=", ".join(c["allowed_paths"]), protected=prot_txt))
    elif c["kind"] == "json":
        parts.append(JSON_FORMAT.format(shape=c["shape"]))
    else:
        raise ValueError(f"{item.id}: unknown output kind {c['kind']}")
    return "\n".join(parts) + "\n"


def prompt_digest(item: Item) -> str:
    return sha256_hex(render_prompt(item).encode())


def _strip_fence(body: str) -> str:
    m = FENCE.match(body.strip("\n") + "\n")
    return m.group(1) + "\n" if m else body


def parse_output(item: Item, text: str, *, truncated: bool = False):
    """Return (payload, None) or (None, (terminal, flags))."""
    if truncated:
        return None, ("truncation", ("generation_cap",))
    text = THINK.sub("", text.replace("\r\n", "\n"))
    kind = item.output_contract["kind"]
    if kind == "files":
        files = {}
        for path, body in FILE_BLOCK.findall(text):
            files[path] = _strip_fence(body)
        if not files:
            return None, ("malformed", ("no_file_block",))
        return {"files": files}, None
    blocks = ANSWER_BLOCK.findall(text)
    if not blocks:
        return None, ("malformed", ("no_answer_block",))
    raw = _strip_fence(blocks[-1]).strip()
    if len(raw.encode()) > MAX_JSON_BYTES:
        return None, ("truncation", ("answer_too_large",))
    try:
        ans = json.loads(raw)
    except ValueError:
        return None, ("malformed", ("invalid_json",))
    if not isinstance(ans, dict):
        return None, ("malformed", ("answer_not_object",))
    return {"answer": ans}, None
