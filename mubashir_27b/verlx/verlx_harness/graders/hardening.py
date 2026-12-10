"""Shared hardening helpers for the five answer graders (mission 9ffd4e63).

Pure functions only. This module never calls graders.register (load_all imports
every module in the package), never touches the filesystem and never executes
candidate data.

  check_cap(item, candidate) -> GradeOutcome | None   spec C, output byte cap
  strict_equal(a, b)         -> bool                  spec B, typed JSON equality
  path_ok(value)             -> bool                  spec A, non-empty str
  canon_path(text)           -> str                   spec A, POSIX text canonical form
  is_protected(path, entry)  -> bool                  spec A, canonical prefix test
"""
from __future__ import annotations

from ..schema import GradeOutcome, canonical_json

CAP_KEY = "max_output_bytes"


def check_cap(item, candidate):
    """Spec C. Return a terminal GradeOutcome when the cap decides the grade, else None.

    Call it after the non-dict payload check and before any field validation.
    Cap absent or None: no check (unchanged behaviour). Cap that is a bool, not an
    int, or negative: infra_error with flag bad_cap (the item is defective, not the
    candidate). Payload that schema.canonical_json cannot encode: malformed.
    Encoded length greater than cap: truncation with flags exactly ("output_cap",).
    Length equal to cap is allowed.
    """
    caps = getattr(item, "caps", None)
    if not isinstance(caps, dict):
        return GradeOutcome("infra_error", ("bad_cap",), {"cap_type": type(caps).__name__})
    cap = caps.get(CAP_KEY)
    if cap is None:
        return None
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
        diag = {"cap_type": type(cap).__name__}
        if type(cap) is int:
            diag["cap"] = cap
        return GradeOutcome("infra_error", ("bad_cap",), diag)
    try:
        size = len(canonical_json(candidate.payload))
    except Exception as exc:  # TypeError, ValueError, UnicodeEncodeError, RecursionError
        return GradeOutcome("malformed", (), {"encode_error": type(exc).__name__})
    if size > cap:
        return GradeOutcome("truncation", ("output_cap",), {"bytes": size, "cap": cap})
    return None


def strict_equal(a, b) -> bool:
    """Spec B. Typed, recursive JSON equality.

    type(a) must equal type(b) at every level, so True, 1 and 1.0 all differ.
    Dicts need identical key sets; lists compare in order with equal length.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def path_ok(value) -> bool:
    """Spec A. A usable path is a non-empty str (bool/int/None/"" are not)."""
    return type(value) is str and value != ""


def canon_path(text: str) -> str:
    """Spec A. Canonical POSIX text form, no filesystem access.

    Relative paths are anchored at root, repeated slashes collapse, "." segments
    are dropped, ".." resolves against the previous segment and stays at root
    when there is none, and the trailing slash is dropped. The root itself is "/".
    """
    parts = []
    for seg in text.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    return "/" + "/".join(parts)


def is_protected(path: str, entry: str) -> bool:
    """Spec A. Both arguments must already be canonical. Root protects everything.

    True when path equals entry or starts with entry plus a slash, so /etc covers
    /etc and /etc/passwd but not /etc2/x or /home/etc/notes.
    """
    if entry == "/":
        return True
    return path == entry or path.startswith(entry + "/")
