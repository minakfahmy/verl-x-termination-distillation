"""Append-only, checksummed JSONL store for per-item generation records.

Durability model:
  - one JSON line per attempt, appended and fsync'd after every batch;
  - every line carries ``crc`` = SHA-256 (first 16 hex) of the canonical record without ``crc``,
    so manual edits, bit-rot or interleaved writes are detected, never silently trusted;
  - a crash can leave at most one torn (incomplete) final line. Readers ignore it with a warning;
    the runner, which holds the shard lock, moves its bytes to ``<file>.torn-<n>`` and truncates;
  - any other unreadable or mismatching line is fatal: results are never partially trusted.

Item state, derived from all of its records:
  completed / timeout   terminal; the item is never generated again (no duplicate outcomes)
  error                 non-terminal; retried until max_attempts error records exist
A second terminal record for the same item is a fatal integrity error.
"""
import json
import os

from .common import canonical_json, sha256_hex

TERMINAL = ("completed", "timeout")
STATUSES = TERMINAL + ("error",)


class StoreError(Exception):
    pass


def seal(record):
    body = {k: v for k, v in record.items() if k != "crc"}
    return dict(body, crc=sha256_hex(canonical_json(body))[:16])


def _check(rec, where):
    if not isinstance(rec, dict) or "crc" not in rec:
        raise StoreError(f"{where}: not a sealed record")
    if seal(rec)["crc"] != rec["crc"]:
        raise StoreError(f"{where}: checksum mismatch (record modified or corrupted)")
    if rec.get("status") not in STATUSES:
        raise StoreError(f"{where}: unknown status {rec.get('status')!r}")


def read_records(path):
    """(records, torn_tail_bytes). Raises StoreError on any corruption except a torn tail."""
    if not os.path.exists(path):
        return [], b""
    with open(path, "rb") as f:
        data = f.read()
    lines = data.split(b"\n")
    tail = lines.pop()          # b"" when the file ends with a newline
    records = []
    for n, raw in enumerate(lines, 1):
        try:
            rec = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            raise StoreError(f"{path}:{n}: unparseable line ({e})") from e
        _check(rec, f"{path}:{n}")
        records.append(rec)
    return records, tail


def repair_torn_tail(path, tail):
    """Move an incomplete final line aside and truncate it off. Caller must hold the lock."""
    if not tail:
        return None
    size = os.path.getsize(path)
    k = 1
    while os.path.exists(f"{path}.torn-{k}"):
        k += 1
    aside = f"{path}.torn-{k}"
    with open(aside, "xb") as f:
        f.write(tail)
    with open(path, "r+b") as f:
        f.truncate(size - len(tail))
        f.flush()
        os.fsync(f.fileno())
    return aside


def append_records(path, records):
    data = "".join(canonical_json(seal(r)) + "\n" for r in records).encode("utf-8")
    with open(path, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def item_states(records, plan_sha):
    """Fold attempt records into {item_id: {"terminal": rec|None, "errors": [rec...]}}.

    plan_sha: {item_id: item_sha256} for the run's planned items; anything else is fatal.
    """
    states = {}
    for rec in records:
        iid = rec.get("item_id")
        if iid not in plan_sha:
            raise StoreError(f"record for unplanned item {iid!r}")
        if rec.get("item_sha256") != plan_sha[iid]:
            raise StoreError(f"record for {iid} was made from different item content")
        st = states.setdefault(iid, {"terminal": None, "errors": []})
        if st["terminal"] is not None:
            raise StoreError(f"duplicate outcome: {iid} already has a terminal record")
        if rec["status"] in TERMINAL:
            st["terminal"] = rec
        else:
            st["errors"].append(rec)
    return states
