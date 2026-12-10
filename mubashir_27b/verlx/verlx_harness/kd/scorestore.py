"""Resumable, hash-checked store of teacher scores (one safetensors file per sequence).

Layout
    <root>/manifest.json   write-once run identity: teacher provenance (repo, revision, config/tokenizer hashes),
                           k, close id, code commit, input-set hash. A resume with ANY difference is refused.
    <root>/seq/<id>.safetensors   positions, topk_ids, topk_logp, p_close, target_logp, topk_mass
    <root>/done.jsonl      append-only ledger: {"id", "input_sha256", "file_sha256", "positions"}

Crash safety: each file is written to a temporary name, fsynced and renamed; the ledger line is appended
after the rename. On resume, a ledger entry counts only if its file exists and its hash matches, so a torn
write is re-scored instead of trusted. Disk space is checked before a super-batch is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .ckpt import sha256_file
from .teacher import validate_scores

KEYS = ("positions", "topk_ids", "topk_logp", "p_close", "target_logp", "topk_mass")
BYTES_PER_POSITION = lambda k: k * 8 + 20        # int32 id + fp32 logp per entry, plus four scalars  # noqa: E731


class StoreError(RuntimeError):
    pass


_HELD = {}          # store realpath -> [open lock file, pid, writer-handle count] held by THIS process


def _acquire_writer(root: Path) -> str:
    """Canonical per-store writer lock for every entry point (review 9e1c3a35 N5): a kernel flock on a file that is
    never deleted, so no stale-lock reclamation exists; the kernel releases it when the holding process ends. Held per
    process: the same process may reopen a store it writes; any other process is refused."""
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    key = str(root.resolve())
    held = _HELD.get(key)
    if held is not None and held[1] == os.getpid():
        held[2] += 1                                       # another handle in the same process: counted
        return key
    f = open(root / ".writer.lock", "a")                   # (a forked child never inherits ownership: pid check)
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise StoreError(f"another process is writing the score store {root}") from None
    _HELD[key] = [f, os.getpid(), 1]
    return key


def _owns(key) -> bool:
    held = _HELD.get(key)
    return held is not None and held[1] == os.getpid()


def ids_sha256(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()


def input_set_sha256(seqs) -> str:
    h = hashlib.sha256()
    for s in sorted(seqs, key=lambda s: s["id"]):
        h.update(f"{s['id']}:{int(s['score_from'])}:{ids_sha256(s['ids'])}\n".encode())
    return h.hexdigest()


def content_sha256(rec: dict, meta: dict) -> str:
    """Canonical hash of a score record: tensor dtypes, shapes and bytes in KEYS order, plus sorted metadata.
    safetensors writes its header map in a nondeterministic order, so file bytes are NOT reproducible across
    runs; this hash is (file_sha256 is kept for corruption detection of the specific file)."""
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for k in KEYS:
        t = rec[k].contiguous()
        h.update(f"{k}:{t.dtype}:{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _safe_id(sid: str) -> str:
    if not sid or any(c in sid for c in "/\\\0") or sid.startswith("."):
        raise StoreError(f"unsafe sequence id {sid!r}")
    return sid


class ScoreStore:
    def __init__(self, root, manifest: dict, min_free_bytes: int = 1 << 30, writer: bool = True):
        self.root = Path(root)
        self._lock_key = None
        if writer:
            self._lock_key = _acquire_writer(self.root)
        self.seq_dir = self.root / "seq"
        self.ledger = self.root / "done.jsonl"
        self.min_free = min_free_bytes
        self.seq_dir.mkdir(parents=True, exist_ok=True)
        mpath = self.root / "manifest.json"
        canon = json.loads(json.dumps(manifest, sort_keys=True))
        if mpath.exists():
            have = json.loads(mpath.read_text())
            if have != canon:
                diff = sorted(k for k in set(have) | set(canon) if have.get(k) != canon.get(k))
                raise StoreError(f"resume refused: run manifest differs in {diff}")
        else:
            tmp = mpath.with_suffix(".tmp")
            tmp.write_text(json.dumps(canon, indent=1, sort_keys=True))
            os.replace(tmp, mpath)
        self.manifest = canon
        self.k = int(canon["k"])
        self.done = self._read_ledger()

    @classmethod
    def open_existing(cls, root):
        """Open a finished or partial store for reading (training), using the manifest it was written with."""
        m = json.loads((Path(root) / "manifest.json").read_text())
        return cls(root, m, writer=False)

    def close(self) -> None:
        """Release this process's writer lock on the store (it is also released when the process ends)."""
        if self._lock_key is not None:
            held = _HELD.get(self._lock_key)
            if held is not None and held[1] == os.getpid():
                held[2] -= 1
                if held[2] <= 0:                           # released only when the last writer handle closes
                    held[0].close()
                    _HELD.pop(self._lock_key, None)
            self._lock_key = None

    def _read_ledger(self) -> dict:
        done = {}
        if not self.ledger.exists():
            return done
        for line in self.ledger.read_text().splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue                                  # torn last line from a crash
            done[e["id"]] = e
        return done

    def is_done(self, seq) -> bool:
        e = self.done.get(seq["id"])
        if e is None or e["input_sha256"] != ids_sha256(seq["ids"]):
            return False
        p = self.seq_dir / f"{_safe_id(seq['id'])}.safetensors"
        return p.is_file() and sha256_file(p) == e["file_sha256"]

    def pending(self, seqs) -> list:
        return [s for s in seqs if not self.is_done(s)]

    def check_space(self, n_positions: int) -> None:
        need = n_positions * BYTES_PER_POSITION(self.k) + self.min_free
        free = shutil.disk_usage(self.root).free
        if free < need:
            raise StoreError(f"insufficient disk space: need {need} bytes, {free} free under {self.root}")

    def put(self, seq, rec: dict, batch_context: dict | None = None) -> None:
        if self._lock_key is None or not _owns(self._lock_key):
            raise StoreError(f"{self.root}: write through a read-only or closed handle (no writer lock held)")
        n = len(seq["ids"]) - int(seq["score_from"])
        a = int(seq["score_from"])
        if rec["positions"].numel() != n or not torch.equal(rec["positions"].long().cpu(),
                                                            torch.arange(a - 1, len(seq["ids"]) - 1)):
            raise StoreError(f"{seq['id']}: scored positions are not exactly {a - 1}..{len(seq['ids']) - 2} in order")
        validate_scores(rec, vocab=int(self.manifest["vocab_size"]), k=self.k, **self._context(seq["ids"], rec))
        sid = _safe_id(seq["id"])
        final = self.seq_dir / f"{sid}.safetensors"
        tmp = self.seq_dir / f".{sid}.tmp"
        meta = {"id": sid, "input_sha256": ids_sha256(seq["ids"]), "score_from": str(int(seq["score_from"]))}
        try:
            save_file({k: rec[k].contiguous() for k in KEYS}, str(tmp), metadata=meta)
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, final)
            entry = {"id": sid, "input_sha256": meta["input_sha256"], "file_sha256": sha256_file(final),
                     "content_sha256": content_sha256(rec, meta), "positions": n}
            if batch_context is not None:                    # execution context, not content (independent review b2cd9e5d S8)
                entry["batch_context"] = batch_context
            if self.ledger.exists() and self.ledger.stat().st_size:
                with open(self.ledger, "rb") as f:          # a crash can leave a torn last line without "\n";
                    f.seek(-1, os.SEEK_END)                  # never glue a new entry onto it
                    torn = f.read(1) != b"\n"
            else:
                torn = False
            with open(self.ledger, "a") as f:
                if torn:
                    f.write("\n")
                f.write(json.dumps(entry, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise StoreError(f"storage failure writing {sid}: {e}") from None
        self.done[sid] = entry

    def get(self, sid: str, ids=None) -> dict:
        e = self.done.get(sid)
        if e is None:
            raise StoreError(f"{sid} not scored")
        p = self.seq_dir / f"{_safe_id(sid)}.safetensors"
        if sha256_file(p) != e["file_sha256"]:
            raise StoreError(f"{sid}: score file hash mismatch (corrupt or replaced)")
        if ids is not None and ids_sha256(ids) != e["input_sha256"]:
            raise StoreError(f"{sid}: stored scores belong to a different token sequence")
        rec = load_file(str(p))
        validate_scores(rec, vocab=int(self.manifest["vocab_size"]), k=self.k, **self._context(ids, rec))
        self._check_positions(sid, e, p, rec, ids)
        return rec

    @staticmethod
    def _check_positions(sid, e, path, rec, ids) -> None:
        """put() writes positions exactly score_from - 1 .. len(ids) - 2; get() re-checks it on read (Phase 5.6): the
        ledger's position count, contiguity, the end at len(ids) - 2 when the ids are given, and the file's own
        metadata (id, score_from) when present."""
        from safetensors import safe_open
        pos = rec["positions"].long()
        n = pos.numel()
        if "positions" in e and int(e["positions"]) != n:
            raise StoreError(f"{sid}: {n} stored positions, the ledger records {e['positions']}")
        if n and not torch.equal(pos, torch.arange(int(pos[0]), int(pos[0]) + n)):
            raise StoreError(f"{sid}: stored positions are not contiguous and increasing")
        if ids is not None and n and (int(pos[0]) != len(ids) - n - 1 or int(pos[0]) < 0):
            raise StoreError(f"{sid}: stored positions {int(pos[0])}..{int(pos[-1])} do not end at len(ids) - 2 = "
                             f"{len(ids) - 2}")
        with safe_open(str(path), "pt") as f:
            meta = f.metadata() or {}
        if meta.get("id") not in (None, sid):
            raise StoreError(f"{sid}: score file carries the id {meta.get('id')!r}")
        if n and meta.get("score_from") is not None and int(pos[0]) != int(meta["score_from"]) - 1:
            raise StoreError(f"{sid}: stored positions start at {int(pos[0])}, the file's score_from is "
                             f"{meta['score_from']}")

    def _context(self, ids, rec) -> dict:
        """Close id and scored target tokens for validate_scores' cross-checks. H4 placeholder stores (random ids,
        fixed p_close) are exempt: they are marked as not a teacher and never pass kd_train's teacher checks."""
        if self.manifest.get("h4_placeholder") or self.manifest.get("synthetic"):
            return {}
        ctx = {"close_id": int(self.manifest["close_id"])} if self.manifest.get("close_id") is not None else {}
        pos = rec["positions"].long()
        if ids is not None and pos.numel() and int(pos.max()) + 1 < len(ids) and int(pos.min()) >= 0:
            ctx["target_ids"] = torch.as_tensor(list(ids)).long()[pos + 1]
        return ctx


def run_manifest(teacher, seqs, k: int, close_id: int, code_commit: str, extra: dict | None = None) -> dict:
    ident = {k: v for k, v in teacher.provenance.items() if k != "root"}    # identity = revision + hashes, not path
    m = {"teacher": ident, "k": k, "close_id": int(close_id), "vocab_size": int(teacher.cfg.vocab_size),
         "code_commit": code_commit, "input_set_sha256": input_set_sha256(seqs), "n_sequences": len(seqs)}
    m.update(extra or {})
    return m


def run_scoring(teacher, seqs, store: ScoreStore, close_id: int, super_batch_tokens: int = 200_000,
                micro_batch_tokens: int = 16384, log=print) -> dict:
    """Score every pending sequence in super-batches; each super-batch is one layer-streamed pass. Interrupted
    runs resume from the ledger. Returns a summary (sequences, positions, wall time per super-batch)."""
    # (length, id): the super-batches, and so the micro-batch composition that changes bf16 rounding, depend only on
    # the sequence SET (input_set_sha256 is order-free), never on the order of the input file (Phase 5.6)
    long = sorted(str(s["id"]) for s in seqs if len(s["ids"]) > int(micro_batch_tokens))
    if long:   # independent review R1 M2: a longer row would be scored alone with a padded length the qualification never ran
        raise StoreError(f"{len(long)} sequence(s) longer than micro_batch_tokens {micro_batch_tokens} (the qualified "
                         f"setting); refusing to score them in an unqualified singleton group, e.g. {long[:3]}")
    todo = sorted(store.pending(seqs), key=lambda s: (len(s["ids"]), str(s["id"])))
    summary = {"skipped_done": len(seqs) - len(todo), "scored": 0, "positions": 0, "passes": []}
    i = 0
    while i < len(todo):
        batch, toks = [], 0
        while i < len(todo) and (not batch or toks + len(todo[i]["ids"]) <= super_batch_tokens):
            batch.append(todo[i])
            toks += len(todo[i]["ids"])
            i += 1
        store.check_space(sum(len(s["ids"]) - int(s["score_from"]) for s in batch))
        import time
        t0 = time.time()
        recs = teacher.score(batch, close_id=close_id, k=store.k, micro_batch_tokens=micro_batch_tokens)
        ctx = getattr(teacher, "last_batch_context", None) or {}
        sb = len(summary["passes"])
        for s, r in zip(batch, recs):
            c = ctx.get(str(s["id"]))
            store.put(s, r, batch_context=None if c is None else {**c, "super_batch": sb, "resumed": bool(
                summary["skipped_done"])})
        dt = time.time() - t0
        n = sum(r["positions"].numel() for r in recs)
        summary["scored"] += len(batch)
        summary["positions"] += n
        summary["passes"].append({"sequences": len(batch), "tokens": toks, "seconds": round(dt, 3)})
        log(f"[score] pass {len(summary['passes'])}: {len(batch)} seqs, {toks} tokens, {dt:.1f}s")
    return summary
