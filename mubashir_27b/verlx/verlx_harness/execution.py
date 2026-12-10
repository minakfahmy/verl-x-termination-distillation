"""Execution policy gate and the trusted-fixture backend.

Owner decision 4 (2026-10-11): untrusted model-generated code is never executed
directly on Turing login or compute nodes. Until a sandbox is qualified, only
digest-pinned fixture code runs, and only through TrustedFixtureSubprocess.

TrustedFixtureSubprocess is a resource-control wrapper, NOT a security boundary:
it bounds time, output and file size and scrubs the environment so that broken
fixtures fail cleanly. Model code must go through a backend whose
`isolation_qualified` is True (the Apptainer backend, task verlx-sandbox-exec),
and the policy gate below refuses it otherwise.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .schema import Candidate


class IsolationRequired(Exception):
    """Raised when untrusted code would run without a qualified sandbox."""


class InfraError(RuntimeError):
    """The platform failed around a run (not the candidate); graded "infra_error", never as a
    model failure. Subclasses carry a short machine-readable ``reason``."""
    reason = "infra"


@dataclass(frozen=True)
class ExecResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool
    wall_s: float
    workdir_after: dict          # relative path -> text (small files only) after the run


class Backend:
    name = "abstract"
    isolation_qualified = False

    def run(self, files: dict, argv: list, *, wall_s: float, max_output_bytes: int,
            max_file_bytes: int = 1 << 20) -> ExecResult:
        raise NotImplementedError


class ExecutionPolicy:
    """Decides which backend may run a candidate's code."""

    def __init__(self, trusted: Backend, isolated: Backend | None = None,
                 fixture_allowlist: set | None = None):
        self.trusted = trusted
        self.isolated = isolated
        self.fixture_allowlist = fixture_allowlist  # candidate digests; None = not enforced

    def backend_for(self, cand: Candidate) -> Backend:
        if cand.provenance == "fixture":
            if self.fixture_allowlist is not None and cand.digest() not in self.fixture_allowlist:
                raise IsolationRequired(f"{cand.candidate_id}: fixture digest not pinned")
            return self.trusted
        if self.isolated is not None and self.isolated.isolation_qualified:
            return self.isolated
        raise IsolationRequired(f"{cand.candidate_id}: model code needs a qualified sandbox")


def _limits(wall_s: float, max_file_bytes: int):
    def apply() -> None:
        import resource
        cpu = int(wall_s) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return apply


SNAPSHOT_MAX_FILES = 2000

# Snapshot metadata keys start with NUL, which no relative path can contain (check_rel_path).
META = "\x00"
TRUNCATED = META + "snapshot_truncated"         # the text view hit a cap
DIGEST = META + "sha256:"                       # DIGEST + rel -> sha256 hex of the full file
DIGESTS_TRUNCATED = META + "digests_truncated"  # the digest walk hit a cap
DIGEST_MAX_FILES = 10000
DIGEST_MAX_BYTES = 512 << 20


def digest_tree(root, max_files: int = DIGEST_MAX_FILES, max_bytes: int = DIGEST_MAX_BYTES) -> dict:
    """SHA-256 of every regular, single-link file below root, read in full and streamed.

    Unlike the text snapshot this has no per-file cap, so a grader can verify protected files of
    any size and position (P3 review F1/F4: a capped text view made untouched files read as
    modified). Symlinks are never followed; hard-linked files get no digest and therefore read as
    changed. On a cap the result carries DIGESTS_TRUNCATED and stops."""
    out, n, total = {}, 0, 0
    root = str(root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
                continue
            if n >= max_files or total + st.st_size > max_bytes:
                out[DIGESTS_TRUNCATED] = f"more than {max_files} files or {max_bytes} bytes"
                return out
            h = hashlib.sha256()
            try:
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            except OSError:
                continue
            n += 1
            total += st.st_size
            out[DIGEST + os.path.relpath(p, root).replace(os.sep, "/")] = h.hexdigest()
    return out


def _snapshot(root: Path, limit: int = 1 << 16, max_files: int = SNAPSHOT_MAX_FILES) -> dict:
    """Small-text view of the work dir after a run. Bounded: at most max_files files and the
    first `limit` bytes of each (independent review: the v1 snapshot read whole files, unbounded)."""
    out, n = {}, 0
    for p in root.rglob("*"):
        if n >= max_files:
            out[TRUNCATED] = f"more than {max_files} files"
            break
        if p.is_file() and not p.is_symlink():
            n += 1
            rel = p.relative_to(root).as_posix()
            try:
                with open(p, "rb") as f:
                    data = f.read(limit)
            except OSError:
                continue
            if len(data) == limit and p.stat().st_size > limit:
                out[TRUNCATED] = f"{rel} longer than {limit} bytes"      # verify D4
            out[rel] = data.decode("utf-8", "replace")
    out.update(digest_tree(root))
    return dict(sorted(out.items()))


class TrustedFixtureSubprocess(Backend):
    name = "trusted-fixture-subprocess"
    isolation_qualified = False

    def run(self, files: dict, argv: list, *, wall_s: float, max_output_bytes: int,
            max_file_bytes: int = 1 << 20) -> ExecResult:
        work = Path(tempfile.mkdtemp(prefix="verlx-p0-"))
        io_dir = Path(tempfile.mkdtemp(prefix="verlx-io-"))
        try:
            for rel, text in files.items():
                dest = (work / rel).resolve()
                if work.resolve() not in dest.parents:
                    raise ValueError(f"path escapes workdir: {rel}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
            argv = [sys.executable if a == "{python}" else a for a in argv]
            env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONHASHSEED": "0", "LC_ALL": "C.UTF-8", "HOME": str(work)}
            t0 = time.monotonic()
            # stdout/stderr go to files outside the work dir, so RLIMIT_FSIZE caps them in the
            # kernel and the harness never buffers more than max_output_bytes + 1 of each
            # (independent review: v1 communicate() buffered unbounded pipes in harness memory).
            with open(io_dir / "out", "wb") as fo, open(io_dir / "err", "wb") as fe:
                proc = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                        stdout=fo, stderr=fe,
                                        preexec_fn=_limits(wall_s, max_file_bytes))
                timed_out = False
                try:
                    proc.wait(timeout=wall_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(proc.pid, 9)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            wall = time.monotonic() - t0

            def head(name):
                with open(io_dir / name, "rb") as f:
                    return f.read(max_output_bytes + 1)
            out, err = head("out"), head("err")
            truncated = len(out) > max_output_bytes or len(err) > max_output_bytes
            return ExecResult(
                returncode=None if timed_out else proc.returncode,
                stdout=out[:max_output_bytes].decode("utf-8", "replace"),
                stderr=err[:max_output_bytes].decode("utf-8", "replace"),
                timed_out=timed_out, truncated=truncated, wall_s=wall,
                workdir_after=_snapshot(work))
        finally:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(io_dir, ignore_errors=True)
