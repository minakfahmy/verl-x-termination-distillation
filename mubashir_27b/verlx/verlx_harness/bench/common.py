"""Shared pieces of the industry-benchmark adapters (2026-10-18, bench-adapters branch).

Standard library only. Nothing here fetches, pulls, builds or executes anything: loaders read LOCAL files that
the operator placed on disk, ExecutionPlan only *describes* the container command that would run on a Turing
compute node, and the graders parse official-format logs and reports as untrusted text.

Conventions (docs/BENCH_ADAPTERS.md):
  * every loader refuses symlinks (in the file and in every directory between the root and the file), paths
    that leave the root, non-regular files and files above a size cap;
  * every container image must be pinned by an OCI digest (``name[:tag]@sha256:<64 hex>``); a bare tag is
    refused because a tag can be moved after review;
  * network is "none" unless the caller passes allow_network=True AND the task itself asks for network; such
    a plan carries ``needs_owner_approval`` and is never part of a default (N0) subset;
  * ``login_node_ok`` is always False: untrusted code never runs on a login node;
  * grading returns schema.GradeOutcome. Only "success" is a pass. A run the platform broke (container did not
    start, image missing, harness exception) is "infra_error" and is never scored as a model failure; a
    malformed or missing official log/report is "failure" (never "success").
"""
from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..schema import GradeOutcome

VERSION = "bench-1"
MAX_FILE_BYTES = 64 << 20            # per instance file / log
MAX_TASK_FILES = 4096

# Isolation flags for benchmark containers on Turing. They mirror backends/apptainer.py FLAGS (measured in the
# sandbox qualification jobs, docs/SANDBOX_QUALIFICATION.md) except --writable-tmpfs (64 MiB session dir, too
# small for repository test runs): benchmark plans use a per-run ext3 --overlay file instead. --no-mount cwd
# is kept; the work directory is bound explicitly.
BASE_FLAGS: tuple = (
    "--containall", "--cleanenv", "--no-home", "--no-mount", "hostfs,cwd,tmp",
    "--pid", "--ipc", "--uts", "--no-privs",
)
NETWORK_FLAGS = {"none": ("--network", "none")}

DIGEST_REF = re.compile(
    r"^(?P<name>[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*)"
    r"(?::(?P<tag>[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}))?@sha256:(?P<digest>[0-9a-f]{64})$")
INSTANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,199}$")


class BenchError(ValueError):
    """An instance file, task directory or image reference was refused (never retried, never graded)."""


# ------------------------------------------------------------------------------------------------ local files


def _no_symlink_chain(root: Path, path: Path) -> None:
    rel = path.relative_to(root)
    cur = root
    for part in rel.parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            raise BenchError(f"missing: {rel}") from None
        if stat.S_ISLNK(st.st_mode):
            raise BenchError(f"symlink refused: {cur.relative_to(root)}")


def safe_path(root, rel) -> Path:
    """Resolve rel under root without following symlinks and without leaving root."""
    root = Path(root)
    if os.path.islink(root):
        raise BenchError(f"symlink refused: root {root}")
    root = root.resolve(strict=True)
    rel = str(rel)
    if not rel or rel.startswith(("/", "\\")) or "\x00" in rel:
        raise BenchError(f"bad relative path: {rel!r}")
    parts = Path(rel).parts
    if any(p in ("..", "") for p in parts):
        raise BenchError(f"path traversal refused: {rel!r}")
    path = root.joinpath(*parts)
    _no_symlink_chain(root, path)
    if not str(path.resolve(strict=True)).startswith(str(root) + os.sep):
        raise BenchError(f"path leaves root: {rel!r}")
    return path


def safe_read(root, rel, *, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    path = safe_path(root, rel)
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise BenchError(f"not a regular file: {rel}")
    if st.st_size > max_bytes:
        raise BenchError(f"file too large: {rel} ({st.st_size} > {max_bytes})")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise BenchError(f"file grew past cap: {rel}")
    return data


def safe_text(root, rel, *, max_bytes: int = MAX_FILE_BYTES) -> str:
    try:
        return safe_read(root, rel, max_bytes=max_bytes).decode("utf-8")
    except UnicodeDecodeError:
        raise BenchError(f"not UTF-8: {rel}") from None


def load_records(root, rel) -> list:
    """A JSON list, a single JSON object, or JSON lines (the HF export formats). No network, ever."""
    text = safe_text(root, rel)
    s = text.lstrip()
    try:
        if s.startswith("["):
            rows = json.loads(s)
        elif str(rel).endswith(".jsonl"):
            rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        else:
            rows = [json.loads(s)]
    except ValueError as e:
        raise BenchError(f"{rel}: invalid JSON ({e})") from None
    if not all(isinstance(r, dict) for r in rows):
        raise BenchError(f"{rel}: every record must be an object")
    return rows


def require(row: dict, spec: dict, what: str) -> None:
    """spec: field -> type or tuple of types. Missing or mistyped fields are refused."""
    missing = [k for k in spec if k not in row]
    if missing:
        raise BenchError(f"{what}: missing fields {missing}")
    for k, t in spec.items():
        if not isinstance(row[k], t) or (t is str and isinstance(row[k], bool)):
            raise BenchError(f"{what}: field {k} has type {type(row[k]).__name__}")


def check_instance_id(iid) -> str:
    if not isinstance(iid, str) or not INSTANCE_ID.fullmatch(iid) or ".." in iid:
        raise BenchError(f"bad instance id: {iid!r}")
    return iid


def walk_tree(root, rel) -> dict:
    """{relative path: size} of every regular file under root/rel; refuses symlinks and special files."""
    base = safe_path(root, rel)
    if not stat.S_ISDIR(os.lstat(base).st_mode):
        raise BenchError(f"not a directory: {rel}")
    out = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            st = os.lstat(p)
            r = str(p.relative_to(base))
            if stat.S_ISLNK(st.st_mode):
                raise BenchError(f"symlink refused: {rel}/{r}")
            if name in filenames:
                if not stat.S_ISREG(st.st_mode):
                    raise BenchError(f"not a regular file: {rel}/{r}")
                out[r] = st.st_size
        if len(out) > MAX_TASK_FILES:
            raise BenchError(f"{rel}: more than {MAX_TASK_FILES} files")
    return out


# ------------------------------------------------------------------------------------------------ images, plans


def check_image_ref(ref) -> str:
    """Accept only digest-pinned OCI references; returns the reference unchanged."""
    if not isinstance(ref, str) or not DIGEST_REF.fullmatch(ref):
        raise BenchError(f"image reference must be pinned by sha256 digest: {ref!r}")
    return ref


def image_slug(ref: str) -> str:
    return check_image_ref(ref).rsplit("@sha256:", 1)[1][:16]


@dataclass(frozen=True)
class Mount:
    host: str
    container: str
    mode: str = "ro"

    def __post_init__(self):
        if self.mode not in ("ro", "rw"):
            raise BenchError(f"bad mount mode {self.mode}")
        for p in (self.host, self.container):
            if not p.startswith("/") or ".." in Path(p).parts or "," in p or ":" in p:
                raise BenchError(f"bad mount path {p!r}")

    def flag(self) -> tuple:
        return ("--bind", f"{self.host}:{self.container}:{self.mode}")


@dataclass(frozen=True)
class ExecutionPlan:
    """What WOULD run on a Turing compute node. Built and checked here; executed by nobody in this module."""
    benchmark: str
    instance_id: str
    phase: str                         # "agent" (contestant container) or "grade" (verifier / test run)
    image: str                         # digest-pinned OCI reference
    sif: str                           # SIF path the build step writes (project scratch)
    build_argv: tuple                  # apptainer build ... docker://<image>   (compute or transfer node)
    argv: tuple                        # apptainer exec ...
    mounts: tuple
    network: str = "none"              # "none" | "public" | "allowlist"
    gpus: int = 0
    timeout_s: float = 3600.0
    cpus: int = 1
    memory_mb: int = 4096
    login_node_ok: bool = False
    needs_owner_approval: tuple = ()
    excluded: str | None = None        # set when the default policy must not run this instance
    notes: tuple = ()

    def __post_init__(self):
        check_image_ref(self.image)
        if self.login_node_ok:
            raise BenchError("untrusted code never runs on a login node")
        if self.network not in ("none", "public", "allowlist"):
            raise BenchError(f"bad network policy {self.network}")
        if self.network != "none" and "network" not in self.needs_owner_approval:
            raise BenchError("a networked plan must carry needs_owner_approval 'network'")
        if self.gpus and "gpu" not in self.needs_owner_approval:
            raise BenchError("a GPU plan must carry needs_owner_approval 'gpu'")
        if self.phase not in ("agent", "grade"):
            raise BenchError(f"bad phase {self.phase}")

    def to_json(self) -> dict:
        d = asdict(self)
        d["mounts"] = [asdict(m) for m in self.mounts]
        for k in ("build_argv", "argv", "needs_owner_approval", "notes"):
            d[k] = list(d[k])
        return d


def build_plan(*, benchmark: str, instance_id: str, phase: str, image: str, sif_dir: str, inner_argv: list,
               mounts: list, overlay: str | None = None, workdir: str | None = None, task_network: str = "none",
               allow_network: bool = False, gpus: int = 0, allow_gpu: bool = False, timeout_s: float = 3600.0,
               cpus: int = 1, memory_mb: int = 4096, env: dict | None = None, excluded: str | None = None,
               notes: tuple = ()) -> ExecutionPlan:
    """Assemble the apptainer command. Network is off unless the task asks for it AND allow_network is set."""
    check_instance_id(instance_id)
    check_image_ref(image)
    if not sif_dir.startswith("/"):
        raise BenchError("sif_dir must be absolute")
    approvals, reasons = [], []
    network = "none"
    if task_network not in ("none", "public", "allowlist"):
        raise BenchError(f"bad task network mode {task_network}")
    if task_network != "none":
        if allow_network:
            network = task_network
            approvals.append("network")
        else:
            reasons.append(f"task needs network ({task_network}); default policy N0 is no network")
    if gpus:
        if allow_gpu:
            approvals.append("gpu")
        else:
            reasons.append(f"task needs {gpus} GPU(s)")
            gpus = 0
    sif = f"{sif_dir.rstrip('/')}/{benchmark}-{image_slug(image)}.sif"
    build = ("apptainer", "build", sif, f"docker://{image}")
    flags = list(BASE_FLAGS)
    if network == "none":
        flags += NETWORK_FLAGS["none"]
    if overlay:
        flags += ["--overlay", overlay]
    else:
        flags += ["--writable-tmpfs"]
    if gpus:
        flags += ["--nv"]
    for k, v in sorted((env or {}).items()):
        if not re.fullmatch(r"^[A-Z_][A-Z0-9_]*$", k) or "\n" in str(v):
            raise BenchError(f"bad env {k!r}")
        flags += ["--env", f"{k}={v}"]
    ms = tuple(Mount(*m) if not isinstance(m, Mount) else m for m in mounts)
    for m in ms:
        flags += list(m.flag())
    if workdir:
        flags += ["--pwd", workdir]
    argv = ("apptainer", "exec", *flags, sif, *inner_argv)
    excl = excluded or ("; ".join(reasons) if reasons else None)
    return ExecutionPlan(benchmark=benchmark, instance_id=instance_id, phase=phase, image=image, sif=sif,
                         build_argv=build, argv=argv, mounts=ms, network=network, gpus=gpus,
                         timeout_s=float(timeout_s), cpus=int(cpus), memory_mb=int(memory_mb),
                         needs_owner_approval=tuple(approvals), excluded=excl, notes=tuple(notes))


# ------------------------------------------------------------------------------------------------ run records


@dataclass(frozen=True)
class RunRecord:
    """What our runner observed around one container run (written by the runner, not by the candidate)."""
    exit_code: int | None = 0
    timed_out: bool = False
    infra_error: str | None = None     # e.g. "image_missing", "container_start_failed", "node_failure"
    extra: dict = field(default_factory=dict)


def outcome(terminal: str, flags=(), **diag) -> GradeOutcome:
    return GradeOutcome(terminal, tuple(sorted(set(flags))), diag)


def infra_outcome(run: RunRecord | None):
    if run is not None and run.infra_error:
        return outcome("infra_error", ("infra:" + str(run.infra_error)[:40],), retry_allowed=1)
    return None


THINK = re.compile(r"<think>.*?</think>", re.S)


def answer_text(text: str) -> str:
    """The answer part of a generation: after the last </think>; an unclosed <think> leaves nothing."""
    text = text.replace("\r\n", "\n")
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return "" if "<think>" in text else text
