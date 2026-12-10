"""Apptainer sandbox backend for model-generated code .

Status: UNQUALIFIED. ``isolation_qualified`` is False until a qualification record
(sandbox/qualify.py output, signed off by the owner) matches this image, flag set and limit
layer. The flag set mirrors the probes MEASURED with trusted code on login-03 and on
<cpu-node> inside Slurm job <job-id> (docs/SANDBOX_QUALIFICATION.md).

Limit layer (integration, from job <job-id>): apptainer's cgroup flags (--memory,
--cpus, --pids-limit) ABORT inside Slurm jobs ("cannot use cgroups - XDG_RUNTIME_DIR not
accessible"), so they are off by default. On compute nodes, limits come from (a) in-container
rlimits set by the wrapper (RLIMIT_AS, FSIZE, CPU, CORE and NPROC), and (b) optionally a
per-run Slurm job step (``step_prefix``, e.g. srun --overlap -n1 -c1 --mem=1G), whose cgroup
enforced OUT_OF_MEMORY and one core in the same job.

Design
------
* Fresh host workdir (under ``work_root``), bound read-write at /work and used as the
  container cwd. Everything else the candidate writes lands in the ephemeral writable
  overlay (64 MiB, apptainer.conf sessiondir max size) and vanishes. /work is a host
  bind, so its size is bounded only by where ``work_root`` lives (MEASURED login-01: ext4).
  A set ``work_root`` is validated before every run (``ensure_work_root``: ours, 0700, not
  a symlink; recreated only when missing under a safe parent) and refused otherwise.
* Syscall filter: ``seccomp_profile`` (sandbox/seccomp/verlx-deny.json), digest pinned in
  ``limit_layer``; a backend without a readable profile is never qualified.
* ``{python}`` maps to the interpreter inside the image, never ``sys.executable``.
* The host apptainer process gets a scrubbed environment (PATH, HOME, LC_ALL, plus
  SLURM_JOB_ID when a step prefix is used, so srun attaches to the enclosing job), so
  APPTAINER_* variables from the login shell cannot add binds or change the image.
* Address-space, fsize, cpu and core rlimits are set inside the container by a tiny
  ``python -I -c`` wrapper that then execs the real argv. ``prlimit`` on the Go starter
  crashes it, so limits are never applied to the starter.
* Outer wall-clock timeout: the starter runs in its own session; on timeout or output
  overflow the whole process group gets SIGKILL. The group is also killed after a normal
  exit to collect stragglers that kept the pipes open.
* stdout and stderr are read by bounded streaming readers that stop after
  ``max_output_bytes + 1`` bytes. Overflow kills the group and sets ``truncated``; the
  harness never buffers unbounded candidate output in RAM.
* The post-run snapshot skips symlinks and non-regular files and is capped by file
  count and total bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from ..execution import TRUNCATED, Backend, ExecResult, InfraError, digest_tree

# Isolation flags. Order matters only for readability; the qualification record pins the
# exact list so that a changed flag set invalidates the record.
FLAGS: tuple = (
    "--containall",
    "--cleanenv",
    "--no-home",
    "--no-mount", "hostfs,cwd,tmp",
    "--writable-tmpfs",
    "--pid",
    "--ipc",
    "--uts",
    "--network", "none",
    "--no-privs",
)

# Environment inside the container (apptainer --env). Kept apart from FLAGS: it is
# configuration, not isolation.
CONTAINER_ENV: tuple = (     # HOME is not settable with --env under --containall (apptainer warns)
    "PYTHONDONTWRITEBYTECODE=1",
    "PYTHONHASHSEED=0",
    "LC_ALL=C.UTF-8",
)

WORK_MOUNT = "/work"

# Names of the checks a qualification record must report as pass. Must equal
# sandbox/qualify.py REQUIRED_CHECKS (tested in tests/test_sandbox_contract.py).
REQUIRED_CHECKS: tuple = (
    "network", "filesystem", "credentials", "env", "capabilities",
    "memory", "pids", "cpu_time", "timeout", "hidden_check",
    "seccomp", "tmpfs_fill", "work_fill", "step_cleanup",
)

# Runs inside the container as ``<image python> -I -c WRAPPER AS FSIZE CPU NPROC -- argv...``.
# NPROC 0 means "leave unchanged". RLIMIT_NPROC counts every process of the uid on the host
# (the pid namespace does not change that), so the host passes its current count + a margin.
# Before the rlimits it stacks a second seccomp filter (allowed: NoNewPrivs is 1) that makes
# clone3 return ENOSYS, so glibc falls back to clone, whose CLONE_NEWUSER flag the apptainer
# profile can inspect. Apptainer cannot do this itself: it ignores per-rule errnoRet and returns
# EPERM, and an EPERM clone3 breaks thread creation, even in its own starter (MEASURED login-01
# 2026-10-12). BPF: arch != x86_64 -> allow (apptainer's filter kills foreign arches);
# nr == 435 -> ERRNO|38; else allow. Filter install failure exits 126 (fail closed).
WRAPPER_SOURCE = (
    "import os,resource as r,sys,ctypes as C\n"
    "class F(C.Structure):_fields_=[('c',C.c_ushort),('t',C.c_ubyte),('f',C.c_ubyte),('k',C.c_uint)]\n"
    "class P(C.Structure):_fields_=[('n',C.c_ushort),('p',C.POINTER(F))]\n"
    "i=(F*6)(F(32,0,0,4),F(21,0,3,0xC000003E),F(32,0,0,0),F(21,0,1,435),F(6,0,0,0x50026),F(6,0,0,0x7FFF0000))\n"
    "C.CDLL(None,use_errno=True).prctl(22,2,C.byref(P(6,i)),0,0) and sys.exit('verlx: clone3 filter not installed')\n"
    "a,f,c,n=(int(x) for x in sys.argv[1:5]);v=sys.argv[6:]\n"
    "def L(k,x):r.setrlimit(k,(x,x))\n"
    "L(r.RLIMIT_AS,a);L(r.RLIMIT_FSIZE,f);L(r.RLIMIT_CPU,c);L(r.RLIMIT_CORE,0)\n"
    "n and L(r.RLIMIT_NPROC,n)\n"
    "os.execvp(v[0],v)\n"
)


def host_uid_processes() -> int:
    """Processes of this uid on the host (Linux /proc); 0 where /proc is unavailable."""
    uid, n = os.getuid(), 0
    try:
        names = os.listdir("/proc")
    except OSError:
        return 0
    for name in names:
        if name.isdigit():
            try:
                if os.stat(f"/proc/{name}").st_uid == uid:
                    n += 1
            except OSError:
                pass
    return n

SNAP_FILE_LIMIT = 1 << 16        # bytes kept per file (same as execution._snapshot)
SNAP_MAX_FILES = 256
SNAP_MAX_BYTES = 1 << 20

Runner = Callable[[list, dict, Path], subprocess.Popen]


def check_rel_path(rel) -> None:
    """Refuse anything that is not a plain relative POSIX path inside the workdir."""
    if not isinstance(rel, str) or not rel:
        raise ValueError(f"bad path: {rel!r}")
    if "\x00" in rel or "\\" in rel:
        raise ValueError(f"bad path: {rel!r}")
    if rel.startswith("/"):
        raise ValueError(f"absolute path: {rel!r}")
    for seg in rel.split("/"):
        if seg in ("", ".", ".."):
            raise ValueError(f"path escapes workdir: {rel!r}")


def write_files(work: Path, files: dict) -> None:
    """Write candidate files below ``work``; no component may be a symlink."""
    for rel, text in files.items():
        check_rel_path(rel)
        if not isinstance(text, str):
            raise ValueError(f"file text must be str: {rel!r}")
        cur = work
        parts = rel.split("/")
        for seg in parts[:-1]:
            cur = cur / seg
            if cur.is_symlink():
                raise ValueError(f"symlink in path: {rel!r}")
            cur.mkdir(exist_ok=True)
        dest = cur / parts[-1]
        if dest.is_symlink():
            raise ValueError(f"symlink in path: {rel!r}")
        dest.write_text(text)


def snapshot(root: Path, limit: int = SNAP_FILE_LIMIT, max_files: int = SNAP_MAX_FILES,
             max_bytes: int = SNAP_MAX_BYTES) -> dict:
    """Regular files below root, never following symlinks: a text view capped by count and bytes
    (marked with execution.TRUNCATED when a cap cuts it) plus full-file SHA-256 digests
    (execution.digest_tree) so protected files are verified exactly, whatever the text caps."""
    out = _text_view(root, limit, max_files, max_bytes)
    out.update(digest_tree(root))
    return out


def _text_view(root, limit, max_files, max_bytes) -> dict:
    out: dict = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            if len(out) >= max_files or total >= max_bytes:
                out[TRUNCATED] = f"more than {max_files} files or {max_bytes} bytes"
                return out
            p = os.path.join(dirpath, name)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
                continue
            take = min(limit, max_bytes - total)
            try:
                with open(p, "rb") as fh:
                    data = fh.read(take)
            except OSError:
                continue
            total += len(data)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            if len(data) < st.st_size:
                out[TRUNCATED] = f"{rel} longer than {limit} bytes"
            out[rel] = data.decode("utf-8", "replace")
    return out


def sha256_file(path) -> str | None:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


class UnsafeWorkRoot(InfraError):
    """work_root failed validation; nothing was executed (fail closed)."""
    reason = "unsafe_work_root"


class WorkDirLost(InfraError):
    """The per-run /work dir or its work_root vanished or was replaced while the run was in
    flight (MEASURED jobs <job-id>/<job-id>: /dev/shm/verlx-sbx removed by the node). The run's
    output is discarded and the path is never read: it may now be someone else's."""
    reason = "work_dir_lost"


def _ident(path) -> tuple | None:
    """(dev, ino, uid, is_dir) by lstat, never following a symlink; None if it is gone."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_uid, stat.S_ISDIR(st.st_mode))


def ensure_work_root(path) -> dict:
    """Validate the parent of the per-run /work dirs before every run; return what was found.

    MEASURED job <job-id> pass A: /dev/shm/verlx-sbx vanished between runs and the next
    mkdtemp crashed the qualification. /dev/shm is world-writable, so the directory must be
    ours, a real directory (lstat: a symlink is refused, never followed) and closed to group
    and other. It is recreated only when missing and only under a parent that nobody else
    can rename it in (owned by root or us; sticky if group/other-writable). An existing
    directory in an unsafe state is refused, never repaired. Once it passes, other users
    cannot swap it (sticky parent) or anything inside it (0700), so the mkdtemp that follows
    is not racy against them.
    """
    p = str(path)
    if not os.path.isabs(p) or os.path.normpath(p) != p:
        raise UnsafeWorkRoot(f"work_root must be an absolute normalised path: {p!r}")
    uid = os.getuid()
    try:
        pst = os.stat(os.path.dirname(p))
    except OSError as e:
        raise UnsafeWorkRoot(f"work_root parent unusable: {e.strerror}") from None
    if not stat.S_ISDIR(pst.st_mode):
        raise UnsafeWorkRoot("work_root parent is not a directory")
    if pst.st_uid not in (0, uid):
        raise UnsafeWorkRoot("work_root parent owned by another user")
    if pst.st_mode & 0o022 and not pst.st_mode & stat.S_ISVTX:
        raise UnsafeWorkRoot("work_root parent is group/other-writable without the sticky bit")
    recreated = False
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        try:
            os.mkdir(p, 0o700)
            recreated = True
        except FileExistsError:      # someone created it first: validate whatever is there now
            pass
        st = os.lstat(p)
    if stat.S_ISLNK(st.st_mode):
        raise UnsafeWorkRoot("work_root is a symlink")
    if not stat.S_ISDIR(st.st_mode):
        raise UnsafeWorkRoot("work_root is not a directory")
    if st.st_uid != uid:
        raise UnsafeWorkRoot("work_root owned by another user")
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise UnsafeWorkRoot(f"work_root mode {stat.S_IMODE(st.st_mode):o} is open to group/other")
    return {"recreated": recreated, "ino": st.st_ino}


def work_root_state(path) -> dict:
    """Metadata only (never names or contents) of work_root, for diagnostic logs."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return {"exists": False}
    except OSError as e:
        return {"exists": None, "error": e.strerror}
    d = {"exists": True, "type": "dir" if stat.S_ISDIR(st.st_mode) else
         "symlink" if stat.S_ISLNK(st.st_mode) else "other",
         "own": st.st_uid == os.getuid(), "mode": f"{stat.S_IMODE(st.st_mode):o}",
         "ino": st.st_ino, "ctime": round(st.st_ctime, 3)}
    if d["type"] == "dir" and d["own"]:
        try:
            d["entries"] = len(os.listdir(path))
        except OSError as e:
            d["entries_error"] = e.strerror
    return d


def default_runner(cmd: list, env: dict, cwd: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)


class _Reader(threading.Thread):
    """Reads one pipe until EOF or until more than ``cap`` bytes arrived."""

    def __init__(self, stream, cap: int, overflow: threading.Event):
        super().__init__(daemon=True)
        self.fd = stream.fileno()
        self.cap = cap
        self.overflow = overflow
        self.buf = bytearray()
        self.truncated = False

    def run(self) -> None:
        want = self.cap + 1
        while True:
            try:
                chunk = os.read(self.fd, min(65536, want - len(self.buf)))
            except (OSError, ValueError):
                break
            if not chunk:
                break
            self.buf += chunk
            if len(self.buf) > self.cap:
                self.truncated = True
                self.overflow.set()
                break


def _signal_group(proc: subprocess.Popen, sig) -> None:
    for target in (lambda: os.killpg(proc.pid, sig), lambda: os.kill(proc.pid, sig)):
        try:
            target()
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _kill_group(proc: subprocess.Popen, term_grace_s: float = 2.0) -> None:
    """SIGTERM first, then SIGKILL. With a Slurm step prefix, srun forwards SIGTERM and ends
    the step; a SIGKILLed srun cannot, and its step could outlive it (integration)."""
    if proc.poll() is None:
        _signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=term_grace_s)
        except subprocess.TimeoutExpired:
            pass
    _signal_group(proc, signal.SIGKILL)


class ApptainerBackend(Backend):
    name = "apptainer"

    def __init__(self, image, record, *, apptainer: str = "apptainer",
                 image_python: str = "/usr/local/bin/python3",
                 memory: str = "1G", memory_swap: str = "1G", cpus: str = "1",
                 pids_limit: int = 64, cgroup_flags: bool = False,
                 address_space_bytes: int = 2 << 30,
                 step_prefix: tuple = (),
                 step_job_id: str | None = None,
                 nproc_margin: int = 64,
                 seccomp_profile: str | None = None,
                 work_root: str | None = None,
                 diag_log: str | None = None,
                 count_processes: Callable[[], int] | None = None,
                 host_path: str | None = None,
                 runner: Runner | None = None,
                 digest: Callable[[object], str | None] | None = None,
                 kill_grace_s: float = 5.0):
        self.image = Path(image)
        self.record = Path(record)
        self.apptainer = apptainer
        self.image_python = image_python
        self.memory = memory
        self.memory_swap = memory_swap
        self.cpus = str(cpus)
        self.pids_limit = int(pids_limit)
        self.cgroup_flags = bool(cgroup_flags)
        self.address_space_bytes = int(address_space_bytes)
        self.step_prefix = tuple(step_prefix)
        # srun only runs as a step of the enclosing job when it can see that job's id. The
        # scrubbed host env dropped it, so srun asked for a new allocation and failed with
        # "Invalid account" (MEASURED job <job-id> pass A). Pass the id alone, nothing else.
        self.step_job_id = step_job_id if step_job_id is not None else os.environ.get("SLURM_JOB_ID")
        if self.step_prefix and not (self.step_job_id or "").isdigit():
            raise ValueError("step_prefix needs the enclosing Slurm job id (SLURM_JOB_ID)")
        self.nproc_margin = int(nproc_margin)
        # Syscall filter: apptainer --security seccomp:<profile> (MEASURED login-01 2026-10-12:
        # accepted for a non-root user under setuid apptainer 1.4.1, Seccomp 2, denied calls
        # return EPERM). The profile digest is part of limit_layer, so an edit voids a record.
        self.seccomp_profile = str(Path(seccomp_profile).resolve()) if seccomp_profile else None
        # Parent of the per-run /work dir. /work is a host bind, so writes there escape the
        # 64 MiB container overlay; under /dev/shm they are charged to the run's step memory.
        self.work_root = str(work_root) if work_root else None
        # Optional JSONL of work_root metadata before and after every run (diagnostics only,
        # not part of limit_layer; added after job <job-id>).
        self.diag_log = str(diag_log) if diag_log else None
        self._run_seq = 0
        self.work_root_recreations = 0
        self._count_processes = count_processes or host_uid_processes
        self.host_path = host_path if host_path is not None else os.environ.get("PATH", "/usr/bin:/bin")
        self._runner = runner or default_runner
        self._digest = digest or sha256_file
        self.kill_grace_s = kill_grace_s

    # ---- qualification -----------------------------------------------------------
    @property
    def isolation_qualified(self) -> bool:  # type: ignore[override]
        return self.qualification_failure() is None

    def qualification_failure(self) -> str | None:
        """None when qualified, else a short reason. Never raises."""
        try:
            rec = json.loads(self.record.read_text())
        except (OSError, ValueError):
            return "record missing or unreadable"
        if not isinstance(rec, dict):
            return "record not an object"
        appr = rec.get("owner_approval")
        if not isinstance(appr, dict):
            return "owner_approval missing"
        for key in ("approver", "date"):
            if not isinstance(appr.get(key), str) or not appr[key].strip():
                return f"owner_approval.{key} missing"
        if list(rec.get("flags", [])) != list(FLAGS):
            return "flags differ from FLAGS"
        if not self.seccomp_profile or not self._digest(self.seccomp_profile):
            return "seccomp profile missing or unreadable"
        if rec.get("limit_layer") != self.limit_layer():
            return "limit_layer differs from this backend"
        want = self._digest(self.image)
        if not want or rec.get("image_sha256") != want:
            return "image_sha256 mismatch"
        checks = rec.get("checks")
        if not isinstance(checks, dict):
            return "checks missing"
        for name in REQUIRED_CHECKS:
            c = checks.get(name)
            if not isinstance(c, dict) or c.get("verdict") != "pass":
                return f"check {name} not pass"
        return None

    def limit_layer(self) -> dict:
        """The resource-limit configuration a qualification record must pin."""
        return {"cgroup_flags": self.cgroup_flags, "step_prefix": list(self.step_prefix),
                "address_space_bytes": self.address_space_bytes, "nproc_margin": self.nproc_margin,
                "seccomp_profile_sha256": self._digest(self.seccomp_profile) if self.seccomp_profile else None,
                "wrapper_sha256": hashlib.sha256(WRAPPER_SOURCE.encode()).hexdigest(),
                "work_root": self.work_root}

    # ---- command construction ----------------------------------------------------
    def command(self, work: Path, argv: list, *, wall_s: float, max_file_bytes: int) -> list:
        cmd = [*self.step_prefix, self.apptainer, "exec", *FLAGS]
        if self.seccomp_profile:
            cmd += ["--security", f"seccomp:{self.seccomp_profile}"]
        if self.cgroup_flags:
            cmd += ["--memory", self.memory, "--memory-swap", self.memory_swap,
                    "--cpus", self.cpus, "--pids-limit", str(self.pids_limit)]
        for kv in CONTAINER_ENV:
            cmd += ["--env", kv]
        cmd += ["--bind", f"{work}:{WORK_MOUNT}", "--pwd", WORK_MOUNT, str(self.image)]
        inner = [self.image_python if a == "{python}" else a for a in argv]
        cpu = int(wall_s) + 1
        base = self._count_processes()
        nproc = base + self.nproc_margin if base else 0
        cmd += [self.image_python, "-I", "-c", WRAPPER_SOURCE,
                str(self.address_space_bytes), str(int(max_file_bytes)), str(cpu), str(nproc),
                "--", *inner]
        return cmd

    def host_env(self, work: Path) -> dict:
        env = {"PATH": self.host_path, "HOME": str(work), "LC_ALL": "C.UTF-8"}
        if self.step_prefix:
            env["SLURM_JOB_ID"] = self.step_job_id
        return env

    # ---- execution ---------------------------------------------------------------
    def run(self, files: dict, argv: list, *, wall_s: float, max_output_bytes: int,
            max_file_bytes: int = 1 << 20) -> ExecResult:
        for a in argv:
            if not isinstance(a, str) or "\x00" in a:
                raise ValueError("bad argv")
        self._run_seq += 1
        if self.work_root:
            self._diag("pre", work_root=work_root_state(self.work_root))
            try:
                found = ensure_work_root(self.work_root)
            except UnsafeWorkRoot as e:
                self._diag("refused", reason=str(e))
                raise
            if found["recreated"]:
                self.work_root_recreations += 1
                self._diag("recreated", ino=found["ino"])
        try:
            work = Path(tempfile.mkdtemp(prefix="verlx-sbx-", dir=self.work_root))
        except FileNotFoundError:    # work_root vanished between validation and mkdtemp
            self._diag("lost", stage="mkdtemp")
            raise WorkDirLost("work_root vanished before the run started") from None
        root_id = _ident(self.work_root) if self.work_root else None
        work_id = _ident(work)
        result = None
        intact = True
        try:
            write_files(work, files)
            cmd = self.command(work, argv, wall_s=wall_s, max_file_bytes=max_file_bytes)
            env = self.host_env(work)
            t0 = time.monotonic()
            proc = self._runner(cmd, env, work)
            overflow = threading.Event()
            readers = [_Reader(proc.stdout, max_output_bytes, overflow),
                       _Reader(proc.stderr, max_output_bytes, overflow)]
            for r in readers:
                r.start()
            deadline = t0 + float(wall_s)
            timed_out = False
            while proc.poll() is None:
                if overflow.is_set():
                    break
                now = time.monotonic()
                if now >= deadline:
                    timed_out = True
                    break
                overflow.wait(min(0.02, deadline - now))
            _kill_group(proc)            # timeout, overflow, or straggler cleanup
            try:
                proc.wait(timeout=self.kill_grace_s)
            except subprocess.TimeoutExpired:
                pass
            # Drain before closing: closing first can drop a result line still in the pipe
            # (fix by the mission 6bd49715 coordinator).
            for r in readers:
                r.join(timeout=self.kill_grace_s)
            for s in (proc.stdout, proc.stderr):
                try:
                    s.close()
                except OSError:
                    pass
            wall = time.monotonic() - t0
            truncated = any(r.truncated for r in readers)
            out, err = (bytes(r.buf[:max_output_bytes]) for r in readers)
            # Fail closed before reading anything back: a vanished dir would snapshot as empty
            # (protected files "changed" -> a false unauthorized_side_effect), and a replaced
            # one could be another user's. Either way it is the platform's fault, not the model's.
            lost = [n for n, path, want in (("work_dir", work, work_id),
                                             ("work_root", self.work_root, root_id))
                    if want is not None and _ident(path) != want]
            if lost:
                intact = False
                self._diag("lost", stage="after_run", which=lost, wall_s=round(wall, 2))
                raise WorkDirLost(f"{' and '.join(lost)} vanished or replaced during the run")
            result = ExecResult(
                returncode=None if timed_out else proc.returncode,
                stdout=out.decode("utf-8", "replace"),
                stderr=err.decode("utf-8", "replace"),
                timed_out=timed_out, truncated=truncated, wall_s=wall,
                workdir_after=snapshot(work))
            return result
        finally:
            if intact or _ident(work) == work_id:   # never delete a path that is not ours
                shutil.rmtree(work, ignore_errors=True)
            if self.work_root:
                self._diag("post", work_root=work_root_state(self.work_root),
                           rc=result.returncode if result else None,
                           timed_out=result.timed_out if result else None,
                           wall_s=round(result.wall_s, 2) if result else None)

    def _diag(self, event: str, **detail) -> None:
        if not self.diag_log:
            return
        line = {"t": round(time.time(), 3), "run": self._run_seq, "event": event, **detail}
        try:
            with open(self.diag_log, "a") as fh:
                fh.write(json.dumps(line, sort_keys=True) + "\n")
        except OSError:
            pass                     # diagnostics never change the outcome of a run
