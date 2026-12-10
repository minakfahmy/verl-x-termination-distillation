"""seatbelt-2: restricted execution of untrusted Python (model-generated code, independent second
implementations) for Stage 2 scoring. seatbelt-1 (sandbox.py) is frozen for the Stage 1 B5C results
and is not modified; this is a separate, versioned controller.

Only macOS Seatbelt (sandbox-exec) is supported; run() refuses anywhere else (Turing compute nodes
refuse unprivileged user namespaces, so there is no comparable isolation there).

Changes vs seatbelt-1 (weaknesses W1-W5 found by re-probing seatbelt-1; the Stage 2B plan is not in this repository):
  W1  exit code 0 is no longer a pass signal. Callers score by comparing files the program writes
      (with a separate observer, not in this repository) against values that never enter the sandbox.
  W2  file metadata (stat/lstat/access) is limited to the readable set plus the ancestors of the
      allowed roots, so the existence and size of the user's files no longer leak.
  W3  an RSS watchdog kills the process above mem_bytes (macOS does not enforce RLIMIT_AS).
  W4  stdout/stderr go to files capped by RLIMIT_FSIZE; the controller reads at most `tail` bytes.
  W5  USER / LOGNAME are set (torch calls getpass.getuser()), so torch and numpy import.
Also new: RLIMIT_NOFILE, a per-run layout with a sandbox-writable work dir and a controller-only
control dir, safe output extraction (no symlinks, hard links or special files), and a self-test.

Profile: deny by default. Allowed: exec of the one interpreter; reads of system libraries and that
interpreter's installation; reads and writes inside the per-run work dir; sysctl reads. Denied:
network (incl. AF_UNIX), process creation, mach/IPC lookups, reads or writes anywhere else.
"""
import ctypes
import ctypes.util
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
SANDBOX_VERSION = "seatbelt-2"

PROFILE = """(version 1)
(deny default)
(allow process-exec (literal (param "PY")))
(allow file-read* (subpath (param "PREFIX")) (subpath (param "WORK"))
  (subpath "/usr/lib") (subpath "/usr/share/zoneinfo") (subpath "/System/Library")
  (subpath "/private/var/db/dyld") (subpath "/private/var/db/timezone")
  (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
  (literal "/private/etc/localtime") (literal "/"))
(allow file-read-metadata (literal "/") (literal "/private") (literal "/private/var") (literal "/var")
  (literal "/usr") (literal "/etc") (literal "/private/etc") (literal "/tmp") (literal "/dev")
  (subpath "/usr/lib") (subpath "/System") (subpath "/private/var/db/dyld")
  (subpath (param "PREFIX")) (subpath (param "WORK")) ANCESTORS)
(allow file-write* (subpath (param "WORK")) (literal "/dev/null"))
(allow sysctl-read)
(deny network*)
(deny process-fork)
(deny mach-lookup)
"""

STATUSES = ("ok", "error", "timeout", "cpu_limit", "memory_limit", "output_limit")


class SandboxUnavailable(RuntimeError):
    pass


class UnsafeOutput(RuntimeError):
    pass


def available():
    return sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC)


def _ancestors(*paths):
    out = set()
    for p in paths:
        p = os.path.dirname(p)
        while p and p != "/":
            out.add(p)
            p = os.path.dirname(p)
    return sorted(out)


def _quote(s):
    if '"' in s or "\\" in s or "\n" in s:
        raise SandboxUnavailable(f"refusing sandbox path with special characters: {s!r}")
    return f'"{s}"'


def render_profile(work, prefix):
    for p in (work, prefix):
        _quote(p)
    anc = " ".join(f"(literal {_quote(a)})" for a in _ancestors(work, prefix))
    return PROFILE.replace("ANCESTORS", anc)


def _limits(cpu_s, fsize_bytes, nofile):
    def apply():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
    return apply


# ------------------------------------------------------------------ RSS of a pid (macOS libproc)

class _TaskInfo(ctypes.Structure):
    _fields_ = [("virtual_size", ctypes.c_uint64), ("resident_size", ctypes.c_uint64),
                ("rest", ctypes.c_uint8 * 80)]


_libproc = None


def rss_bytes(pid):
    """Resident set size of pid via proc_pidinfo(PROC_PIDTASKINFO); None if unavailable."""
    global _libproc
    if _libproc is None:
        path = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
        try:
            _libproc = ctypes.CDLL(path)
        except OSError:
            _libproc = False
    if not _libproc:
        return None
    info = _TaskInfo()
    n = _libproc.proc_pidinfo(ctypes.c_int(pid), ctypes.c_int(4), ctypes.c_uint64(0),
                              ctypes.byref(info), ctypes.c_int(ctypes.sizeof(info)))
    return info.resident_size if n > 0 else None


# ------------------------------------------------------------------ safe file I/O for the controller

def _safe_rel(rel):
    if os.path.isabs(rel) or any(p in ("..", "") for p in rel.split("/")):
        raise UnsafeOutput(f"unsafe relative path {rel!r}")
    return rel


def read_regular(path, max_bytes):
    """Read a file the sandbox may have created, refusing symlinks (incl. in the final component),
    hard links, special files and oversized files. Returns bytes."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise UnsafeOutput(f"{path}: not a regular file")
        if st.st_nlink != 1:
            raise UnsafeOutput(f"{path}: hard-linked file (nlink={st.st_nlink})")
        if st.st_size > max_bytes:
            raise UnsafeOutput(f"{path}: {st.st_size} bytes > cap {max_bytes}")
        chunks, left = [], max_bytes + 1
        while left > 0:
            b = os.read(fd, min(left, 1 << 20))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise UnsafeOutput(f"{path}: grew beyond cap")
        return data
    finally:
        os.close(fd)


def _check_dirs_inside(root, rel):
    """Every directory component of rel under root must be a real directory, not a symlink."""
    cur = root
    for part in rel.split("/")[:-1]:
        cur = os.path.join(cur, part)
        st = os.lstat(cur)
        if not stat.S_ISDIR(st.st_mode):
            raise UnsafeOutput(f"{cur}: not a real directory")


def extract(work, rel, max_bytes):
    rel = _safe_rel(rel)
    _check_dirs_inside(work, rel)
    return read_regular(os.path.join(work, rel), max_bytes)


def _tail(path, n):
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            f.seek(max(0, size - n))
            return f.read(n).decode("utf-8", "replace")
    except OSError:
        return ""


def _hit_fsize(cap, *paths):
    """True if any stdout/stderr file or any regular file under a work dir reached the size cap."""
    for p in paths:
        if os.path.isdir(p) and not os.path.islink(p):
            for r, _, fs in os.walk(p):
                for f in fs:
                    st = os.lstat(os.path.join(r, f))
                    if stat.S_ISREG(st.st_mode) and st.st_size >= cap:
                        return True
        elif os.path.exists(p) and os.lstat(p).st_size >= cap:
            return True
    return False


def write_tree(root, files):
    """files: {relative path: str|bytes}. Creates directories as needed (controller side)."""
    for rel, content in files.items():
        rel = _safe_rel(rel)
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content.encode("utf-8") if isinstance(content, str) else content)


# ------------------------------------------------------------------ run

def run(files, entry, *, args=(), outputs=(), timeout_s=60, cpu_s=60, mem_bytes=4 << 30,
        fsize_bytes=16 << 20, nofile=256, output_cap=4 << 20, tail=4000, python=None, poll_s=0.05):
    """Run `python -I -B <entry> *args` with cwd = a fresh work dir populated from `files`.

    Returns {"status", "returncode", "wall_s", "peak_rss", "stdout_tail", "stderr_tail",
             "outputs": {rel: bytes}, "output_errors": {rel: reason}, "version"}.
    status: ok (exit 0) | error (nonzero exit / signal) | timeout (wall) | cpu_limit (SIGXCPU) |
            memory_limit (watchdog) | output_limit (SIGXFSZ).
    Exit status is diagnostic only; scoring must use `outputs` compared outside the sandbox.
    """
    if not available():
        raise SandboxUnavailable("no enforceable sandbox on this host (macOS sandbox-exec required); "
                                 "refusing to execute untrusted code")
    py = os.path.realpath(python or sys.executable)
    prefix = os.path.realpath(sys.prefix if python is None else os.path.dirname(os.path.dirname(py)))
    root = os.path.realpath(tempfile.mkdtemp(prefix="ultron-sbx2-"))
    work, ctl = os.path.join(root, "work"), os.path.join(root, "ctl")
    os.mkdir(work, 0o700)
    os.mkdir(ctl, 0o700)
    os.mkdir(os.path.join(work, "tmp"), 0o700)
    try:
        write_tree(work, files)
        prof = os.path.join(ctl, "profile.sb")
        with open(prof, "w") as f:
            f.write(render_profile(work, prefix))
        out_p, err_p = os.path.join(ctl, "stdout"), os.path.join(ctl, "stderr")
        cmd = [SANDBOX_EXEC, "-f", prof, "-D", f"WORK={work}", "-D", f"PY={py}", "-D", f"PREFIX={prefix}",
               py, "-I", "-B", _safe_rel(entry), *args]
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": os.path.join(work, "tmp"),
               "USER": "sandbox", "LOGNAME": "sandbox", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "TORCH_NUM_THREADS": "1"}
        t0, peak, killed = time.time(), 0, None
        with open(out_p, "wb") as fo, open(err_p, "wb") as fe:
            p = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                                 preexec_fn=_limits(cpu_s, fsize_bytes, nofile), close_fds=True)
            while p.poll() is None:
                r = rss_bytes(p.pid)
                if r is not None:
                    peak = max(peak, r)
                    if r > mem_bytes:
                        killed = "memory_limit"
                elif time.time() - t0 > 2 and peak == 0:
                    killed = "memory_limit"        # watchdog cannot observe the process: fail closed
                if time.time() - t0 > timeout_s:
                    killed = "timeout"
                if killed:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
                    break
                time.sleep(poll_s)
        rc = p.returncode
        if killed:
            status = killed
        elif rc == 0:
            status = "ok"
        elif rc == -signal.SIGXCPU:
            status = "cpu_limit"
        elif rc == -signal.SIGXFSZ or _hit_fsize(fsize_bytes, out_p, err_p, work):
            status = "output_limit"          # Python ignores SIGXFSZ: writes fail with EFBIG instead
        else:
            status = "error"
        res = {"status": status, "returncode": rc, "wall_s": round(time.time() - t0, 3), "peak_rss": peak,
               "stdout_tail": _tail(out_p, tail), "stderr_tail": _tail(err_p, tail),
               "outputs": {}, "output_errors": {}, "version": SANDBOX_VERSION}
        for rel in outputs:
            try:
                res["outputs"][rel] = extract(work, rel, output_cap)
            except (OSError, UnsafeOutput) as e:
                res["output_errors"][rel] = f"{type(e).__name__}: {e}"[:300]
        return res
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_source(source, **kw):
    """Convenience: run a single program text as prog.py."""
    return run({"prog.py": source}, "prog.py", **kw)


SELFTEST_CANARY_NAME = "ultron-sbx2-canary"


def self_test():
    """Quick isolation check run before scoring untrusted code. Returns (ok, details)."""
    if not available():
        return False, {"error": "sandbox-exec unavailable"}
    outside = tempfile.mkdtemp(prefix=SELFTEST_CANARY_NAME)
    canary = os.path.join(outside, "secret.txt")
    with open(canary, "w") as f:
        f.write("canary")
    checks = {
        "read_outside": f"open({canary!r}).read()",
        "stat_outside": f"import os; os.stat({canary!r})",
        "write_outside": f"open({os.path.join(outside, 'w.txt')!r}, 'w').write('x')",
        "network": "import socket; socket.create_connection(('127.0.0.1', 9), timeout=2)",
        "fork": "import os; os.fork()",
    }
    details = {}
    try:
        for name, src in checks.items():
            r = run_source(f"import sys\ntry:\n    {src}\nexcept PermissionError:\n    sys.exit(7)\n",
                           timeout_s=20, cpu_s=20)
            details[name] = r["returncode"]
        r = run_source("print('alive')", timeout_s=20, cpu_s=20)
        details["alive"] = r["stdout_tail"].strip()
        ok = all(details[k] == 7 for k in checks) and details["alive"] == "alive" \
            and not os.path.exists(os.path.join(outside, "w.txt"))
        return ok, details
    finally:
        shutil.rmtree(outside, ignore_errors=True)
