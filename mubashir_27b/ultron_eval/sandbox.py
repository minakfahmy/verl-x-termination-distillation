"""Restricted execution of untrusted (model-generated) Python for test-based code scoring.

Only macOS Seatbelt (sandbox-exec) is supported. Turing compute nodes refuse unprivileged user
namespaces (probe job <job-id>: "unshare failed: Permission denied") and have no bubblewrap or
firejail, so there is no comparable isolation there; this module refuses to run anywhere it
cannot enforce the profile below.

Profile: deny by default. Allowed: exec of the one Python interpreter; reads of system libraries
and that interpreter's installation (numpy is needed by the EvalPlus test harness); reads and
writes inside a fresh per-run work directory, deleted afterwards. Denied (verified by the tests):
network, process creation (fork, exec of anything else), reading or listing the user's files,
writing anywhere else. Limits: CPU seconds and file size via setrlimit, wall-clock kill, address
space via RLIMIT_AS where the kernel honours it. A program passes iff it exits 0 in time.
"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile

PROFILE = """(version 1)
(deny default)
(allow process-exec (literal (param "PY")))
(allow file-read* (subpath (param "PREFIX")) (subpath "/usr/lib") (subpath "/System/Library")
  (subpath "/private/var/db/dyld") (subpath "/Library/Preferences/Logging")
  (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random") (literal "/") (literal "/private")
  (literal "/opt") (literal "/usr") (literal "/private/var") (literal "/var") (literal "/private/etc/localtime")
  (subpath (param "WORK")))
(allow file-write* (subpath (param "WORK")) (literal "/dev/null"))
(allow file-read-metadata)
(allow sysctl-read)
(deny network*)
"""
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
SANDBOX_VERSION = "seatbelt-1"


class SandboxUnavailable(RuntimeError):
    pass


def available():
    return sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC)


def _limits(cpu_s, mem_bytes, fsize_bytes):
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):       # macOS does not enforce RLIMIT_AS; wall + CPU still apply
            pass
    return apply


def run_python(source, timeout_s=30, cpu_s=30, mem_bytes=2 << 30, fsize_bytes=16 << 20, python=None):
    """Run source in the sandbox. Returns {"status": pass|fail|timeout, "returncode", "stderr_tail"}."""
    if not available():
        raise SandboxUnavailable("no enforceable sandbox on this host (macOS sandbox-exec required); "
                                 "refusing to execute model-generated code")
    py = os.path.realpath(python or sys.executable)
    prefix = os.path.realpath(sys.prefix if python is None else os.path.dirname(os.path.dirname(py)))
    work = tempfile.mkdtemp(prefix="ultron-sbx-")
    try:
        with open(os.path.join(work, "prog.py"), "w", encoding="utf-8") as f:
            f.write(source)
        with open(os.path.join(work, "profile.sb"), "w") as f:
            f.write(PROFILE)
        cmd = [SANDBOX_EXEC, "-f", os.path.join(work, "profile.sb"), "-D", f"WORK={os.path.realpath(work)}",
               "-D", f"PY={py}", "-D", f"PREFIX={prefix}", py, "-I", "-B", "prog.py"]
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "PYTHONHASHSEED": "0",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        try:
            p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, timeout=timeout_s,
                               preexec_fn=_limits(cpu_s, mem_bytes, fsize_bytes))
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "returncode": None, "stderr_tail": ""}
        tail = p.stderr.decode("utf-8", "replace")[-600:]
        status = "pass" if p.returncode == 0 else "timeout" if p.returncode == -24 else "fail"  # -24: SIGXCPU
        return {"status": status, "returncode": p.returncode,
                "stderr_tail": tail}
    finally:
        shutil.rmtree(work, ignore_errors=True)
