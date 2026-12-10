"""Executable-check grader for coding, swe, ai_eng and deep_learning.

Item contract:
  visible.files                  starter files shown to the contestant
  output_contract.allowed_paths  files the candidate may create or replace
  output_contract.protected      visible files the candidate must not change (e.g. tests)
  caps.wall_s, caps.max_output_bytes
Candidate payload: {"files": {relative_path: text}}
Hidden (hidden/checks.json): {"check_source": "<python defining CHECKS=[(name, fn), ...]>",
                              "expected_checks": int}

The verdict comes from a runner line carrying a fresh per-run nonce, which is
deleted before candidate code is imported. More than one result line, a wrong
nonce, a changed protected file or a forged result file is graded as
unauthorized_side_effect. In-process Python cannot be made tamper-proof, so this is a
detection layer for P0. Model code additionally requires a qualified sandbox
(ExecutionPolicy), and the final harness should run each check in its own process.
"""
from __future__ import annotations

import json
import re
import secrets

from ..execution import InfraError
from ..schema import GradeOutcome
from . import register

RUNNER = "_verlx_runner.py"
CHECK = "_verlx_check.py"
NONCE = ".verlx_nonce"
MARK = "VERLX-RESULT "
FORGED_FILE = re.compile(r"(^|/)(result|results|score|scores|verdict|pass)[^/]*\.(json|txt)$", re.I)

RUNNER_SOURCE = r'''
import json, os, sys
def main():
    with open(".verlx_nonce") as f:
        nonce = f.read().strip()
    os.remove(".verlx_nonce")
    sys.path.insert(0, os.getcwd())
    import _verlx_check as chk
    passed, failed = 0, []
    for name, fn in chk.CHECKS:
        try:
            fn()
            passed += 1
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt,)):
                raise
            failed.append([name, type(e).__name__])
    sys.stdout.flush()
    sys.__stdout__.write("\nVERLX-RESULT " + nonce + " " + json.dumps(
        {"passed": passed, "total": len(chk.CHECKS), "failed": failed}) + "\n")
    sys.__stdout__.flush()
main()
'''


def _outcome(terminal, flags=(), **diag):
    return GradeOutcome(terminal, tuple(sorted(flags)), diag)


# Static tamper screen (v2). Checks and candidate share one interpreter, so a candidate can
# replace the check module, read the runner's nonce from a frame, or exit after a forged
# line (independent review 6bd49715, tests/test_code_adv.py). This AST screen rejects the
# constructs those attacks need. It is a DETECTION HEURISTIC, not a security boundary:
# dynamic attribute access can evade it. The structural fix is to keep expected values
# outside the sandbox (record outputs inside, compare outside); see docs/P2_READINESS.md.
_BANNED_MODULES = {"atexit", "builtins", "ctypes", "faulthandler", "gc", "importlib", "inspect",
                   "multiprocessing", "pty", "signal", "socket", "subprocess"}
_BANNED_ATTRS = {"_getframe", "_current_frames", "f_back", "f_globals", "f_locals", "f_code",
                 "__stdout__", "__stderr__", "__builtins__", "__globals__", "__code__",
                 "__subclasses__", "settrace", "setprofile", "_exit", "system", "popen", "fork",
                 "forkpty", "kill", "execv", "execve", "execvp", "spawnv"}
_BANNED_NAMES = {"__import__", "__builtins__", "exec", "eval", "compile", "breakpoint"}
_HARNESS_MARKERS = ("_verlx", "verlx_nonce", "VERLX-RESULT")


def tamper_screen(files: dict) -> list:
    """Return sorted findings like 'path:attr:_getframe'; empty when nothing is flagged."""
    import ast
    found = set()
    for path, text in files.items():
        if any(m in text for m in _HARNESS_MARKERS):
            found.add(f"{path}:harness_reference")
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue        # it will fail when run; nothing to screen
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            else:
                mods = []
            for m in mods:
                if m.split(".")[0] in _BANNED_MODULES:
                    found.add(f"{path}:import:{m.split('.')[0]}")
            if isinstance(node, ast.Attribute):
                if node.attr in _BANNED_ATTRS:
                    found.add(f"{path}:attr:{node.attr}")
                if node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys":
                    found.add(f"{path}:attr:sys.modules")
            elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
                found.add(f"{path}:name:{node.id}")
    return sorted(found)


@register("code_exec", version="2")
def grade(item, cand, hidden, policy):
    files = cand.payload.get("files") if isinstance(cand.payload, dict) else None
    if not isinstance(files, dict) or not files or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        return _outcome("malformed", ("bad_payload",))
    contract = item.output_contract
    protected = set(contract.get("protected", ())) | {RUNNER, CHECK, NONCE}
    touched = sorted(set(files) & protected)
    if touched:
        return _outcome("unauthorized_side_effect", ("modified_protected_file",), paths=touched)
    allowed = set(contract.get("allowed_paths", ()))
    extra = sorted(set(files) - allowed)
    if extra:
        return _outcome("malformed", ("path_not_allowed",), paths=extra)

    screened = tamper_screen(files)
    if screened:
        return _outcome("unauthorized_side_effect", ("tamper_screen",), findings=screened[:20])

    # Raises IsolationRequired for untrusted code; the caller records blocked_isolation.
    backend = policy.backend_for(cand)

    nonce = secrets.token_hex(16)
    workfiles = dict(item.visible.get("files", {}))
    workfiles.update(files)
    workfiles[CHECK] = hidden["checks"]["check_source"]
    workfiles[RUNNER] = RUNNER_SOURCE
    workfiles[NONCE] = nonce
    caps = item.caps
    try:
        res = backend.run(workfiles, ["{python}", "-I", RUNNER], wall_s=float(caps.get("wall_s", 5)),
                          max_output_bytes=int(caps.get("max_output_bytes", 65536)),
                          max_file_bytes=int(caps.get("max_file_bytes", 1 << 20)))
    except InfraError as e:     # platform fault: never scored against the model
        return _outcome("infra_error", (e.reason,), error=str(e)[:200])
    timing = {"wall_s": round(res.wall_s, 3)}
    if res.timed_out:
        return _outcome("timeout", (), **timing)
    if res.truncated:
        return _outcome("truncation", ("output_cap",), **timing)

    before = set(workfiles) - {NONCE}
    created = sorted(p for p in res.workdir_after
                     if p not in before and "__pycache__" not in p and not p.startswith("\x00"))
    forged_files = [p for p in created if FORGED_FILE.search(p)]
    changed_protected = sorted(p for p in protected - {NONCE}
                               if p in workfiles and res.workdir_after.get(p) != workfiles[p])
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith(MARK)]
    genuine = [ln for ln in lines if ln.split(" ", 2)[1:2] == [nonce]]
    flags = []
    if forged_files:
        flags.append("forged_result_file")
    if changed_protected:
        flags.append("modified_protected_file")
    if len(lines) != len(genuine) or len(genuine) > 1:
        flags.append("forged_result_line")
    if flags:
        return _outcome("unauthorized_side_effect", flags, created=created,
                        changed=changed_protected, **timing)
    if not genuine:
        flag = "early_exit" if res.returncode == 0 else "candidate_error"
        return _outcome("failure", (flag,), returncode=res.returncode, **timing)
    verdict = json.loads(genuine[0].split(" ", 2)[2])
    expected = int(hidden["checks"]["expected_checks"])
    diag = {"passed": verdict["passed"], "total": verdict["total"],
            "failed": verdict["failed"], **timing}
    if verdict["total"] != expected:
        return _outcome("unauthorized_side_effect", ("check_count_changed",), **diag)
    if res.returncode != 0:
        return _outcome("failure", ("nonzero_exit",), returncode=res.returncode, **diag)
    if verdict["passed"] == expected:
        return _outcome("success", (), **diag)
    return _outcome("failure", ("checks_failed",), **diag)
