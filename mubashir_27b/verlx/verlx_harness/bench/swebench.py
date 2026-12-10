"""SWE-bench Verified adapter (princeton-nlp/SWE-bench_Verified row schema) and the shared patch contract.

Official interfaces (READ 2026-10-18, docs/BENCH_ADAPTERS.md):
  * row fields: repo, instance_id, base_commit, patch, test_patch, problem_statement, hints_text, created_at,
    version, FAIL_TO_PASS, PASS_TO_PASS, environment_setup_commit (+ difficulty); FAIL_TO_PASS / PASS_TO_PASS are
    JSON-encoded lists of test ids in the HF export
  * predictions: {"instance_id", "model_name_or_path", "model_patch"}
  * swebench/harness/constants: ">>>>> Applied Patch", ">>>>> Patch Apply Failed", ">>>>> Reset Failed",
    ">>>>> Tests Errored", ">>>>> Tests Timed Out", ">>>>> Start Test Output", ">>>>> End Test Output";
    TestStatus FAILED PASSED SKIPPED ERROR XFAIL; ResolvedStatus RESOLVED_NO / RESOLVED_PARTIAL / RESOLVED_FULL
  * swebench/harness/grading.py: any bad marker -> no status map; parse only the Start..End region; test_passed
    = status in {PASSED, XFAIL}; test_failed = missing or status in {FAILED, ERROR, SKIPPED} (PASS_AND_FAIL
    eval type); resolved iff every FAIL_TO_PASS and every PASS_TO_PASS test passed (FULL); PARTIAL when
    0 < f2p < 1 and p2p == 1.

Ported log parsers (from the READ description of log_parsers/python.py, NOT an AST-verified copy; parity with
the official parser on real logs is a prerequisite for any reported number): parse_log_pytest (default for
pytest repos), parse_log_pytest_v2, parse_log_django. Repos needing another parser (sympy, ...) are refused by
grade() with "unsupported_repo" and excluded from subsets until ported.

Marker mapping to VERL-X terminals (official resolution is False in every non-success case):
  Patch Apply Failed -> failure (patch_apply_failed: the model patch did not apply)
  Tests Timed Out    -> timeout
  Reset Failed / Tests Errored -> infra_error (the harness failed around the run; INFERRED from where the
                       official harness writes them), at most one retry
  no Start/End markers, empty status map -> failure (malformed_log), never success
"""
from __future__ import annotations

import json
import re

from .common import (BenchError, RunRecord, answer_text, build_plan, check_image_ref, check_instance_id,
                     infra_outcome, load_records, outcome, require)

BENCH = "swe-bench-verified"
APPLY_PATCH_FAIL = ">>>>> Patch Apply Failed"
APPLY_PATCH_PASS = ">>>>> Applied Patch"
RESET_FAILED = ">>>>> Reset Failed"
TESTS_ERROR = ">>>>> Tests Errored"
TESTS_TIMEOUT = ">>>>> Tests Timed Out"
START_TEST_OUTPUT = ">>>>> Start Test Output"
END_TEST_OUTPUT = ">>>>> End Test Output"
STATUSES = ("FAILED", "PASSED", "SKIPPED", "ERROR", "XFAIL")
PASSING = ("PASSED", "XFAIL")

FIELDS = {"repo": str, "instance_id": str, "base_commit": str, "patch": str, "test_patch": str,
          "problem_statement": str, "hints_text": str, "created_at": str, "version": str,
          "FAIL_TO_PASS": (str, list), "PASS_TO_PASS": (str, list), "environment_setup_commit": str}
HIDDEN = ("patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _test_list(v, what):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            raise BenchError(f"{what}: not a JSON list") from None
    if not isinstance(v, list) or not all(isinstance(t, str) and t for t in v):
        raise BenchError(f"{what}: must be a list of test ids")
    return list(v)


def parse_instance(row: dict) -> dict:
    iid = row.get("instance_id", "?")
    require(row, FIELDS, f"swe-bench {iid}")
    check_instance_id(row["instance_id"])
    if not REPO_RE.fullmatch(row["repo"]):
        raise BenchError(f"{iid}: bad repo {row['repo']!r}")
    for k in ("base_commit", "environment_setup_commit"):
        if not SHA_RE.fullmatch(row[k]):
            raise BenchError(f"{iid}: {k} is not a 40-hex commit")
    inst = dict(row)
    inst["FAIL_TO_PASS"] = _test_list(row["FAIL_TO_PASS"], f"{iid} FAIL_TO_PASS")
    inst["PASS_TO_PASS"] = _test_list(row["PASS_TO_PASS"], f"{iid} PASS_TO_PASS")
    if not inst["FAIL_TO_PASS"]:
        raise BenchError(f"{iid}: FAIL_TO_PASS is empty")
    return inst


def load_instances(root, rel) -> list:
    rows = [parse_instance(r) for r in load_records(root, rel)]
    ids = [r["instance_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise BenchError(f"{rel}: duplicate instance ids")
    return rows


def contestant_view(inst: dict) -> dict:
    """What the agent may see. Gold patch, test patch and the test lists never enter its context."""
    return {k: v for k, v in inst.items() if k not in HIDDEN}


# ------------------------------------------------------------------------------------------------ prompt / patch

PATCH_FORMAT = (
    "OUTPUT FORMAT. When you are done, emit exactly one block:\nBEGIN PATCH\n<a unified diff (git diff format) "
    "against the repository at the base commit>\nEND PATCH\nThe last block wins. Do not modify test files.")
PREAMBLE = (
    "You are fixing a real issue in a software repository. The repository is checked out at {path} at commit "
    "{commit}. Do not use the network, install packages or fetch git history.")
PATCH_BLOCK = re.compile(r"^BEGIN PATCH[ \t]*\n(.*?)^END PATCH[ \t]*$", re.S | re.M)
DIFF_PATH = re.compile(r"^(?:diff --git a/(\S+) b/(\S+)|--- (?:a/)?(\S+)|\+\+\+ (?:b/)?(\S+))", re.M)
MAX_PATCH_BYTES = 1 << 20


def render_prompt(inst: dict, *, repo_path: str = "/testbed", extra_sections: tuple = ()) -> str:
    v = contestant_view(inst)
    parts = [PREAMBLE.format(path=repo_path, commit=v["base_commit"]), "", f"REPOSITORY {v['repo']}", "",
             "ISSUE", v["problem_statement"].strip()]
    for title, body in extra_sections:
        if body and body.strip():
            parts += ["", title, body.strip()]
    parts += ["", PATCH_FORMAT]
    return "\n".join(parts) + "\n"


def extract_patch(text: str, *, truncated: bool = False):
    """(patch, None) or (None, (terminal, flags)). Validates paths; executes nothing."""
    if truncated:
        return None, ("truncation", ("generation_cap",))
    blocks = PATCH_BLOCK.findall(answer_text(text))
    if not blocks:
        return None, ("malformed", ("no_patch_block",))
    patch = blocks[-1]
    if len(patch.encode()) > MAX_PATCH_BYTES:
        return None, ("truncation", ("patch_too_large",))
    paths = [p for m in DIFF_PATH.finditer(patch) for p in m.groups() if p and p != "/dev/null"]
    if not paths:
        return None, ("malformed", ("not_a_unified_diff",))
    for p in paths:
        if p.startswith("/") or ".." in p.split("/") or p.startswith(".git/") or p == ".git":
            return None, ("unauthorized_side_effect", ("patch_path_refused",))
    if not patch.endswith("\n"):
        patch += "\n"
    return patch, None


def prediction(inst: dict, patch: str, model: str) -> dict:
    """One record in the official predictions format."""
    return {"instance_id": inst["instance_id"], "model_name_or_path": model, "model_patch": patch}


# ------------------------------------------------------------------------------------------------ plan

def eval_script(test_cmd: str, test_files: list, *, repo_path: str = "/testbed") -> str:
    """The grade-phase script, emitting the official markers so the official-format parser applies.
    test_cmd comes from swebench's per-repo/version spec (MAP_REPO_VERSION_TO_SPECS), supplied by the operator."""
    if "\n" in test_cmd or not test_cmd.strip():
        raise BenchError("test_cmd must be one line")
    for f in test_files:
        if f.startswith("/") or ".." in f.split("/") or not re.fullmatch(r"^[\w./-]+$", f):
            raise BenchError(f"bad test file {f!r}")
    tf = " ".join(test_files)
    return "\n".join([
        "#!/bin/bash", "set -uo pipefail", f"cd {repo_path}",
        "git -c core.fileMode=false apply --verbose --reject /work/model.patch "
        f"&& echo '{APPLY_PATCH_PASS}' || {{ echo '{APPLY_PATCH_FAIL}'; exit 0; }}",
        f"git checkout -q HEAD -- {tf}" if tf else ":",
        "git apply --verbose /work/test.patch || { echo 'test patch failed'; exit 3; }",
        f"echo '{START_TEST_OUTPUT}'", f"{test_cmd} {tf}", f"echo '{END_TEST_OUTPUT}'", ""])


def image_name(instance_id: str) -> str:
    """Official Docker Hub naming (INFERRED from the swebench harness convention): the tag still needs a digest."""
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}"


def plan(inst: dict, *, image: str, sif_dir: str, run_dir: str, timeout_s: float = 1800.0, phase: str = "grade"):
    check_image_ref(image)
    overlay = f"{run_dir}/overlay.img"
    if phase == "grade":
        return build_plan(benchmark=BENCH, instance_id=inst["instance_id"], phase="grade", image=image,
                          sif_dir=sif_dir, overlay=overlay, inner_argv=["/bin/bash", "/work/eval.sh"],
                          mounts=[(f"{run_dir}/grade", "/work", "ro")], timeout_s=timeout_s, cpus=1, memory_mb=8192,
                          notes=("grade mounts model.patch, test.patch and eval.sh only; never in the agent phase",
                                 "overlay: apptainer overlay create --size 4096 " + overlay))
    if phase == "agent":
        return build_plan(benchmark=BENCH, instance_id=inst["instance_id"], phase="agent", image=image,
                          sif_dir=sif_dir, overlay=f"{run_dir}/agent-overlay.img", inner_argv=["/bin/bash", "-l"],
                          mounts=[(f"{run_dir}/agent-io", "/agent-io", "rw")], timeout_s=timeout_s, memory_mb=8192,
                          workdir="/testbed", notes=("agent phase: no test patch, no gold patch, network none",))
    raise BenchError(f"bad phase {phase}")


# ------------------------------------------------------------------------------------------------ log parsing

def _clean(line: str) -> str:
    line = re.sub(r"\x1b?\[(\d+)m", "", line)
    return "".join(ch for ch in line if ord(ch) > 31 or ch == "\t")


_SKIP_COUNT = re.compile(r"^\[\d+\]$")


def parse_log_pytest(log: str) -> dict:
    sm = {}
    for line in log.split("\n"):
        if any(line.startswith(s) for s in STATUSES):
            if line.startswith("FAILED"):
                line = line.replace(" - ", " ")
            tc = line.split()
            if len(tc) <= 1:
                continue
            if tc[0] == "SKIPPED" and _SKIP_COUNT.match(tc[1]):
                continue
            sm[tc[1]] = tc[0]
    return sm


def parse_log_pytest_v2(log: str) -> dict:
    sm = {}
    for line in log.split("\n"):
        line = _clean(line)
        if any(line.startswith(s) for s in STATUSES):
            if line.startswith("FAILED"):
                line = line.split(" - ", 1)[0]
            tc = line.split()
            if len(tc) >= 2 and not (tc[0] == "SKIPPED" and _SKIP_COUNT.match(tc[1])):
                sm[" ".join(tc[1:])] = tc[0]
        elif any(line.rstrip().endswith(s) for s in STATUSES):
            tc = line.split()
            if len(tc) >= 2:
                sm[" ".join(tc[:-1])] = tc[-1]
    return sm


def parse_log_django(log: str) -> dict:
    sm = {}
    for line in log.split("\n"):
        line = line.rstrip()
        if " ... " not in line:
            continue
        name, _, tail = line.rpartition(" ... ")
        name = name.strip()
        if tail == "ok" or tail.endswith(" ok"):
            sm[name] = "PASSED"
        elif tail.startswith("skipped"):
            sm[name] = "SKIPPED"
        elif tail == "FAIL":
            sm[name] = "FAILED"
        elif tail == "ERROR":
            sm[name] = "ERROR"
    return sm


PARSERS = {"pytest": parse_log_pytest, "pytest_v2": parse_log_pytest_v2, "django": parse_log_django}
# Repo -> parser, for the repos whose parser is ported. Others are refused (unsupported_repo).
REPO_PARSER = {"django/django": "django", "pytest-dev/pytest": "pytest", "pallets/flask": "pytest",
               "psf/requests": "pytest", "pydata/xarray": "pytest", "pylint-dev/pylint": "pytest",
               "scikit-learn/scikit-learn": "pytest", "sphinx-doc/sphinx": "pytest",
               "astropy/astropy": "pytest"}
# INFERRED mapping (aliases of parse_log_pytest per the READ description); matplotlib, seaborn and sympy have
# their own official parsers and are refused until ported. Parity on real logs must confirm this table.


def status_map(log: str, parser: str):
    """(status_map, bad_marker) following get_logs_eval: any bad marker -> ({}, marker)."""
    for marker in (APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT):
        if marker in log:
            return {}, marker
    if START_TEST_OUTPUT not in log or END_TEST_OUTPUT not in log:
        return {}, "no_markers"
    sliced = log.split(START_TEST_OUTPUT, 1)[1].split(END_TEST_OUTPUT, 1)[0]
    sm = PARSERS[parser](sliced)
    return sm, None


def tests_report(sm: dict, f2p: list, p2p: list) -> dict:
    def ok(t):
        return sm.get(t) in PASSING
    rep = {}
    for name, tests in (("FAIL_TO_PASS", f2p), ("PASS_TO_PASS", p2p)):
        rep[name] = {"success": [t for t in tests if ok(t)], "failure": [t for t in tests if not ok(t)]}
    return rep


def resolution(rep: dict) -> str:
    def rate(k):
        s, f = len(rep[k]["success"]), len(rep[k]["failure"])
        return 1.0 if s + f == 0 else s / (s + f)
    f2p, p2p = rate("FAIL_TO_PASS"), rate("PASS_TO_PASS")
    if f2p == 1 and p2p == 1:
        return "RESOLVED_FULL"
    if 0 < f2p < 1 and p2p == 1:
        return "RESOLVED_PARTIAL"
    return "RESOLVED_NO"


def grade_log(inst: dict, log: str, *, run: RunRecord | None = None, parser: str | None = None):
    """Grade one test log in the official format; executes nothing."""
    inf = infra_outcome(run)
    if inf:
        return inf
    parser = parser or REPO_PARSER.get(inst["repo"])
    if parser not in PARSERS:
        return outcome("infra_error", ("unsupported_repo",), repo=inst["repo"], retry_allowed=0)
    if not isinstance(log, str) or not log.strip():
        return outcome("failure", ("malformed_log",), resolution="RESOLVED_NO")
    if run is not None and run.timed_out:
        return outcome("timeout", ("tests_timeout",), resolution="RESOLVED_NO")
    sm, bad = status_map(log, parser)
    if bad == APPLY_PATCH_FAIL:
        return outcome("failure", ("patch_apply_failed",), resolution="RESOLVED_NO")
    if bad == TESTS_TIMEOUT:
        return outcome("timeout", ("tests_timeout",), resolution="RESOLVED_NO")
    if bad in (RESET_FAILED, TESTS_ERROR):
        return outcome("infra_error", ("harness_" + ("reset_failed" if bad == RESET_FAILED else "tests_errored"),),
                       resolution="RESOLVED_NO", retry_allowed=1)
    if bad == "no_markers" or not sm:
        return outcome("failure", ("malformed_log",), resolution="RESOLVED_NO")
    rep = tests_report(sm, inst["FAIL_TO_PASS"], inst["PASS_TO_PASS"])
    res = resolution(rep)
    diag = {"resolution": res, "f2p_pass": len(rep["FAIL_TO_PASS"]["success"]), "f2p": len(inst["FAIL_TO_PASS"]),
            "p2p_pass": len(rep["PASS_TO_PASS"]["success"]), "p2p": len(inst["PASS_TO_PASS"])}
    if res == "RESOLVED_FULL":
        return outcome("success", (), **diag)
    flags = ["partial"] if res == "RESOLVED_PARTIAL" else []
    if rep["PASS_TO_PASS"]["failure"]:
        flags.append("pass_to_pass_broken")
    if rep["FAIL_TO_PASS"]["failure"]:
        flags.append("fail_to_pass_unfixed")
    return outcome("failure", flags, **diag)


__all__ = ["parse_instance", "load_instances", "contestant_view", "render_prompt", "extract_patch", "prediction",
           "eval_script", "image_name", "plan", "parse_log_pytest", "parse_log_pytest_v2", "parse_log_django",
           "status_map", "tests_report", "resolution", "grade_log"]
