"""SWE-bench Pro (public; ScaleAI/SWE-bench_Pro rows, scaleapi/SWE-bench_Pro-os harness) adapter.

Official interfaces (READ 2026-10-18, docs/BENCH_ADAPTERS.md):
  * row fields (configs default 642 / hard 51 / v1 731): repo, instance_id, base_commit, patch, test_patch,
    problem_statement, requirements, interface, repo_language, fail_to_pass, pass_to_pass, issue_specificity,
    issue_categories, before_repo_set_cmd, selected_test_files_to_run, dockerhub_tag (+ docker_image, hard,
    version in default/hard); https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/raw/main/README.md
  * patches file: list of {instance_id, patch, prefix} (helper_code/gather_patches.py)
  * swe_bench_pro_eval.py: entryscript = cd /app; git reset --hard {base_commit}; git checkout {base_commit};
    git apply -v /workspace/patch.diff; {before_repo_set_cmd}; bash /workspace/run_script.sh
    {selected_test_files_to_run} > /workspace/stdout.log 2> /workspace/stderr.log; python /workspace/parser.py
    /workspace/stdout.log /workspace/stderr.log /workspace/output.json
  * criterion: passed = {t.name for t in output["tests"] if t.status == "PASSED"};
    result = (set(fail_to_pass) | set(pass_to_pass)) <= passed; no output / exception -> False;
    eval_results.json maps instance_id -> bool
  * images: v1 jefzda/sweap-images:{dockerhub_tag}; v2 ghcr.io/scaleapi/swe-bench_pro-v2:<instance_id> (tags,
    anonymous pull); --block_network is OFF by default in the official script, ON (network none) here.

Deviation P1: the official script parses fail_to_pass / pass_to_pass with eval(); here ast.literal_eval (or
JSON) is used, which accepts the same literal lists and refuses anything else. run_script.sh and parser.py are
the benchmark's own per-instance files (run_scripts/<instance_id>/), read from local disk only.
"""
from __future__ import annotations

import ast
import json
import re

from . import swebench as sb
from .common import (BenchError, RunRecord, build_plan, check_image_ref, check_instance_id, infra_outcome,
                     load_records, outcome, require, safe_text)

BENCH = "swe-bench-pro"
FIELDS = {"repo": str, "instance_id": str, "base_commit": str, "patch": str, "test_patch": str,
          "problem_statement": str, "requirements": str, "interface": str, "repo_language": str,
          "fail_to_pass": (str, list), "pass_to_pass": (str, list), "before_repo_set_cmd": str,
          "selected_test_files_to_run": (str, list), "dockerhub_tag": str}
HIDDEN = ("patch", "test_patch", "fail_to_pass", "pass_to_pass", "selected_test_files_to_run",
          "before_repo_set_cmd")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MAX_OUTPUT_JSON = 32 << 20


def _literal_list(v, what):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                raise BenchError(f"{what}: not a literal list") from None
    if not isinstance(v, (list, tuple, set)) or not all(isinstance(t, str) for t in v):
        raise BenchError(f"{what}: must be a list of test names")
    return list(v)


def parse_instance(row: dict) -> dict:
    iid = row.get("instance_id", "?")
    require(row, FIELDS, f"swe-bench-pro {iid}")
    check_instance_id(row["instance_id"])
    if not SHA_RE.fullmatch(row["base_commit"]):
        raise BenchError(f"{iid}: base_commit is not a 40-hex commit")
    inst = dict(row)
    inst["fail_to_pass"] = _literal_list(row["fail_to_pass"], f"{iid} fail_to_pass")
    inst["pass_to_pass"] = _literal_list(row["pass_to_pass"], f"{iid} pass_to_pass")
    inst["selected_test_files_to_run"] = _literal_list(row["selected_test_files_to_run"],
                                                       f"{iid} selected_test_files_to_run")
    if not inst["fail_to_pass"]:
        raise BenchError(f"{iid}: fail_to_pass is empty")
    for f in inst["selected_test_files_to_run"]:
        if f.startswith("/") or ".." in f.split("/") or not re.fullmatch(r"^[\w./:\[\]-]+$", f):
            raise BenchError(f"{iid}: bad selected test file {f!r}")
    if len(row["before_repo_set_cmd"]) > 1 << 16:
        raise BenchError(f"{iid}: before_repo_set_cmd too long")
    return inst


def load_instances(root, rel) -> list:
    rows = [parse_instance(r) for r in load_records(root, rel)]
    ids = [r["instance_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise BenchError(f"{rel}: duplicate instance ids")
    return rows


def contestant_view(inst: dict) -> dict:
    return {k: v for k, v in inst.items() if k not in HIDDEN}


def render_prompt(inst: dict) -> str:
    """Problem statement, then the Pro-specific requirements and interface sections, then the patch contract."""
    v = contestant_view(inst)
    return sb.render_prompt(v, repo_path="/app",
                            extra_sections=(("REQUIREMENTS", v["requirements"]), ("INTERFACE", v["interface"])))


extract_patch = sb.extract_patch


def patch_record(inst: dict, patch: str, prefix: str) -> dict:
    """One record of the official patches file (gather_patches.py output)."""
    if not re.fullmatch(r"^[A-Za-z0-9_.-]{1,80}$", prefix):
        raise BenchError(f"bad prefix {prefix!r}")
    return {"instance_id": inst["instance_id"], "patch": patch, "prefix": prefix}


def entryscript(inst: dict) -> str:
    """The official v1 entryscript order (ENV exports from the Dockerfiles are added by the operator's build).

    As in swe_bench_pro_eval.create_entryscript (READ 2026-10-18): only the LAST line of before_repo_set_cmd
    runs (the earlier lines are `git reset --hard` / `git clean -fd`, which would wipe the applied patch), and
    the selected test files are passed to run_script.sh as ONE comma-joined argument.
    """
    files = ",".join(inst["selected_test_files_to_run"])
    last = inst["before_repo_set_cmd"].strip().split("\n")[-1]
    return "\n".join(["#!/bin/bash", "cd /app", f"git reset --hard {inst['base_commit']}",
                      f"git checkout {inst['base_commit']}", "git apply -v /workspace/patch.diff", last,
                      f"bash /workspace/run_script.sh {files} > /workspace/stdout.log 2> /workspace/stderr.log",
                      "python /workspace/parser.py /workspace/stdout.log /workspace/stderr.log "
                      "/workspace/output.json", ""])


V2_TEST_FILES = ("test.sh", "run_script.sh", "parser.py", "config.json", "test_patch.patch")


def entryscript_v2(inst: dict) -> str:
    """v2 grade order (v2/tooling/patch_replay.py + Harbor verifier, READ 2026-10-18): on the pristine image,
    apply the candidate patch (an empty patch applies nothing), then run the task's own unchanged
    tests/test.sh, which resets the test surface, applies tests/test_patch.patch, runs run_script.sh and
    parser.py and writes /logs/verifier/{output.json,reward.txt}.

    Deviation P2: the official replay falls back to `git apply --3way` and `patch --fuzz=3` when a plain
    `git apply` fails; here a patch that does not apply cleanly is a failure (fail closed). The apply
    result is written to /workspace/apply.rc for the grader.
    """
    check_instance_id(inst["instance_id"])
    return "\n".join([
        "#!/bin/bash", "set -u",
        "export HOME=/root   # apptainer overrides --env HOME under --no-home (MEASURED job <job-id>)",
        "export TMPDIR=/tmp",
        'echo "$HOME" > /workspace/home.txt',
        '{ [ -r /root ] && [ -w /root ] && [ -x /root ] && echo rwx || echo denied; } > /workspace/root_access.txt',
        'cd /app 2>/dev/null || cd /testbed 2>/dev/null || { echo "VERLX: no /app or /testbed"; exit 3; }',
        "if [ -s /workspace/patch.diff ]; then",
        "  git apply --verbose /workspace/patch.diff > /workspace/apply.log 2>&1; rc=$?",
        "else",
        "  echo 'empty patch: nothing applied' > /workspace/apply.log; rc=0",
        "fi",
        'echo "$rc" > /workspace/apply.rc',
        '[ "$rc" -eq 0 ] || { echo "VERLX: patch did not apply (rc=$rc)"; exit 4; }',
        "bash /tests/test.sh > /workspace/test.log 2>&1",
        'echo "$?" > /workspace/test_sh.rc', ""])


# Static eligibility scan (pre-registered in docs/SWEPRO_QUALIFICATION.md §6 before use). Applied to the task's
# run_script.sh, tests/test.sh and the last line of before_repo_set_cmd; full-line comments are ignored. A match
# means the verifier would need network at test time or a 0700/0750 working directory (not enterable under
# Turing's FUSE Apptainer root), so the instance is not eligible under policy N0.
_W = r"(?<![\w.-])"
STATIC_PATTERNS = (
    ("install_or_fetch", "js_pkg_install", _W + r"(?:npm|yarn|pnpm)\s+(?:[-\w=]+\s+)*(?:install|i|ci|add)\b"),
    ("install_or_fetch", "yarn_bare", _W + r"yarn\s*(?:$|&&|;|\|)"),
    ("install_or_fetch", "npx_yes", _W + r"npx\s+(?:-y|--yes)\b"),
    ("install_or_fetch", "pip_install", _W + r"(?:pip3?|python3?(?:\.\d+)?\s+-m\s+pip)\s+(?:[-\w=]+\s+)*(?:install|download)\b"),
    ("install_or_fetch", "poetry_install", _W + r"poetry\s+(?:install|add)\b"),
    ("install_or_fetch", "uv_install", _W + r"uv\s+(?:pip\s+install|sync|add)\b"),
    ("install_or_fetch", "conda_install", _W + r"(?:conda|mamba|micromamba)\s+install\b"),
    ("install_or_fetch", "os_pkg", _W + r"(?:apt-get|apt|apk|yum|dnf)\s+(?:[-\w=]+\s+)*(?:install|update|add)\b"),
    ("install_or_fetch", "ruby_php_pkg", _W + r"(?:gem\s+install|bundle\s+install|bundler\s+install|composer\s+(?:install|require))\b"),
    ("install_or_fetch", "go_fetch", _W + r"go\s+(?:mod\s+download|get|install)\b"),
    ("install_or_fetch", "cargo_fetch", _W + r"cargo\s+(?:fetch|install|update)\b"),
    ("install_or_fetch", "curl_wget", _W + r"(?:curl|wget)\b"),
    ("install_or_fetch", "git_remote", _W + r"git\s+(?:-c\s+\S+\s+)*(?:fetch|clone|pull|ls-remote)\b|" + _W
     + r"git\s+submodule\s+update\b"),
    ("tmpdir_0700_tool", "ansible_test", _W + r"ansible-test\b"),
    ("network_other", "remote_url", r"https?://(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?:[:/\s\"']|$))"),
    ("network_other", "container_cli", _W + r"(?:docker|podman)\s+\w"),
    ("network_other", "ansible_galaxy", _W + r"ansible-galaxy\b"),
)
_COMPILED = tuple((r, n, re.compile(p)) for r, n, p in STATIC_PATTERNS)


def static_scan(texts: dict) -> list:
    """texts: {label: text}. Returns sorted unique (reason, pattern, label, line_no) matches; empty = eligible."""
    hits = set()
    for label, text in texts.items():
        if not isinstance(text, str):
            raise BenchError(f"static_scan: {label} is not text")
        for no, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for reason, name, rx in _COMPILED:
                if rx.search(line):
                    hits.add((reason, name, label, no))
    return sorted(hits)


def scan_texts(inst: dict, run_script: str, test_sh: str) -> dict:
    return {"run_script.sh": run_script, "test.sh": test_sh,
            "before_repo_set_cmd[-1]": inst["before_repo_set_cmd"].strip().split("\n")[-1]}


def write_v2_tests(inst: dict, task_root, dest) -> dict:
    """Copy v2/tasks/<id>/tests/* (read with the symlink-refusing loader) to dest; returns {name: sha256}.

    The test patch must equal the dataset row's test_patch, and config.json's three lists must equal the
    row's, so the grader's criterion and the verifier's criterion use the same test names."""
    import hashlib
    from pathlib import Path
    iid = check_instance_id(inst["instance_id"])
    files = {n: safe_text(task_root, f"{iid}/tests/{n}", max_bytes=8 << 20) for n in V2_TEST_FILES}
    if files["test_patch.patch"].strip() != inst["test_patch"].strip():
        raise BenchError(f"{iid}: tests/test_patch.patch differs from the row's test_patch")
    cfg = json.loads(files["config.json"])
    for k in ("fail_to_pass", "pass_to_pass", "selected_test_files_to_run"):
        if _literal_list(cfg.get(k, []), f"{iid} config {k}") != inst[k]:
            raise BenchError(f"{iid}: tests/config.json {k} differs from the row")
    d = Path(dest)
    if d.exists():
        raise BenchError(f"{dest}: destination exists (tests are written to a fresh run dir only)")
    d.mkdir(parents=True)
    out = {}
    for n, t in files.items():
        (d / n).write_text(t)
        out[n] = hashlib.sha256(t.encode()).hexdigest()
    return out


def load_run_scripts(scripts_root, inst: dict) -> dict:
    """run_scripts/<instance_id>/{run_script.sh, parser.py} from a local checkout of the official repo."""
    iid = check_instance_id(inst["instance_id"])
    return {n: safe_text(scripts_root, f"{iid}/{n}", max_bytes=1 << 20) for n in ("run_script.sh", "parser.py")}


def plan(inst: dict, *, image: str, sif_dir: str, run_dir: str, timeout_s: float = 3600.0, phase: str = "grade",
         verifier: str = "v1", repo_bind: str | None = None, tmp_bind: str | None = None,
         home_bind: str | None = None, env: dict | None = None):
    """image must be digest-pinned (the dataset's docker_image / dockerhub_tag are tags and are refused alone).

    verifier="v2": the v2 task verifier (tests/ read-only at /tests, a fresh /logs/verifier, entryscript_v2).
    repo_bind: a user-owned host copy of the image's /app, bound read-write at /app. Needed under setuid
    Apptainer, where the container runs as the invoking user and cannot modify the image's root-owned /app
    through the overlay (MEASURED, docs/SWEPRO_QUALIFICATION.md). Phase 4 (§10) uses it to keep the repository off
    the FUSE root, where access() and entering new directories fail (MEASURED, §9.4).
    tmp_bind: a per-run host scratch dir bound at /tmp (same reason)."""
    check_image_ref(image)
    if phase == "grade" and verifier == "v2":
        mounts = [(f"{run_dir}/workspace", "/workspace", "rw"), (f"{run_dir}/tests", "/tests", "ro"),
                  (f"{run_dir}/logs", "/logs/verifier", "rw")]
        if repo_bind:
            mounts.append((repo_bind, "/app", "rw"))
        if tmp_bind:
            mounts.append((tmp_bind, "/tmp", "rw"))   # per-run host scratch (phase 4, §10); TMPDIR=/tmp
        if home_bind:
            mounts.append((home_bind, "/root", "rw"))  # per-run HOME seeded from the image's /root (§12.A)
        return build_plan(benchmark=BENCH, instance_id=inst["instance_id"], phase="grade", image=image,
                          sif_dir=sif_dir, overlay=f"{run_dir}/overlay.img",
                          inner_argv=["/bin/bash", "--noprofile", "--norc", "/workspace/entryscript.sh"],
                          mounts=mounts, timeout_s=timeout_s, memory_mb=8192, env=env,
                          notes=("v2 verifier: workspace holds patch.diff and entryscript.sh; tests/ is the task's "
                                 "own verifier, read-only; output.json and reward.txt land in logs/",
                                 "official v2 verifier network_mode is public; this plan is network none"))
    if verifier != "v1":
        raise BenchError(f"bad verifier {verifier}")
    if phase == "grade":
        return build_plan(benchmark=BENCH, instance_id=inst["instance_id"], phase="grade", image=image,
                          sif_dir=sif_dir, overlay=f"{run_dir}/overlay.img",
                          inner_argv=["/bin/bash", "/workspace/entryscript.sh"],
                          mounts=[(f"{run_dir}/workspace", "/workspace", "rw")], timeout_s=timeout_s, memory_mb=8192,
                          notes=("workspace holds patch.diff, entryscript.sh, run_script.sh, parser.py; output.json "
                                 "is written there by the benchmark's parser.py",
                                 "official --block_network default is off; this plan is network none"))
    if phase == "agent":
        return build_plan(benchmark=BENCH, instance_id=inst["instance_id"], phase="agent", image=image,
                          sif_dir=sif_dir, overlay=f"{run_dir}/agent-overlay.img", inner_argv=["/bin/bash", "-l"],
                          mounts=[(f"{run_dir}/agent-io", "/agent-io", "rw")], timeout_s=timeout_s, memory_mb=8192,
                          workdir="/app", notes=("agent phase: no tests, no run scripts, network none (v2 README: "
                                                 "agent network_mode no-network)",))
    raise BenchError(f"bad phase {phase}")


def grade_output(inst: dict, output_text, *, run: RunRecord | None = None):
    """Grade from the in-container parser's output.json, with the official set-inclusion criterion."""
    inf = infra_outcome(run)
    if inf:
        return inf
    if run is not None and run.timed_out:
        return outcome("timeout", ("tests_timeout",), resolved=False)
    if not isinstance(output_text, str) or not output_text.strip():
        return outcome("failure", ("no_output",), resolved=False)
    if len(output_text.encode()) > MAX_OUTPUT_JSON:
        return outcome("failure", ("output_too_large",), resolved=False)
    try:
        out = json.loads(output_text)
        tests = out["tests"]
        if not isinstance(tests, list):
            raise TypeError
        passed = set()
        for t in tests:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("status"), str):
                raise TypeError
            if t["status"] == "PASSED":
                passed.add(t["name"])
    except (ValueError, KeyError, TypeError):
        return outcome("failure", ("malformed_output",), resolved=False)
    f2p, p2p = set(inst["fail_to_pass"]), set(inst["pass_to_pass"])
    diag = {"resolved": (f2p | p2p) <= passed, "f2p_pass": len(f2p & passed), "f2p": len(f2p),
            "p2p_pass": len(p2p & passed), "p2p": len(p2p)}
    if diag["resolved"]:
        return outcome("success", (), **diag)
    flags = []
    if f2p - passed:
        flags.append("fail_to_pass_unfixed")
    if p2p - passed:
        flags.append("pass_to_pass_broken")
    if f2p & passed and p2p <= passed:
        flags.append("partial")
    return outcome("failure", flags, **diag)


def _read_small(root, rel, max_bytes):
    try:
        return safe_text(root, rel, max_bytes=max_bytes)
    except BenchError as e:
        if str(e).startswith("missing:"):
            return None
        raise


def grade_v2(inst: dict, run_dir, *, run: RunRecord | None = None):
    """Grade one v2-verifier run from what it left in run_dir (container-written files are untrusted data:
    read with the symlink-refusing loader, size-capped). Our verdict is grade_output on logs/output.json
    with the official criterion; the verifier's own reward.txt is recorded and compared, never trusted."""
    inf = infra_outcome(run)
    if inf:
        return inf
    if run is not None and run.timed_out:
        return outcome("timeout", ("tests_timeout",), resolved=False)
    try:
        rc_text = _read_small(run_dir, "workspace/apply.rc", 64)
        out_text = _read_small(run_dir, "logs/output.json", MAX_OUTPUT_JSON)
        reward = _read_small(run_dir, "logs/reward.txt", 64)
    except BenchError as e:
        return outcome("failure", ("refused_output_file",), resolved=False, error=str(e)[:200])
    if rc_text is None:
        return outcome("infra_error", ("infra:entryscript_did_not_run",), retry_allowed=1)
    if rc_text.strip() != "0":
        return outcome("failure", ("patch_apply_failed",), resolved=False, apply_rc=rc_text.strip()[:8])
    o = grade_output(inst, out_text)
    r = reward.strip() if isinstance(reward, str) else None
    diag = dict(o.diagnostics, reward_txt=r)
    flags = list(o.flags)
    if r not in ("0", "1") or (r == "1") != o.success:
        flags.append("verifier_reward_disagrees")
    return outcome(o.terminal, flags, **diag)


def eval_results(graded: dict) -> dict:
    """Official eval_results.json shape: instance_id -> bool (infra errors are not written; they are retried)."""
    return {iid: o.success for iid, o in sorted(graded.items()) if o.terminal != "infra_error"}


__all__ = ["parse_instance", "load_instances", "contestant_view", "render_prompt", "extract_patch", "patch_record",
           "entryscript", "entryscript_v2", "write_v2_tests", "load_run_scripts", "plan", "grade_output",
           "grade_v2", "eval_results", "STATIC_PATTERNS", "static_scan", "scan_texts"]
