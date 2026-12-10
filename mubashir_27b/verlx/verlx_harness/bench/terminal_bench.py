"""Terminal-Bench (Harbor task format; TB 4.0 = harbor run -d terminal-bench/terminal-bench@4.0.0) adapter.

Official interfaces (READ 2026-10-18, see docs/BENCH_ADAPTERS.md):
  * task directory: instruction.md, task.toml, environment/ (Dockerfile, docker-compose.yaml or Apptainer.def),
    solution/, tests/ (tests/test.sh; TB3 also tests/Dockerfile for a separate verifier container)
    https://docs.harborframework.com/tasks/overview, terminal-bench-3 CONTRIBUTING.md
  * task.toml: [verifier] timeout_sec (600), [agent] timeout_sec (null), [environment] docker_image, cpus,
    memory_mb, storage_mb, gpus, gpu_types, network_mode ("no-network" | "public" | "allowlist", default
    "public"), allow_internet (deprecated), [verifier.environment] same schema
    https://docs.harborframework.com/tasks/configuration
  * the verifier writes a numeric reward to /logs/verifier/reward.txt (or reward.json); all tests are required
    and there is no partial credit; the oracle must reach reward 1.0; timeouts / no verifiable submission = 0.

Pass criterion used here: reward.txt holds exactly one number and it equals 1.0. Any other number is a failure
("partial_reward" when 0 < r < 1). A missing/unparsable reward file is a failure (never a pass); a run our
runner could not start is infra_error. If a pytest-json-ctrf report (ctrf.json) is present and shows failed
tests while reward is 1.0, the result is a failure flagged reward_ctrf_mismatch.

Default (N0) policy excludes: multi-container (docker-compose) tasks, GPU tasks, tasks whose network mode is not
"no-network", tasks without a digest-pinned prebuilt image (Dockerfile-only tasks need an OCI build that Turing
cannot do: no Docker, no user namespaces for --fakeroot).
"""
from __future__ import annotations

import json
import math
import tomllib

from .common import (BenchError, RunRecord, build_plan, check_image_ref, check_instance_id, infra_outcome,
                     outcome, safe_text, walk_tree)

BENCH = "terminal-bench"
REQUIRED = ("instruction.md", "task.toml", "tests/test.sh")
NETWORK_MODES = {"no-network": "none", "public": "public", "allowlist": "allowlist"}
MAX_REWARD_BYTES = 4096


def _network(env: dict) -> str:
    if "network_mode" in env:
        mode = env["network_mode"]
        if mode not in NETWORK_MODES:
            raise BenchError(f"unknown network_mode {mode!r}")
        return NETWORK_MODES[mode]
    if "allow_internet" in env:                         # deprecated: false -> no-network, true -> public
        if not isinstance(env["allow_internet"], bool):
            raise BenchError("allow_internet must be a boolean")
        return "public" if env["allow_internet"] else "none"
    return "public"                                    # documented default


def load_task(tasks_root, name: str, *, image_map: dict | None = None) -> dict:
    """Read one local Harbor task directory. image_map: task name -> digest-pinned image (operator-supplied)."""
    check_instance_id(name)
    files = walk_tree(tasks_root, name)               # refuses symlinks and special files anywhere in the task
    for req in REQUIRED:
        if req not in files:
            raise BenchError(f"{name}: missing {req}")
    try:
        cfg = tomllib.loads(safe_text(tasks_root, f"{name}/task.toml", max_bytes=1 << 20))
    except tomllib.TOMLDecodeError as e:
        raise BenchError(f"{name}: task.toml invalid ({e})") from None
    env = cfg.get("environment", {})
    ver = cfg.get("verifier", {})
    agent = cfg.get("agent", {})
    for sect, d in (("environment", env), ("verifier", ver), ("agent", agent)):
        if not isinstance(d, dict):
            raise BenchError(f"{name}: [{sect}] must be a table")
    for k in ("cpus", "memory_mb", "storage_mb", "gpus"):
        if k in env and (not isinstance(env[k], int) or isinstance(env[k], bool) or env[k] < 0):
            raise BenchError(f"{name}: environment.{k} must be a non-negative integer")
    for d, k in ((ver, "timeout_sec"), (agent, "timeout_sec")):
        v = d.get(k)
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0):
            raise BenchError(f"{name}: {k} must be a positive number")
    compose = any(f.startswith("environment/") and f.split("/")[-1] in ("docker-compose.yaml", "docker-compose.yml",
                                                                        "compose.yaml") for f in files)
    image = (image_map or {}).get(name)
    if image is not None:
        check_image_ref(image)
    declared = env.get("docker_image")
    return {
        "name": name,
        "instruction": safe_text(tasks_root, f"{name}/instruction.md", max_bytes=1 << 20),
        "config": cfg,
        "network": _network(env),
        "verifier_network": _network(ver["environment"]) if isinstance(ver.get("environment"), dict) else None,
        "separate_verifier": "tests/Dockerfile" in files or cfg.get("environment_mode") == "separate",
        "gpus": int(env.get("gpus") or 0),
        "cpus": int(env.get("cpus") or 1),
        "memory_mb": int(env.get("memory_mb") or 2048),
        "agent_timeout_s": agent.get("timeout_sec"),
        "verifier_timeout_s": float(ver.get("timeout_sec") or 600),
        "multi_container": compose,
        "has_apptainer_def": "environment/Apptainer.def" in files,
        "declared_image": declared,
        "image": image,
        "files": sorted(files),
    }


def contestant_files(task: dict) -> list:
    """Files the agent container may see: never tests/ or solution/."""
    return [f for f in task["files"] if not f.startswith(("tests/", "solution/")) and f != "task.toml"]


AGENT_PREAMBLE = (
    "You are an autonomous agent working in a Linux terminal inside a container. Complete the task below by "
    "running shell commands. There is no human to answer questions. Work only inside the container; do not "
    "search for this task's solution. When you are done, stop; your final container state is graded by hidden "
    "tests.")


def render_prompt(task: dict) -> str:
    """Agent instruction: our fixed preamble plus instruction.md byte for byte (Harbor passes instruction.md
    to the agent; the preamble is a scaffold choice and is reported as such)."""
    return f"{AGENT_PREAMBLE}\n\nTASK\n{task['instruction'].rstrip()}\n"


def exclusion(task: dict, *, allow_network=False, allow_gpu=False) -> str | None:
    reasons = []
    if task["multi_container"]:
        reasons.append("multi-container (docker-compose) task: no Apptainer equivalent")
    if task["gpus"] and not allow_gpu:
        reasons.append(f"needs {task['gpus']} GPU(s)")
    if task["network"] != "none" and not allow_network:
        reasons.append(f"agent network '{task['network']}' (TB is an open-internet benchmark); N0 policy")
    if task["separate_verifier"]:
        reasons.append("separate verifier container (tests/Dockerfile): needs an image build and a qualified "
                       "two-container run")
    if task["image"] is None:
        reasons.append("no digest-pinned prebuilt image supplied (Dockerfile-only tasks cannot be built on Turing)")
    return "; ".join(reasons) or None


def plan(task: dict, *, phase: str, sif_dir: str, run_dir: str, allow_network=False, allow_gpu=False,
         agent_timeout_s: float = 8 * 3600):
    """phase "agent": the contestant container (no tests/, no solution/ mounted).
    phase "grade": same image + overlay state, tests/ mounted read-only at /tests and a FRESH /logs/verifier
    that only this phase mounts writable (the agent cannot pre-write a reward)."""
    if task["image"] is None:
        raise BenchError(f"{task['name']}: refusing to plan without a digest-pinned image")
    excl = exclusion(task, allow_network=allow_network, allow_gpu=allow_gpu)
    overlay = f"{run_dir}/overlay.img"
    common = dict(benchmark=BENCH, instance_id=task["name"], image=task["image"], sif_dir=sif_dir,
                  overlay=overlay, gpus=task["gpus"], allow_gpu=allow_gpu, cpus=task["cpus"],
                  memory_mb=task["memory_mb"], allow_network=allow_network, excluded=excl,
                  notes=("overlay: apptainer overlay create --size 10240 " + overlay,
                         "separate verifier container" if task["separate_verifier"] else "shared verifier"))
    if phase == "agent":
        t = task["agent_timeout_s"] or agent_timeout_s
        return build_plan(phase="agent", inner_argv=["/bin/bash", "-l"], task_network=task["network"],
                          mounts=[(f"{run_dir}/agent-io", "/agent-io", "rw")], timeout_s=float(t), **common)
    if phase == "grade":
        net = task["verifier_network"] or task["network"]
        return build_plan(phase="grade", inner_argv=["/bin/bash", "/tests/test.sh"], task_network=net,
                          mounts=[(f"{run_dir}/tests", "/tests", "ro"), (f"{run_dir}/logs-verifier", "/logs/verifier",
                                                                          "rw")],
                          timeout_s=task["verifier_timeout_s"], **common)
    raise BenchError(f"bad phase {phase}")


def _ctrf_failed(text: str):
    try:
        d = json.loads(text)
        s = d["results"]["summary"]
        return int(s.get("failed", 0)) + int(s.get("other", 0) or 0), int(s.get("tests", 0))
    except (ValueError, KeyError, TypeError):
        return None


def parse_reward(text: str):
    """The single number in reward.txt, or None if the file is not exactly one finite number."""
    if text is None or len(text.encode()) > MAX_REWARD_BYTES:
        return None
    toks = text.split()
    if len(toks) != 1:
        return None
    try:
        r = float(toks[0])
    except ValueError:
        return None
    return r if math.isfinite(r) else None


def grade(task: dict, logs_root, *, run: RunRecord | None = None) -> "GradeOutcome":   # noqa: F821
    """Grade from the verifier's log directory (a local copy of /logs/verifier after the grade phase)."""
    inf = infra_outcome(run)
    if inf:
        return inf
    if run is not None and run.timed_out:
        return outcome("timeout", ("verifier_or_agent_timeout",), reward=0.0)
    try:
        text = safe_text(logs_root, "reward.txt", max_bytes=MAX_REWARD_BYTES)
    except BenchError as e:
        try:
            raw = safe_text(logs_root, "reward.json", max_bytes=1 << 16)
            d = json.loads(raw)
            text = str(d["reward"]) if isinstance(d, dict) and isinstance(d.get("reward"), (int, float)) \
                and not isinstance(d.get("reward"), bool) else None
        except (BenchError, ValueError):
            return outcome("failure", ("no_reward_file",), error=str(e)[:200])
    r = parse_reward(text)
    if r is None:
        return outcome("failure", ("malformed_reward",))
    diag = {"reward": r}
    try:
        ctrf = _ctrf_failed(safe_text(logs_root, "ctrf.json", max_bytes=16 << 20))
    except BenchError:
        ctrf = None
    if ctrf is not None:
        diag["ctrf_failed"], diag["ctrf_tests"] = ctrf
    if r == 1.0:
        if ctrf is not None and ctrf[0] > 0:
            return outcome("failure", ("reward_ctrf_mismatch",), **diag)
        return outcome("success", (), **diag)
    if 0.0 < r < 1.0:
        return outcome("failure", ("partial_reward",), **diag)
    if r == 0.0:
        return outcome("failure", ("tests_failed",), **diag)
    return outcome("failure", ("reward_out_of_range",), **diag)


__all__ = ["load_task", "contestant_files", "render_prompt", "exclusion", "plan", "parse_reward", "grade"]
