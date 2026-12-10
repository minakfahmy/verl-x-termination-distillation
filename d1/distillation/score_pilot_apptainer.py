"""Probe or run the frozen MBPP+ pair in a separately approved Slurm CPU allocation."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile

MANIFEST_SHA = "d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f"
DATASET_SHA = "7442f720e3502ed2ab8764d58c6ed5eadfe3f09f3bff81582130e3e3f6fc1242"
SAMPLE_SHA = {
    "baseline": "6a03a935877dc335c3bc3dd036ac5847dd333d5649b815c21d079fafef4d1b4f",
    "distilled": "baeba962a6263f215a2bb80dda8fbeef8710643d29390e2af563b6c8a96bd086",
}
CEILINGS = {"memory.max": 4 * 1024**3, "pids.max": 128, "memory.swap.max": 0}


def cpu_count(cpuset):
    count = 0
    for item in cpuset.split(","):
        first, *last = item.split("-")
        start = int(first)
        stop = int(last[0]) if last else start
        if start < 0 or stop < start or len(last) > 1:
            raise ValueError("Invalid kernel cpuset")
        count += stop - start + 1
    return count


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cgroup_location(text):
    lines = [line[3:] for line in text.splitlines() if line.startswith("0::")]
    if len(lines) != 1 or not lines[0].startswith("/") or ".." in Path(lines[0]).parts:
        raise ValueError("Expected a single cgroup v2 location")
    return lines[0]


def cgroup_limits(root, location):
    relative = Path(location.lstrip("/"))
    parents = [root / relative, *(root / part for part in relative.parents)]
    limits = {}
    for name, ceiling in CEILINGS.items():
        values = []
        for parent in parents:
            path = parent / name
            if path.is_file():
                value = path.read_text().strip()
                if value != "max":
                    values.append(int(value))
        if not values or min(values) > ceiling:
            raise ValueError(f"Cannot verify {name} <= {ceiling} in the scoring cgroup")
        limits[name] = min(values)
    # Require an actual cpuset restriction or a finite CPU bandwidth quota.
    quota = []
    for parent in parents:
        path = parent / "cpu.max"
        if path.is_file():
            amount, period = path.read_text().split()
            if amount != "max":
                quota.append(int(amount) / int(period))
    effective = root / relative / "cpuset.cpus.effective"
    cpuset = effective.read_text().strip() if effective.is_file() else ""
    cpus = cpu_count(cpuset) if cpuset else None
    if (cpus is None or cpus > 2) and (not quota or min(quota) > 2):
        raise ValueError("Cannot verify a two-CPU kernel cpuset or bandwidth limit")
    return {**limits, "cpuset_cpus": cpus, "cpu_quota": min(quota) if quota else None}


def namespace_ids():
    return {key: os.readlink(f"/proc/self/ns/{key}") for key in ("net", "pid", "mnt", "ipc")}


def inspect_inside(host_namespaces, sentinel):
    inside = namespace_ids()
    if any(inside[key] == host_namespaces[key] for key in host_namespaces):
        raise ValueError("A required private namespace is missing")
    interfaces = {name for _, name in socket.if_nameindex()}
    if interfaces - {"lo"}:
        raise ValueError(f"Network has non-loopback interfaces: {sorted(interfaces)}")
    if Path(sentinel).exists() or any(Path(p).exists() for p in (
        "/var/run/docker.sock", "/run/apptainer", "/dev/nvidia0",
    )):
        raise ValueError("A disallowed host path or device is visible")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if int(status["CapEff"].strip(), 16) or status["NoNewPrivs"].strip() != "1":
        raise ValueError("Effective capabilities or privilege escalation are not disabled")
    mounts = {}
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mounts[fields[4]] = set(fields[5].split(","))
    forbidden = ("/home", "/root", "/scratch", "/run/user", "/mnt", "/media")
    if any(target == parent or target.startswith(parent + "/") for target in mounts for parent in forbidden):
        raise ValueError("A home, scratch or external filesystem is mounted")
    protected = ("/", "/inputs/check.py", "/inputs/score.py", "/inputs/mbpp.jsonl", "/inputs/samples.jsonl")
    if any("ro" not in mounts.get(path, ()) for path in protected) or "rw" not in mounts.get("/work", ()):
        raise ValueError("Except for /work, root and all input binds must be read-only")
    kernel_cgroup = "/sys/fs/cgroup"
    if ("ro" not in mounts.get(kernel_cgroup, ())
            or any(target.startswith(kernel_cgroup + "/") and "rw" in flags for target, flags in mounts.items())):
        raise ValueError("Kernel cgroup controls must be mounted read-only")
    allowed_roots = {"/", "/work", "/tmp", "/var/tmp", "/dev", "/proc", "/sys",
                     "/etc/passwd", "/etc/group", "/etc/resolv.conf", "/etc/hosts", "/etc/hostname",
                     *protected}
    if any(target not in allowed_roots and not target.startswith(("/dev/", "/proc/", "/sys/"))
           for target in mounts):
        raise ValueError("An unexpected mount is visible inside the container")
    if any(key in os.environ for key in ("SSH_AUTH_SOCK", "AWS_ACCESS_KEY_ID", "HF_TOKEN", "GITHUB_TOKEN")):
        raise ValueError("A credential environment variable reached the container")
    location = cgroup_location(Path("/proc/self/cgroup").read_text())
    return {"namespaces": inside, "interfaces": sorted(interfaces),
            "limits": cgroup_limits(Path("/sys/fs/cgroup"), location), "cgroup": location,
            "evalplus": version("evalplus")}


def check_pair(dataset, paired, evidence, *, full_job=None, evidence_sha=None):
    if digest(dataset) != DATASET_SHA:
        raise ValueError("Expected the exact MBPP+ v0.2.0 frozen test subset")
    raw_evidence = evidence.read_bytes()
    info = json.loads(raw_evidence)
    if full_job is not None and (not re.fullmatch(r"[1-9][0-9]*", full_job)
                                 or full_job in {"2528353", "2599850"}
                                 or not evidence_sha or digest(evidence) != evidence_sha):
        raise ValueError("Full scoring requires the independently checked pair-evidence hash and new inference job")
    job = full_job or "2599850"
    if (info["tasks"] != 20 or info["max_new_tokens"] != 256 or info["decoding"] != "greedy"
            or info["dtype"] != "torch.bfloat16" or info["jobs"] != {"baseline": "2528353", "distilled": job}
            or info["sha256"]["manifest"] != MANIFEST_SHA
            or info["slurm"] != {"job_id": job, "state": "COMPLETED", "exit_code": "0:0"}):
        raise ValueError("Missing verified frozen-pair provenance")
    tests = [json.loads(line)["task_id"] for line in dataset.read_bytes().splitlines()]
    if len(tests) != 20 or len(set(tests)) != 20:
        raise ValueError("Invalid pinned benchmark task set")
    pins = ({"baseline": SAMPLE_SHA["baseline"], "distilled": info["sha256"]["distilled_samples"]}
            if full_job else SAMPLE_SHA)
    if full_job and info["sha256"]["baseline_raw"] != "77b8cff79d364a44affffb63bbadaec63081b18197e66a54ea704d355ee5591a":
        raise ValueError("Full comparison must reuse the verified original baseline")
    for arm, expected in pins.items():
        sample = paired / f"{arm}.jsonl"
        if expected != info["sha256"][f"{arm}_samples"] or digest(sample) != expected:
            raise ValueError(f"{arm}: staged sample hash mismatch")
        rows = [json.loads(line) for line in sample.read_bytes().splitlines()]
        if (any(set(row) != {"task_id", "solution"} or not isinstance(row["solution"], str) for row in rows)
                or [row["task_id"] for row in rows] != tests):
            raise ValueError(f"{arm}: sample schema or frozen task order mismatch")
    return pins


def launch(args, dataset, sample, work, sentinel, *, score, sample_pin=None):
    executable = shutil.which("apptainer")
    timeout = shutil.which("timeout")
    if not executable or not timeout:
        raise ValueError("Load Apptainer and make GNU timeout available")
    if image_digest(args.image) != args.image_sha256:
        raise ValueError("SIF SHA-256 does not match the approved image")
    this_file = Path(__file__).resolve()
    binds = [(this_file, "/inputs/check.py", "ro"),
             (this_file.with_name("score_pilot_in_container.py"), "/inputs/score.py", "ro"),
             (dataset, "/inputs/mbpp.jsonl", "ro"), (sample, "/inputs/samples.jsonl", "ro"),
             (work, "/work", "rw")]
    command = [timeout, "--kill-after=10s", "20m" if score else "60s", executable, "exec",
               "--containall", "--cleanenv", "--no-eval", "--no-privs", "--net", "--network", "none",
               "--no-mount", "home,cwd,hostfs,bind-paths", "--cpus", "2", "--memory", "4G",
               "--memory-swap", "4G", "--pids-limit", "128", "--cwd", "/work",
               "--env", "HOME=/tmp,XDG_CACHE_HOME=/tmp"]
    for source, target, access in binds:
        resolved = source.resolve(strict=True)
        if any(c in str(resolved) for c in (":", ",", "\n")):
            raise ValueError("Unsafe Apptainer bind path delimiter")
        command += ["--bind", f"{resolved}:{target}:{access}"]
    command += ["--bind", "/sys/fs/cgroup:/sys/fs/cgroup:ro"]
    if score and not re.fullmatch(r"[0-9a-f]{64}", sample_pin or ""):
        raise ValueError("Missing approved sample pin")
    pins = {"mbpp.jsonl": DATASET_SHA, "samples.jsonl": sample_pin} if score else {}
    command += [str(args.image.resolve(strict=True)), "python", "-I", "-B", "/inputs/check.py",
                "_inside", json.dumps(namespace_ids()), str(sentinel), json.dumps(pins)]
    # Do not pass host bind variables, library paths, tokens or Slurm environment
    # into Apptainer. The scheduler cgroup membership is inherited by the process.
    clean_env = {"PATH": os.defpath, "HOME": str(sentinel.parent), "TMPDIR": str(sentinel.parent)}
    with (work / "container.log").open("xb") as log:
        subprocess.run(command, cwd=sentinel.parent, env=clean_env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def image_digest(image):
    if not image.is_file() or image.suffix.lower() != ".sif":
        raise ValueError("Use an existing vetted local SIF file")
    return digest(image)


def verify_probe(path, expected_sif_sha):
    info = json.loads(path.read_bytes())
    log = path.parent / "probe/container.log"
    if (info.get("mode") != "probe" or info.get("sif_sha256") != expected_sif_sha
            or info.get("results_sha256") != {}
            or info.get("isolation_logs_sha256") != {"probe": digest(log)}):
        raise ValueError("Expected intact inert-probe evidence for the same approved SIF")
    return digest(path)


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "_inside":
        report = inspect_inside(json.loads(sys.argv[2]), sys.argv[3])
        if report["evalplus"] != "0.2.0":
            raise ValueError("Expected EvalPlus 0.2.0")
        pins = json.loads(sys.argv[4])
        if pins:
            if set(pins) != {"mbpp.jsonl", "samples.jsonl"} or any(
                digest(Path("/inputs") / name) != value for name, value in pins.items()
            ):
                raise ValueError("Mounted samples or benchmark changed after host verification")
        os.environ["MBPP_OVERRIDE_PATH"] = "/inputs/mbpp.jsonl"
        from evalplus import evaluate

        if not Path(evaluate.CACHE_DIR).resolve().is_relative_to("/tmp"):
            raise ValueError("EvalPlus must have a sandbox-local cache")
        print(json.dumps({**report, "mounted_input_sha256": pins}, sort_keys=True), flush=True)
        if pins:
            import resource

            resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2, 64 * 1024**2))
            os.environ["QWEN_PILOT_SANDBOX"] = "1"
            runpy.run_path("/inputs/score.py", run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "score"))
    for field in ("image", "output", "benchmark", "paired", "pair-evidence"):
        parser.add_argument(f"--{field}", type=Path, required=field in {"image", "output"})
    parser.add_argument("--image-sha256", required=True)
    parser.add_argument("--approval-reference")
    parser.add_argument("--probe-evidence", type=Path)
    parser.add_argument("--full-distilled-job")
    parser.add_argument("--pair-evidence-sha256")
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID", "")
    location = cgroup_location(Path("/proc/self/cgroup").read_text())
    if not job.isdecimal() or not re.search(rf"(?:^|/)job_{job}(?:/|\.|$)", location):
        raise ValueError("Run only inside an authorized Slurm compute job cgroup")
    probe_sha = None
    pins = None
    if bool(args.full_distilled_job) != bool(args.pair_evidence_sha256) or (
            args.mode == "probe" and args.full_distilled_job):
        parser.error("Full scoring mode requires both full job ID and pair evidence SHA-256")
    if args.mode == "score":
        if (not args.approval_reference or not args.approval_reference.strip()
                or not all((args.benchmark, args.paired, args.pair_evidence, args.probe_evidence))):
            parser.error("Scoring requires separate approval, inert-probe evidence and verified inputs")
        probe_sha = verify_probe(args.probe_evidence, args.image_sha256)
        pins = check_pair(args.benchmark, args.paired, args.pair_evidence,
                          full_job=args.full_distilled_job, evidence_sha=args.pair_evidence_sha256)
    args.output.mkdir(exist_ok=False)
    args.output = args.output.resolve()
    plan = {"slurm_job_id": job, "sif_sha256": args.image_sha256,
            "approval_reference": args.approval_reference, "mode": args.mode,
            "approved_probe_sha256": probe_sha,
            "dataset_sha256": DATASET_SHA if args.mode == "score" else None,
            "sample_sha256": pins}
    if args.full_distilled_job:
        plan.update(full_distilled_job=args.full_distilled_job, pair_evidence_sha256=args.pair_evidence_sha256)
    with (args.output / "plan.json").open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2)
    logs, results = {}, {}
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        sentinel = Path(tmp) / "unmounted-sentinel"
        sentinel.touch()
        inert = Path(tmp) / "inert.jsonl"
        inert.write_text("{}\n")
        stages = [("probe", inert, inert)]
        if args.mode == "score":
            stages.extend((arm, args.benchmark, args.paired / f"{arm}.jsonl") for arm in SAMPLE_SHA)
        for name, dataset, sample in stages:
            work = args.output / name
            work.mkdir()
            launch(args, dataset, sample, work, sentinel, score=name != "probe",
                   sample_pin=pins[name] if name != "probe" else None)
            logs[name] = digest(work / "container.log")
            if name != "probe":
                result = work / "samples_eval_results.json"
                results[name] = digest(result)
                print(name, results[name])
    with (args.output / "execution.json").open("x", encoding="utf-8") as handle:
        json.dump({**plan, "isolation_logs_sha256": logs, "results_sha256": results}, handle, indent=2)


if __name__ == "__main__":
    main()
