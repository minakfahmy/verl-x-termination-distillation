"""Preflight, stage and report the paired frozen MBPP+ experiment without executing solutions."""

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics

from check_smoke_run import completed, tensor_keys
from prepare_data import PILOT_MANIFEST_SHA256, index_records, sha256

BASELINE_RAW_SHA256 = "77b8cff79d364a44affffb63bbadaec63081b18197e66a54ea704d355ee5591a"


def verified_raw(manifest, raw, expected_sha=None, cap=None, job_id=None):
    digest = sha256(manifest.read_bytes())
    if digest != PILOT_MANIFEST_SHA256:
        raise ValueError("Frozen pilot hash mismatch")
    if expected_sha and sha256(raw.read_bytes()) != expected_sha:
        raise ValueError("Historical baseline output hash mismatch")
    tasks, records = index_records(manifest), index_records(raw)
    if len(tasks) != 20 or records.keys() != tasks.keys():
        raise ValueError("Expected one output per frozen pilot task")
    caps = {row.get("max_new_tokens") for row in records.values()}
    jobs = {row.get("slurm_job_id") for row in records.values()}
    if len(caps) != 1 or len(jobs) != 1:
        raise ValueError("Mixed generation caps or Slurm job IDs")
    actual_cap, actual_job = next(iter(caps)), next(iter(jobs))
    if (type(actual_cap) is not int or not 1 <= actual_cap <= 1024
            or not isinstance(actual_job, str) or not actual_job.isdecimal()
            or (cap is not None and cap != actual_cap) or (job_id is not None and job_id != actual_job)):
        raise ValueError("Unexpected generation cap or job ID")
    for tid, row in records.items():
        tokens = row.get("generated_token_ids")
        seconds = row.get("generation_seconds")
        if (row.get("status") != "success" or row.get("manifest_sha256") != digest
                or row.get("prompt_sha256") != sha256(tasks[tid]["prompt"].encode())
                or row.get("model_parameter_dtype") != "torch.bfloat16" or row.get("decoding") != "greedy"
                or not isinstance(row.get("generated_text"), str) or not isinstance(tokens, list)
                or not 0 < len(tokens) <= actual_cap or any(type(t) is not int or t < 0 for t in tokens)
                or row.get("generated_token_count_including_eos") != len(tokens)
                or row.get("token_cap_reached") is not (len(tokens) == actual_cap)
                or type(row.get("eos_observed")) is not bool
                or type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0):
            raise ValueError(f"{tid}: invalid generation record")
    return tasks, records, actual_cap, actual_job


def samples_bytes(tasks, records):
    rows = []
    for tid in tasks:
        solution = records[tid]["generated_text"].strip()
        fence = re.fullmatch(r"```(?:python|py)?[ \t]*\n(.*?)\n```", solution, re.S | re.I)
        rows.append(json.dumps({"task_id": tid, "solution": fence[1] if fence else solution}, ensure_ascii=False))
    return ("\n".join(rows) + "\n").encode()


def check_checkpoint(model):
    config = json.loads((model / "config.json").read_bytes())
    if config.get("model_type") != "qwen2":
        raise ValueError(f"{model}: expected Qwen2 model configuration")
    index = model / "model.safetensors.index.json"
    if index.exists():
        shards = {}
        for key, filename in json.loads(index.read_bytes())["weight_map"].items():
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Invalid checkpoint shard name")
            shards.setdefault(filename, set()).add(key)
        if not shards or any(tensor_keys(model / name) != keys for name, keys in shards.items()):
            raise ValueError("Checkpoint shard index mismatch")
    else:
        tensor_keys(model / "model.safetensors")


def check_tokenizers(tasks, original, merged):
    """Load local tokenizers only; no model weights or GPU are used."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from transformers import AutoTokenizer

    before, after = [AutoTokenizer.from_pretrained(p, local_files_only=True, trust_remote_code=False)
                     for p in (original, merged)]
    for tid, row in tasks.items():
        messages = [{"role": "user", "content": row["prompt"]}]
        rendered = [t.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    for t in (before, after)]
        tokens = [t(s, add_special_tokens=False)["input_ids"] for t, s in zip((before, after), rendered)]
        if rendered[0] != rendered[1] or tokens[0] != tokens[1]:
            raise ValueError(f"{tid}: merged tokenizer does not reproduce baseline input")
    effective = []
    for path, tokenizer in ((original, before), (merged, after)):
        config_path = path / "generation_config.json"
        config = json.loads(config_path.read_bytes()) if config_path.exists() else json.loads(
            (path / "config.json").read_bytes())
        eos = config.get("eos_token_id") or tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        if None in eos_ids or not eos_ids:
            raise ValueError(f"{path}: missing EOS policy")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else next(iter(eos_ids))
        effective.append((eos_ids, pad))
    if effective[0] != effective[1]:
        raise ValueError("Merged EOS or padding policy differs from baseline")


def pair_record(args, tasks, baseline, distilled, cap, jobs):
    files = {"manifest": args.manifest, "baseline_raw": args.baseline_raw,
             "distilled_raw": args.distilled_raw}
    for arm, records in (("baseline", baseline), ("distilled", distilled)):
        path = args.paired_dir / f"{arm}.jsonl"
        if path.read_bytes() != samples_bytes(tasks, records):
            raise ValueError(f"{arm}: staged samples differ from verified raw generations")
        files[f"{arm}_samples"] = path
    return {"sha256": {name: sha256(path.read_bytes()) for name, path in files.items()},
            "jobs": {"baseline": jobs[0], "distilled": jobs[1]},
            "tasks": len(tasks), "max_new_tokens": cap, "decoding": "greedy", "dtype": "torch.bfloat16",
            "different_text": sum(baseline[t]["generated_text"] != distilled[t]["generated_text"] for t in tasks)}


def benchmark_subset(manifest, dataset, expected_sha):
    if sha256(manifest.read_bytes()) != PILOT_MANIFEST_SHA256:
        raise ValueError("Frozen pilot hash mismatch")
    data = dataset.read_bytes()
    if sha256(data) != expected_sha:
        raise ValueError("Approved source benchmark hash mismatch")
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    tasks = index_records(manifest)
    selected = {}
    for line in data.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row["task_id"]
        if tid not in tasks:
            continue
        call = re.search(r"(?m)^\s*assert\s+(\w+)\s*\(", tasks[tid]["prompt"])
        if (tid in selected or not call or call[1] != row.get("entry_point")
                or not all(isinstance(row.get(k), list) and row[k] for k in ("base_input", "plus_input"))
                or not all(isinstance(row.get(k), str) and row[k].strip()
                           for k in ("prompt", "canonical_solution"))
                or type(row.get("atol")) not in (int, float)
                or not math.isfinite(row["atol"]) or row["atol"] < 0):
            raise ValueError(f"{tid}: duplicate, incomplete or incompatible benchmark row")
        selected[tid] = line
    if len(tasks) != 20 or selected.keys() != tasks.keys():
        raise ValueError("Benchmark release does not cover all frozen pilot IDs")
    return b"".join(selected[tid] + b"\n" for tid in tasks)


def compare_benchmarks(manifest, archived, publisher, archived_sha, publisher_sha):
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate key in benchmark JSON")
        return obj

    sides = []
    for file, pin in ((archived, archived_sha), (publisher, publisher_sha)):
        # The subset validator checks hashes, coverage, entry points and test schema.
        ordered = benchmark_subset(manifest, file, pin)
        raw = file.read_bytes()
        raw = gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
        rows = [json.loads(line, object_pairs_hook=unique_object) for line in raw.splitlines() if line.strip()]
        if len(rows) != 20:
            raise ValueError(f"{file}: expected an exact 20-task subset")
        sides.append(([row["task_id"] for row in rows], {
            obj["task_id"]: obj for obj in (json.loads(line) for line in ordered.splitlines())
        }))
    (archive_order, archive_rows), (publisher_order, publisher_rows) = sides
    differences = {}
    for tid, left in archive_rows.items():
        right = publisher_rows[tid]
        fields = sorted(set(left) ^ set(right) | {
            key for key in left.keys() & right.keys()
            if json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True)
        })
        if fields:
            differences[tid] = fields
    return {"archived_sha256": archived_sha, "publisher_sha256": publisher_sha,
            "same_bytes": archived_sha == publisher_sha, "same_task_order": archive_order == publisher_order,
            "same_decoded_records": not differences, "different_fields": differences}


def scores(evidence, arm, result_path, samples, tasks):
    arm_record = evidence["arms"][arm]
    raw = result_path.read_bytes()
    if arm_record["samples_sha256"] != sha256(samples) or arm_record["results_sha256"] != sha256(raw):
        raise ValueError(f"{arm}: results do not match the approved samples and scoring record")
    result = json.loads(raw)
    if result.get("hash") != evidence["dataset_evalplus_md5"]:
        raise ValueError(f"{arm}: EvalPlus used a different dataset")
    rows = result["eval"]
    if rows.keys() != tasks.keys():
        raise ValueError(f"{arm}: scorer result does not cover the 20 frozen IDs")
    if arm_record.get("infrastructure_errors") != 0:
        raise ValueError(f"{arm}: unresolved scorer infrastructure errors")
    outcomes = {}
    for tid, row in rows.items():
        if row.get("nfiles") != 1 or len(row["base"]) != 1 or len(row["plus"]) != 1:
            raise ValueError(f"{arm}/{tid}: expected one base and one plus outcome")
        base, plus = row["base"][0][0], row["plus"][0][0]
        if base not in {"success", "failed", "timed out"} or plus not in {"success", "failed", "timed out"}:
            raise ValueError(f"{arm}/{tid}: unknown correctness outcome")
        outcomes[tid] = (base, plus)
    return outcomes


def report(args, tasks, baseline, distilled, cap, jobs):
    full = getattr(args, "full", False)
    evidence = json.loads(args.scoring_evidence.read_bytes())
    if (not evidence.get("approval_reference") or not evidence.get("scoring_owner")
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", evidence["image_digest"])
            or not re.fullmatch(r"[0-9a-f]{64}", evidence["dataset_sha256"])
            or evidence.get("manifest_sha256") != PILOT_MANIFEST_SHA256
            or evidence.get("harness_revision") != "v0.2.0"):
        raise ValueError("Missing sandbox approval, pinned scorer or dataset evidence")
    dataset = args.benchmark.read_bytes()
    if (evidence["dataset_sha256"] != sha256(dataset)
            or evidence.get("dataset_evalplus_md5") != hashlib.md5(dataset, usedforsecurity=False).hexdigest()
            or index_records(args.benchmark).keys() != tasks.keys()):
        raise ValueError("Benchmark file differs from approved scorer evidence")
    pair = pair_record(args, tasks, baseline, distilled, cap, jobs)
    slurm = json.loads(args.inference_evidence.read_bytes())
    if slurm != {**pair, "slurm": {"job_id": jobs[1], "state": "COMPLETED", "exit_code": "0:0"}}:
        raise ValueError("Independent Slurm evidence does not match staged inputs")
    execution = None
    if full and not args.scoring_execution:
        raise ValueError("Full report requires verified scoring execution")
    if args.scoring_execution:
        raw_execution = args.scoring_execution.read_bytes()
        execution = json.loads(raw_execution)
        if (sha256(raw_execution) != evidence.get("execution_sha256")
                or "sha256:" + execution["sif_sha256"] != evidence["image_digest"]
                or execution.get("mode") != "score"
                or not re.fullmatch(r"[0-9a-f]{64}", execution.get("approved_probe_sha256") or "")
                or execution.get("dataset_sha256") != evidence["dataset_sha256"]
                or execution.get("approval_reference") != evidence["approval_reference"]
                or execution.get("results_sha256") != {
                    arm: evidence["arms"][arm]["results_sha256"] for arm in ("baseline", "distilled")
                }
                or execution.get("sample_sha256") != {
                    arm: pair["sha256"][f"{arm}_samples"] for arm in ("baseline", "distilled")
                }
                or (full and (execution.get("full_distilled_job") != jobs[1]
                                   or execution.get("pair_evidence_sha256") != sha256(args.inference_evidence.read_bytes())))):
            raise ValueError("Apptainer execution record differs from verified scoring evidence")
    verified = [
        scores(evidence, arm, path, samples_bytes(tasks, rows), tasks)
        for arm, path, rows in (("baseline", args.baseline_results, baseline),
                                ("distilled", args.distilled_results, distilled))
    ]
    student = json.loads(args.student_audit.read_bytes())
    teacher = json.loads(args.teacher_audit.read_bytes())
    if (student.get("pilot_sha256") != PILOT_MANIFEST_SHA256
            or not re.fullmatch(r"[0-9a-f]{40}", args.teacher_revision)):
        raise ValueError("Missing student pilot provenance or pinned teacher revision")
    if full and (any(teacher[split].get("rows") != count
                     for split, count in (("train", 200), ("validation", 40)))
                 or teacher.get("review_sha256") not in {
                     "393e2e3d3604dc8dfecdc6c539c0c7c97bcffb3a1e558fdc2674cdd192d941a9",
                     "915c4865db7e6c9ce36e9aa9fd0c810a0e8b9848e5402aa3f3dfe66f4fb01c3b",
                 }):
        raise ValueError("Full comparison requires audited teacher inputs from an exact checked 200/40 packet")
    run = args.distilled_raw.parent
    receipt = run / "execution-job-id"
    if receipt.exists() and receipt.read_text().strip() != jobs[1]:
        raise ValueError("Existing wrapper receipt conflicts with Slurm evidence")
    if (run / "manifest.jsonl").exists() and sha256((run / "manifest.jsonl").read_bytes()) != PILOT_MANIFEST_SHA256:
        raise ValueError("Existing archived manifest conflicts with frozen pilot")
    details = {
        "teacher_revision": args.teacher_revision, "teacher_audit": teacher, "student_audit": student,
        "scoring_evidence": evidence, "scoring_execution": execution,
        "slurm_accounting": args.accounting.read_text(),
        "paired_inputs": slurm,
        "distilled_gpu_snapshot": args.gpu_snapshot.read_text() if args.gpu_snapshot else None,
        "inference_evaluator_sha256": sha256((run / "evaluate_baseline.py").read_bytes())
        if (run / "evaluate_baseline.py").is_file() else None,
        "input_hashes": {key: sha256(getattr(args, key).read_bytes()) for key in (
            "baseline_raw", "distilled_raw", "baseline_results", "distilled_results", "student_audit", "teacher_audit")},
    }
    print("# Frozen MBPP+ full-run comparison\n" if full else "# Frozen MBPP+ smoke comparison\n")
    print("| Measure | Original student | Distilled student | Difference |\n| --- | ---: | ---: | ---: |")
    for index, label in ((0, "Base pass@1"), (1, "Base + plus pass@1")):
        passed = [{tid for tid in tasks if all(status == "success" for status in result[tid][:index + 1])}
                  for result in verified]
        totals = list(map(len, passed))
        print(f"| {label} | {totals[0]}/20 ({totals[0]/20:.1%}) | {totals[1]}/20 ({totals[1]/20:.1%}) | "
              f"{(totals[1] - totals[0])*5:+d} pp |")
        if index == 1:
            wins, losses = len(passed[1] - passed[0]), len(passed[0] - passed[1])
    for label, field in (("Mean generation seconds", "generation_seconds"),
                         ("Mean generated tokens", "generated_token_count_including_eos"),
                         ("EOS observed", "eos_observed"), ("Token cap hits", "token_cap_reached")):
        agg = sum if field in {"eos_observed", "token_cap_reached"} else statistics.mean
        values = [agg(row[field] for row in records.values()) for records in (baseline, distilled)]
        print(f"| {label} | {values[0]:.4g} | {values[1]:.4g} | — |")
    print("\n| Task | Baseline base | Baseline plus | Distilled base | Distilled plus |")
    print("| --- | --- | --- | --- | --- |")
    for tid in tasks:
        print(f"| {tid} | " + " | ".join(verified[0][tid] + verified[1][tid]) + " |")
    print("\nThe scorer distinguishes failed tests from timeouts. It does not identify a specific cause for every failure.")
    print(f"\nPaired plus wins/losses: {wins}/{losses}. Inference jobs: {jobs[0]} / {jobs[1]}. "
          f"Greedy BF16, one sample per task, cap {cap}, frozen manifest `{PILOT_MANIFEST_SHA256}`. "
          "Latency excludes model loading and is hardware dependent.")
    print("\n## Provenance, training configuration and hardware\n\n```json")
    print(json.dumps(details, indent=2, sort_keys=True))
    print("```\n\n" + ("The full run uses the reviewed 200/40 prompt split before filtering. " if full else
          "The 8/4 smoke run tests the pipeline. The 200/40 experiment remains separate. ")
          + "The twenty-task pilot cannot establish general improvement. GPU snapshots and accounting "
          "show available observations only; missing utilization measurements cannot be inferred.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    preflight = command.add_parser("preflight")
    for name in ("original", "merged"):
        preflight.add_argument(f"--{name}", type=Path, required=True)
    sample = command.add_parser("samples")
    sample.add_argument("--out-dir", type=Path, required=True)
    summary = command.add_parser("report")
    verify = command.add_parser("verify-pair")
    metrics = command.add_parser("generation-metrics")
    benchmark = command.add_parser("benchmark")
    for name in ("manifest", "dataset", "out"):
        benchmark.add_argument(f"--{name}", type=Path, required=True)
    benchmark.add_argument("--approved-source-sha256", required=True)
    diff = command.add_parser("compare-benchmarks")
    for name in ("manifest", "archived", "publisher"):
        diff.add_argument(f"--{name}", type=Path, required=True)
    for name in ("archived-sha256", "publisher-sha256"):
        diff.add_argument(f"--{name}", required=True)
    for name in ("baseline-results", "distilled-results", "scoring-evidence", "teacher-audit",
                 "student-audit", "accounting", "inference-evidence", "benchmark"):
        summary.add_argument(f"--{name}", type=Path, required=True)
    summary.add_argument("--gpu-snapshot", type=Path)
    summary.add_argument("--scoring-execution", type=Path)
    summary.add_argument("--teacher-revision", required=True)
    summary.add_argument("--full", action="store_true")
    for child in (verify, summary):
        child.add_argument("--paired-dir", type=Path, required=True)
    for child in (preflight, sample, summary, verify, metrics):
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--baseline-raw", type=Path, required=True)
        if child is not preflight:
            child.add_argument("--distilled-raw", type=Path, required=True)
            child.add_argument("--distilled-job", required=True)
    args = parser.parse_args()
    if args.mode == "compare-benchmarks":
        difference = compare_benchmarks(args.manifest, args.archived, args.publisher,
                                        args.archived_sha256, args.publisher_sha256)
        print(json.dumps(difference, indent=2, sort_keys=True))
        return 0 if difference["same_decoded_records"] else 1
    if args.mode == "benchmark":
        data = benchmark_subset(args.manifest, args.dataset, args.approved_source_sha256)
        if args.out.exists():
            if args.out.read_bytes() != data:
                raise ValueError("Existing benchmark subset differs; refusing to overwrite it")
        else:
            with args.out.open("xb") as handle:
                handle.write(data)
        print(json.dumps({"source_sha256": args.approved_source_sha256, "subset_sha256": sha256(data),
                          "evalplus_md5": hashlib.md5(data, usedforsecurity=False).hexdigest()}))
        return
    tasks, baseline, cap, baseline_job = verified_raw(args.manifest, args.baseline_raw, BASELINE_RAW_SHA256)
    if args.mode == "preflight":
        check_checkpoint(args.merged)
        check_tokenizers(tasks, args.original, args.merged)
        print(cap)
        return
    _, distilled, _, distilled_job = verified_raw(args.manifest, args.distilled_raw, cap=cap,
                                                  job_id=args.distilled_job)
    if args.mode == "generation-metrics":
        completed(distilled_job)
        result = {"baseline_job": baseline_job, "distilled_job": distilled_job, "correctness": "NOT MEASURED"}
        for arm, rows in (("baseline", baseline), ("distilled", distilled)):
            malformed = []
            for line in samples_bytes(tasks, rows).split(b"\n"):
                if not line:
                    continue
                sample = json.loads(line)
                try:
                    if not ast.parse(sample["solution"]).body:
                        malformed.append(sample["task_id"])
                except (SyntaxError, ValueError):
                    malformed.append(sample["task_id"])
            result[arm] = {"rows": len(rows), "eos": sum(r["eos_observed"] for r in rows.values()),
                           "cap_hits": sum(r["token_cap_reached"] for r in rows.values()),
                           "finish_reasons": dict(Counter(
                               "eos" if r["eos_observed"] else "length" if r["token_cap_reached"]
                               else "unexpected_stop" for r in rows.values())),
                           "empty_or_invalid_python_ids": malformed,
                           "mean_output_characters": statistics.mean(len(r["generated_text"]) for r in rows.values()),
                           "mean_generated_tokens": statistics.mean(r["generated_token_count_including_eos"] for r in rows.values()),
                           "mean_generation_seconds": statistics.mean(r["generation_seconds"] for r in rows.values())}
        print(json.dumps(result, indent=2))
    elif args.mode == "verify-pair":
        completed(distilled_job)
        record = pair_record(args, tasks, baseline, distilled, cap, (baseline_job, distilled_job))
        print(json.dumps({**record, "slurm": {"job_id": distilled_job, "state": "COMPLETED",
                                             "exit_code": "0:0"}}, indent=2))
    elif args.mode == "samples":
        args.out_dir.mkdir(exist_ok=False)
        for name, records in (("baseline", baseline), ("distilled", distilled)):
            (args.out_dir / f"{name}.jsonl").write_bytes(samples_bytes(tasks, records))
    else:
        report(args, tasks, baseline, distilled, cap, (baseline_job, distilled_job))


if __name__ == "__main__":
    raise SystemExit(main())
