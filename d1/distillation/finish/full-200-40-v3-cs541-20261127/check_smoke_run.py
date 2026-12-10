"""Audit completed Turing smoke runs without a GPU or ML imports."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from prepare_data import PILOT_MANIFEST_SHA256, index_records, inspect_inputs, sha256

# An audit-v4 copy keeps its newer prepare_data beside this checker. Only
# resolve other shared modules from the parent project if they are absent here.
if (Path(__file__).resolve().parent.parent / "smoke_manifest.py").is_file():
    sys.path.append(str(Path(__file__).resolve().parent.parent))
from smoke_manifest import manifest_bytes


def read_json(path):
    return json.loads(path.read_bytes())


def prepared_rows_hash(rows):
    return sha256(json.dumps(list(rows), ensure_ascii=False, sort_keys=True).encode("utf-8"))


def completed(job_id):
    if not re.fullmatch(r"[1-9][0-9]*", job_id):
        raise ValueError(f"Expected a plain Slurm job ID, got {job_id!r}")
    output = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", job_id, "-o", "JobIDRaw,State,ExitCode"],
        text=True,
    )
    states = [row.split("|")[1:] for row in output.splitlines() if row.split("|")[0] == job_id]
    if states != [["COMPLETED", "0:0"]]:
        raise ValueError(f"Job {job_id} must be COMPLETED with exit code 0:0, found {states}")


def generation_counts(records, job_id, *, require_termination=False):
    counts = Counter(rows=len(records), successful=0, generation_errors=0, eos=0, cap_hits=0)
    total_tokens = 0
    for tid, row in records.items():
        if (row.get("slurm_job_id") != job_id or row.get("decoding") != "greedy"
                or row.get("model_parameter_dtype") != "torch.bfloat16"
                or row.get("max_new_tokens") != 512):
            raise ValueError(f"{tid}: unexpected job ID or generation policy")
        if require_termination and ("finish_reason" not in row or "generation_settings" not in row):
            raise ValueError(f"{tid}: full teacher record lacks termination evidence")
        if row.get("status") == "generation_error":
            counts["generation_errors"] += 1
            continue
        ids = row.get("generated_token_ids")
        if (row.get("status") != "success" or not isinstance(row.get("generated_text"), str)
                or not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids)
                or len(ids) != row.get("generated_token_count_including_eos") or len(ids) > 512
                or type(row.get("eos_observed")) is not bool
                or row.get("token_cap_reached") is not (len(ids) == 512)):
            raise ValueError(f"{tid}: invalid raw generation record")
        counts["successful"] += 1
        counts["eos"] += row["eos_observed"]
        counts["cap_hits"] += row["token_cap_reached"]
        if require_termination:
            counts["finish_" + row["finish_reason"]] += 1
            counts["assistant_end"] += row["assistant_end_observed"]
            total_tokens += len(ids)
    if require_termination and counts["successful"]:
        return {**counts, "mean_generated_tokens": total_tokens / counts["successful"]}
    return dict(counts)


def check_teacher(args):
    review = args.review.read_bytes()
    if sha256(review) != args.review_sha256:
        raise ValueError("Review does not match the approved hash")
    full = getattr(args, "full_manifests", None)
    if full:
        from refill_full_dataset import approved_manifests
        expected = approved_manifests(review, read_json(args.full_approval))
        for split, data in expected.items():
            if (full / f"{split}.jsonl").read_bytes() != data:
                raise ValueError(f"{split}: transferred manifest differs from approved selection")
    else:
        expected = manifest_bytes(review, args.pilot.read_bytes())
    inputs = SimpleNamespace(evaluation_manifest=args.pilot)
    report = {"review_sha256": args.review_sha256, "teacher_checkpoint": str(args.teacher_dir.resolve())}
    policies = []
    if args.train_job == args.validation_job:
        raise ValueError("The splits require separate teacher jobs")
    for split, jid in (("train", args.train_job), ("validation", args.validation_job)):
        completed(jid)
        run = args.runs_dir / f"teacher-{jid}"
        manifest = run / "manifest.jsonl"
        raw = run / "raw_outputs.jsonl"
        if manifest.read_bytes() != expected[split]:
            raise ValueError(f"{split}: archived manifest differs from approved review")
        if Path((run / "teacher-path.txt").read_text().strip()) != args.teacher_dir.resolve():
            raise ValueError(f"{split}: archived teacher path differs from requested checkpoint")
        records = index_records(raw)
        report[split] = {"job_id": jid, **generation_counts(records, jid, require_termination=bool(full))}
        if full:
            for row in records.values():
                if row["model_dir"] != report["teacher_checkpoint"]:
                    raise ValueError(f"{row['task_id']}: unexpected teacher checkpoint")
                policies.append((row["chat_template_sha256"], row["generation_settings"]))
        setattr(inputs, f"{split}_manifest", manifest)
        setattr(inputs, f"{split}_raw", raw)
    prepared, provenance = inspect_inputs(inputs, require_usable=False)
    if policies:
        if any(policy != policies[0] for policy in policies):
            raise ValueError("Teacher inference settings differ across records")
        report["chat_template_sha256"], report["generation_settings"] = policies[0]
    for split in expected:
        info = provenance[split]
        report[split].update(info, filtered=dict(Counter(info["rejected"].values())),
                             prepared_rows_sha256=prepared_rows_hash(prepared[split]))
    return report


def tensor_keys(path):
    """Check safetensors headers and file bounds without reading tensor payloads."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000 or size >= path.stat().st_size - 8:
            raise ValueError(f"{path}: invalid safetensors header size")
        header = json.loads(stream.read(size))
    tensors = {name: item for name, item in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError(f"{path}: no tensors")
    end = 0
    for start, stop in sorted(item["data_offsets"] for item in tensors.values()):
        if start != end or stop < start:
            raise ValueError(f"{path}: invalid tensor offsets")
        end = stop
    if path.stat().st_size != 8 + size + end:
        raise ValueError(f"{path}: safetensors payload size mismatch")
    return set(tensors)


def check_student(args):
    completed(args.job)
    run = args.runs_dir / f"student-{args.job}"
    metrics = read_json(run / "metrics.json")
    provenance = read_json(args.data_dir / "provenance.json")
    audited = read_json(args.teacher_audit)
    if (metrics["slurm_job_id"] != args.job or Path(metrics["student_checkpoint"]) != args.student_dir.resolve()
            or metrics["data_provenance"] != provenance or metrics["config"] != read_json(args.config)
            or provenance["evaluation"]["manifest_sha256"] != PILOT_MANIFEST_SHA256):
        raise ValueError("Student checkpoint, configuration or data provenance mismatch")
    for split in ("train", "validation"):
        info = provenance[split]
        if any(info[key] != audited[split][key] for key in ("manifest_sha256", "raw_sha256", "accepted", "rejected")):
            raise ValueError(f"{split}: prepared data differs from teacher audit")
        path = args.data_dir / f"{split}.jsonl"
        digest = sha256(path.read_bytes())
        if digest != metrics["data_sha256"][split] or digest != info["prepared_sha256"]:
            raise ValueError(f"{split}: prepared input hash mismatch")
        records = index_records(path)
        if prepared_rows_hash(records.values()) != audited[split]["prepared_rows_sha256"]:
            raise ValueError(f"{split}: prepared examples differ from audited teacher completions")
        ids = records.keys()
        skipped = metrics["overlength_ids"][split]
        if (len(ids) != info["accepted"] or not set(skipped) <= ids or len(set(skipped)) != len(skipped)
                or not 0 < metrics["examples"][split] == len(ids) - len(skipped)):
            raise ValueError(f"{split}: invalid example accounting")
    history = metrics["history"]
    if len(history) != metrics["config"]["epochs"] or any(
        row["epoch"] != number or any(type(row[key]) not in (int, float) or not math.isfinite(row[key])
                                      for key in ("train_ce", "validation_ce"))
        for number, row in enumerate(history, 1)
    ):
        raise ValueError("Missing epoch metrics or nonfinite train/validation loss")
    adapter = run / "adapter"
    config = read_json(adapter / "adapter_config.json")
    if config["peft_type"] != "LORA" or config["r"] != metrics["config"]["lora_rank"]:
        raise ValueError("Unexpected adapter type or rank")
    if not any("lora_A" in name for name in tensor_keys(adapter / "adapter_model.safetensors")):
        raise ValueError("Missing LoRA tensors")
    merged = run / "merged"
    if read_json(merged / "config.json")["model_type"] != "qwen2":
        raise ValueError("Unexpected merged model type")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not read_json(merged / name):
            raise ValueError(f"Empty merged tokenizer file {name}")
    index = merged / "model.safetensors.index.json"
    if index.exists():
        shards = {}
        for key, name in read_json(index)["weight_map"].items():
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Invalid merged shard filename")
            shards.setdefault(name, set()).add(key)
        merged_ok = bool(shards) and all(tensor_keys(merged / name) == keys for name, keys in shards.items())
    else:
        merged_ok = bool(tensor_keys(merged / "model.safetensors"))
    if not merged_ok:
        raise ValueError("Merged model shard index mismatch")
    return {"job_id": args.job, "history": history, "examples": metrics["examples"],
            "config": metrics["config"], "student_checkpoint": metrics["student_checkpoint"],
            "data_sha256": metrics["data_sha256"], "pilot_sha256": PILOT_MANIFEST_SHA256,
            "hardware": {key: metrics.get(key) for key in ("gpu", "peak_allocated_bytes", "peak_reserved_bytes")},
            "versions": metrics.get("versions"),
            "adapter": str(adapter), "merged": str(merged), "provenance": str(run / "metrics.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    teacher = commands.add_parser("teacher")
    for name in ("review", "pilot", "teacher-dir"):
        teacher.add_argument(f"--{name}", type=Path, required=True)
    for name in ("review-sha256", "train-job", "validation-job"):
        teacher.add_argument(f"--{name}", required=True)
    teacher.add_argument("--full-manifests", type=Path)
    teacher.add_argument("--full-approval", type=Path)
    student = commands.add_parser("student")
    student.add_argument("--job", required=True)
    for name in ("data-dir", "student-dir", "teacher-audit", "config"):
        student.add_argument(f"--{name}", type=Path, required=True)
    for command in (teacher, student):
        command.add_argument("--runs-dir", type=Path, default=Path("distillation/runs"))
    args = parser.parse_args()
    if args.mode == "student":
        print(json.dumps(check_student(args), indent=2))
        return 0
    if bool(args.full_manifests) != bool(args.full_approval):
        parser.error("Full teacher auditing requires both the manifest directory and the genuine approval record")
    report = check_teacher(args)
    print(json.dumps(report, indent=2))
    usable = all(report[split]["accepted"] and not report[split]["generation_errors"]
                 for split in ("train", "validation"))
    return 0 if usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
