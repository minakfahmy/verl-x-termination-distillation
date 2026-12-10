import json
import contextlib
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DISTILLATION = ROOT / "distillation"
sys.path.insert(0, str(DISTILLATION))
import compare_smoke as compare


class InferenceTests(unittest.TestCase):
    def test_isolated_checker_prefers_colocated_prepare_data(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            isolated = parent / "audit-v4"
            isolated.mkdir()
            for name in ("check_smoke_run.py", "prepare_data.py"):
                shutil.copyfile(DISTILLATION / name, isolated / name)
            shutil.copyfile(DISTILLATION / "smoke_manifest.py", parent / "smoke_manifest.py")
            (parent / "prepare_data.py").write_text("raise RuntimeError('legacy prepare_data loaded')")
            result = subprocess.run([sys.executable, "-B", str(isolated / "check_smoke_run.py"),
                                     "teacher", "--help"], capture_output=True, text=True, check=True)
            self.assertIn("--validation-job", result.stdout)

    def test_frozen_raw_rejects_cap_mismatch_and_stages_solution_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = ROOT / "baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl"
            tasks = compare.index_records(pilot)
            digest = compare.sha256(pilot.read_bytes())
            rows = [dict(task_id=tid, manifest_sha256=digest,
                         prompt_sha256=compare.sha256(row["prompt"].encode()), slurm_job_id="123",
                         max_new_tokens=256, model_parameter_dtype="torch.bfloat16", decoding="greedy",
                         status="success", generated_text="```python\nraise RuntimeError()\n```",
                         generated_token_ids=[1], generated_token_count_including_eos=1,
                         eos_observed=True, token_cap_reached=False, generation_seconds=0.5)
                    for tid, row in tasks.items()]
            path = root / "raw.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            parsed, raw, cap, job = compare.verified_raw(pilot, path, cap=256, job_id="123")
            self.assertEqual((cap, job), (256, "123"))
            self.assertEqual(json.loads(compare.samples_bytes(parsed, raw).splitlines()[0])["solution"],
                             "raise RuntimeError()")
            with self.assertRaisesRegex(ValueError, "cap or job"):
                compare.verified_raw(pilot, path, cap=512)

    def test_scoring_requires_bound_results_and_complete_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "results.json"
            result.write_text(json.dumps({"hash": "test-md5", "eval": {
                "t": {"nfiles": 1, "base": [["success", []]], "plus": [["timed out", []]]}}}))
            evidence = {"dataset_evalplus_md5": "test-md5",
                        "arms": {"baseline": {"samples_sha256": compare.sha256(b"sample"),
                                              "results_sha256": compare.sha256(result.read_bytes()),
                                              "infrastructure_errors": 0}}}
            self.assertEqual(compare.scores(evidence, "baseline", result, b"sample", {"t": {}}),
                             {"t": ("success", "timed out")})
            with self.assertRaisesRegex(ValueError, "approved samples"):
                compare.scores(evidence, "baseline", result, b"tampered", {"t": {}})
            with self.assertRaisesRegex(ValueError, "does not cover"):
                compare.scores(evidence, "baseline", result, b"sample", {"t": {}, "missing": {}})

    def test_benchmark_subset_requires_exact_entry_points_and_hash(self):
        pilot = ROOT / "baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl"
        tasks = compare.index_records(pilot)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            import re
            records = [dict(task_id=tid, entry_point=re.search(r"assert\s+(\w+)\(", row["prompt"])[1],
                            base_input=[[1]], plus_input=[[2]], prompt="test",
                            canonical_solution="test", atol=0) for tid, row in tasks.items()]
            source.write_text("\n".join(map(json.dumps, records)))
            digest = compare.sha256(source.read_bytes())
            self.assertEqual(len(compare.benchmark_subset(pilot, source, digest).splitlines()), 20)
            sorted_file = source.with_name("sorted.jsonl")
            sorted_file.write_bytes(b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in records))
            def difference():
                return compare.compare_benchmarks(pilot, sorted_file, source,
                                                  compare.sha256(sorted_file.read_bytes()), digest)
            self.assertTrue(difference()["same_decoded_records"])
            self.assertFalse(difference()["same_bytes"])
            records[0]["base_input"] = [[1.0]]
            sorted_file.write_bytes(b"".join(json.dumps(row, sort_keys=True).encode() + b"\n" for row in records))
            self.assertEqual(difference()["different_fields"], {records[0]["task_id"]: ["base_input"]})
            with self.assertRaisesRegex(ValueError, "benchmark hash"):
                compare.benchmark_subset(pilot, source, "wrong")
            records[0]["entry_point"] = "wrong"
            source.write_text("\n".join(map(json.dumps, records)))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                compare.benchmark_subset(pilot, source, compare.sha256(source.read_bytes()))

    def test_report_accepts_direct_slurm_run_and_prints_paired_delta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(**{name: root / name for name in (
                "manifest", "baseline_raw", "distilled_raw", "baseline_results", "distilled_results",
                "scoring_evidence", "student_audit", "teacher_audit", "accounting", "benchmark",
                    "inference_evidence")}, gpu_snapshot=None, scoring_execution=None,
                    paired_dir=root, teacher_revision="a"*40)
            tasks = {f"Mbpp/{i}": {} for i in range(20)}
            base, new = [{tid: {"generated_text": text, "generation_seconds": 1,
                               "generated_token_count_including_eos": 1,
                               "eos_observed": True, "token_cap_reached": False}
                          for tid in tasks} for text in ("base", "new")]
            for path in (args.manifest, args.baseline_raw, args.distilled_raw, args.accounting):
                path.write_text("synthetic")
            args.benchmark.write_text("\n".join(json.dumps({"task_id": tid}) for tid in tasks))
            dataset = args.benchmark.read_bytes()
            md5 = hashlib.md5(dataset, usedforsecurity=False).hexdigest()
            evidence = dict(approval_reference="synthetic", scoring_owner="test", image_digest="sha256:"+"a"*64,
                            dataset_sha256=compare.sha256(dataset), dataset_evalplus_md5=md5,
                            manifest_sha256=compare.PILOT_MANIFEST_SHA256, harness_revision="v0.2.0", arms={})
            for arm, records, output in (("baseline", base, args.baseline_results),
                                         ("distilled", new, args.distilled_results)):
                samples = compare.samples_bytes(tasks, records)
                (root / f"{arm}.jsonl").write_bytes(samples)
                results = {tid: {"nfiles": 1, "base": [["success", []]], "plus":
                                 [["success" if arm == "distilled" else "failed", []]]} for tid in tasks}
                output.write_text(json.dumps({"hash": md5, "eval": results}))
                evidence["arms"][arm] = dict(samples_sha256=compare.sha256(samples),
                                             results_sha256=compare.sha256(output.read_bytes()),
                                             infrastructure_errors=0)
            args.scoring_evidence.write_text(json.dumps(evidence))
            args.student_audit.write_text(json.dumps({"pilot_sha256": compare.PILOT_MANIFEST_SHA256}))
            args.teacher_audit.write_text("{}")
            pair = compare.pair_record(args, tasks, base, new, 256, ("123", "124"))
            pair["slurm"] = dict(job_id="124", state="COMPLETED", exit_code="0:0")
            args.inference_evidence.write_text(json.dumps(pair))
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                compare.report(args, tasks, base, new, 256, ("123", "124"))
            self.assertIn("+100 pp", stdout.getvalue())
            self.assertIn("| Mbpp/0 | success | failed | success | success |", stdout.getvalue())
            self.assertFalse((root / "execution-job-id").exists())
