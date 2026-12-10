import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "distillation"))
import check_smoke_run as audit


class SmokeAuditTests(unittest.TestCase):
    def test_sacct_requires_successful_parent_job(self):
        with patch.object(audit.subprocess, "check_output", return_value="123|COMPLETED|0:0\n"):
            audit.completed("123")
        with patch.object(audit.subprocess, "check_output", return_value="123|FAILED|1:0\n"):
            with self.assertRaisesRegex(ValueError, "must be COMPLETED"):
                audit.completed("123")

    def test_teacher_audit_matches_v4_and_join_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review = ROOT / "distillation/smoke-subset-review-v4.md"
            pilot = ROOT / "baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl"
            expected = audit.manifest_bytes(review.read_bytes(), pilot.read_bytes())
            args = SimpleNamespace(review=review, pilot=pilot, teacher_dir=root,
                                   review_sha256=audit.sha256(review.read_bytes()),
                                   train_job="123", validation_job="124", runs_dir=root)
            for split, jid in (("train", "123"), ("validation", "124")):
                run = root / f"teacher-{jid}"
                run.mkdir()
                (run / "manifest.jsonl").write_bytes(expected[split])
                (run / "teacher-path.txt").write_text(str(root.resolve()))
                outputs = []
                for i, line in enumerate(expected[split].splitlines()):
                    row = json.loads(line)
                    capped = i == 0
                    outputs.append({
                        "task_id": row["task_id"], "slurm_job_id": jid, "decoding": "greedy",
                        "model_parameter_dtype": "torch.bfloat16", "max_new_tokens": 512,
                        "manifest_sha256": audit.sha256(expected[split]),
                        "prompt_sha256": audit.sha256(row["prompt"].encode()),
                        "status": "success", "generated_text": "def f(): return 1",
                        "generated_token_ids": [1] * (512 if capped else 1),
                        "generated_token_count_including_eos": 512 if capped else 1,
                        "eos_observed": not capped, "token_cap_reached": capped,
                    })
                (run / "raw_outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in outputs))
            with patch.object(audit, "completed"):
                report = audit.check_teacher(args)
                self.assertEqual(report["train"]["accepted"], 7)
                self.assertEqual(report["validation"]["accepted"], 3)
                self.assertEqual(report["train"]["filtered"], {"missing_eos_or_token_cap": 1})
                (run / "manifest.jsonl").write_bytes(expected["validation"] + b"\n")
                with self.assertRaisesRegex(ValueError, "differs from approved"):
                    audit.check_teacher(args)

    def test_safetensors_header_checks_payload_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.safetensors"
            header = json.dumps({"lora_A": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            prefix = len(header).to_bytes(8, "little") + header
            path.write_bytes(prefix + b"0000")
            self.assertEqual(audit.tensor_keys(path), {"lora_A"})
            path.write_bytes(prefix + b"000")
            with self.assertRaisesRegex(ValueError, "payload size"):
                audit.tensor_keys(path)

    def test_student_verifies_artifacts_and_rejects_nonfinite_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "student-999"
            merged, adapter = run / "merged", run / "adapter"
            merged.mkdir(parents=True)
            adapter.mkdir()
            config = {"epochs": 1, "lora_rank": 16}
            (root / "config.json").write_text(json.dumps(config))
            (adapter / "adapter_config.json").write_text('{"peft_type":"LORA","r":16}')
            (merged / "config.json").write_text('{"model_type":"qwen2"}')
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (merged / name).write_text('{"dummy":true}')
            for path, key in ((merged / "model.safetensors", "weight"),
                              (adapter / "adapter_model.safetensors", "layer.lora_A.weight")):
                header = json.dumps({key: {"data_offsets": [0, 4]}}).encode()
                path.write_bytes(len(header).to_bytes(8, "little") + header + b"0000")
            provenance = {"evaluation": {"manifest_sha256": audit.PILOT_MANIFEST_SHA256}}
            digests = {}
            for split in ("train", "validation"):
                data = json.dumps({"task_id": split}).encode()
                (root / f"{split}.jsonl").write_bytes(data)
                digests[split] = audit.sha256(data)
                provenance[split] = dict(manifest_sha256="manifest", raw_sha256="raw", accepted=1,
                                         rejected={}, prepared_sha256=digests[split])
            (root / "provenance.json").write_text(json.dumps(provenance))
            audited = {split: {**provenance[split], "prepared_rows_sha256": audit.prepared_rows_hash(
                [{"task_id": split}])} for split in ("train", "validation")}
            (root / "teacher.json").write_text(json.dumps(audited))
            metrics = dict(slurm_job_id="999", student_checkpoint=str(root.resolve()),
                           data_provenance=provenance, config=config, data_sha256=digests,
                           overlength_ids={"train": [], "validation": []}, examples={"train": 1, "validation": 1},
                           history=[{"epoch": 1, "train_ce": 1.0, "validation_ce": 2.0}])
            result = run / "metrics.json"
            result.write_text(json.dumps(metrics))
            args = SimpleNamespace(job="999", runs_dir=root, data_dir=root, student_dir=root,
                                   teacher_audit=root / "teacher.json", config=root / "config.json")
            with patch.object(audit, "completed"):
                self.assertEqual(audit.check_student(args)["examples"], {"train": 1, "validation": 1})
                metrics["history"][0]["validation_ce"] = float("nan")
                result.write_text(json.dumps(metrics))
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    audit.check_student(args)
