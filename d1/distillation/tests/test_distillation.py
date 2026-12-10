"""Standard-library tests. Model and ML dependencies are unnecessary."""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baseline"))
from evaluate_baseline import termination_metadata
import prepare_data
import train


class PreparationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.evaluation = self.write("pilot", [
            {"task_id": f"pilot-{i}", "prompt": f"Pilot question {i}"} for i in range(20)
        ])
        self.train, self.train_raw = self.pair("train", "train-1", "Training question")
        self.val, self.val_raw = self.pair("validation", "val-1", "Validation question")
        self.output = self.root / "prepared"

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def pair(self, name, task_id, prompt):
        manifest = self.write(name, [{"task_id": task_id, "prompt": prompt}])
        raw = self.write(name + "-raw", [{
            "task_id": task_id,
            "manifest_sha256": prepare_data.sha256(manifest.read_bytes()),
            "prompt_sha256": prepare_data.sha256(prompt.encode()),
            "status": "success",
            "eos_observed": True,
            "token_cap_reached": False,
            "generated_text": "```python\ndef f():\n    return 1\n```",
        }])
        return manifest, raw

    def prepare(self, mock_pilot=True):
        argv = ["prepare_data.py", "--train-manifest", str(self.train),
                "--train-raw", str(self.train_raw), "--validation-manifest", str(self.val),
                "--validation-raw", str(self.val_raw), "--evaluation-manifest",
                str(self.evaluation), "--out-dir", str(self.output)]
        pilot_hash = (prepare_data.sha256(self.evaluation.read_bytes()) if mock_pilot
                      else prepare_data.PILOT_MANIFEST_SHA256)
        with patch.object(sys, "argv", argv), patch.object(prepare_data, "PILOT_MANIFEST_SHA256", pilot_hash):
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_data.main()

    def test_prepares_data_and_records_hashes(self):
        self.prepare()
        path = self.output / "train.jsonl"
        self.assertEqual(json.loads(path.read_text())["completion"], "def f():\n    return 1")
        provenance = json.loads((self.output / "provenance.json").read_text())
        self.assertEqual(provenance["train"]["prepared_sha256"], prepare_data.sha256(path.read_bytes()))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_rejects_wrong_pilot_manifest(self):
        with self.assertRaisesRegex(ValueError, "original 20-task"):
            self.prepare(mock_pilot=False)

    def test_rejects_pilot_id_reuse(self):
        self.train, self.train_raw = self.pair("train", "pilot-0", "Different text")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.prepare()

    def test_rejects_normalized_pilot_prompt_reuse(self):
        self.train, self.train_raw = self.pair("train", "new-id", "  PILOT   question 0 ")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.prepare()

    def test_rejects_generation_provenance_mismatch(self):
        row = json.loads(self.train_raw.read_text())
        row["manifest_sha256"] = "wrong"
        self.write(self.train_raw.name, [row])
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self.prepare()

    def test_rejects_split_with_only_truncated_generations(self):
        row = json.loads(self.train_raw.read_text())
        row["token_cap_reached"] = True
        self.write(self.train_raw.name, [row])
        with self.assertRaisesRegex(ValueError, "no usable"):
            self.prepare()


class TeacherTerminationTests(unittest.TestCase):
    def test_distinguishes_eos_at_cap_from_truncation_and_other_eos(self):
        for ids, reason, assistant_end, rejection in (
            ([1, 2, 99], "eos", True, None),
            ([1, 2, 3], "length", False, "truncated_token_limit"),
            ([1, 98], "eos", False, "wrong_eos_marker"),
            ([1, 2], "unexpected_stop", False, "unexpected_stop"),
        ):
            with self.subTest(ids=ids):
                metadata = termination_metadata(ids, {98, 99}, 99, 3)
                self.assertEqual(metadata["finish_reason"], reason)
                self.assertIs(metadata["assistant_end_observed"], assistant_end)
                row = {
                    "task_id": "test", "prompt": "prompt", "generated_token_ids": ids,
                    "generated_token_count_including_eos": len(ids), "max_new_tokens": 3,
                    "token_cap_reached": len(ids) == 3, "eos_observed": ids[-1] in {98, 99},
                    "generation_settings": {
                        "max_new_tokens": 3, "assistant_end_marker": "<|im_end|>",
                        "assistant_end_token_id": 99, "eos_token_ids": [98, 99],
                    },
                    **metadata,
                }
                self.assertEqual(prepare_data.teacher_stop(row, "prompt"), rejection)
                row["truncated"] = not row["truncated"]
                with self.assertRaisesRegex(ValueError, "inconsistent"):
                    prepare_data.teacher_stop(row, "prompt")

    def test_rejects_wrong_function_and_placeholders_without_running_code(self):
        prompt = "Implement this.\n\ndef expected():\n"
        for source, reason in (
            ("def unrelated(): return 1", "missing_or_duplicate_requested_function"),
            ("def expected(): pass", "placeholder_function"),
            ("def expected(): ...", "placeholder_function"),
            ("def expected(): raise NotImplementedError()", "placeholder_function"),
            ("def expected(): return 1\n'Done!'", "top_level_prose"),
            ("def expected(): return 1", None),
        ):
            with self.subTest(source=source):
                self.assertEqual(prepare_data.solution_rejection(ast.parse(source), prompt), reason)


class FakeTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False):
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5, 99, 6]


class TrainingScaffoldTests(unittest.TestCase):
    def test_masks_prompt_and_keeps_completion_eos(self):
        row = {"task_id": "synthetic", "prompt": "Question", "completion": "Answer"}
        ids, labels, count = train.encode_row(FakeTokenizer(), row)
        self.assertEqual(ids, [1, 2, 3, 4, 5, 99])
        self.assertEqual(labels, [-100, -100, -100, 4, 5, 99])
        self.assertEqual(count, 3)

    def test_requires_approval_before_importing_ml_packages(self):
        argv = ["train.py", "--config", "unused", "--data-dir", "unused",
                "--student-dir", "unused", "--out-dir", "unused"]
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, "argv", argv):
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                train.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("approved Slurm allocation", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
