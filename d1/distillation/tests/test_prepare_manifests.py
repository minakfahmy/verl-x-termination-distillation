import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_manifests as manifests


def item(name, description, repo="org/train"):
    return {"task_id": name, "name": name, "description": description, "repo": repo,
            "prompt": f"Implement {name}: {description}", "solution_ast_sha256": name}


class ManifestTests(unittest.TestCase):
    def test_excludes_pilot_name_and_paraphrase_and_separates_splits(self):
        pilot = {"pilot": {"prompt": (
            '"""\nWrite a Python function to return the middle element of an ordered numeric list.\n'
            'assert find_Median(([1234, 5678, 9012])) == 5678\n"""'
        )}}
        train = item("convert", "Translate the hexadecimal representation into an integer.")
        shared_repo = item("other", "Merge inputs by pairing entries using their original positions.", "ORG/TRAIN")
        shared_solution = item("parse", "Break a dotted version into independent integer components.", "org/valid")
        shared_solution["solution_ast_sha256"] = train["solution_ast_sha256"]
        valid = item("trim", "Remove empty fields at the boundary of a delimited record.", "org/valid")
        groups = {
            "train": [dict(item("unrelated", "Different problem."), task_id="pilot"),
                      item("find_median", "An otherwise unrelated description."),
                      item("different", "Return the central element of an ordered numeric list!"),
                      item("excluded", "Serialize each field into a record with quoting."), train],
            "validation": [shared_repo, shared_solution, valid],
        }
        with patch.object(manifests, "COUNTS", {"train": 1, "validation": 1}):
            result = manifests.select(groups, pilot, ["excluded"])
            self.assertEqual(result, {"train": [train], "validation": [valid]})
            groups["validation"].remove(valid)
            with self.assertRaisesRegex(ValueError, "validation: found 0"):
                manifests.select(groups, pilot, ["excluded"])

    def test_entry_point_from_assertions_and_definition_fallback(self):
        prompt = '\n  assert solve([1, 2]) == 3\n  assert solve([4]) == 4'
        self.assertEqual(manifests.pilot_entry_point("Mbpp/1", prompt), "solve")
        self.assertEqual(manifests.pilot_entry_point("Mbpp/2", "def solve(value):"), "solve")

    def test_entry_point_missing_or_ambiguous_fails_with_task_id(self):
        for prompt, detail in (
            ('Write about the expression "assert solve(x)".', "none found"),
            ('assert first(1) == 1\nassert second(2) == 2', "ambiguous names first, second"),
        ):
            with self.subTest(detail=detail):
                with self.assertRaisesRegex(ValueError, f"Mbpp/42: cannot extract evaluation entry point \\({detail}"):
                    manifests.select({}, {"Mbpp/42": {"prompt": prompt}}, [])

    def test_duplicate_normalization_and_embedded_description(self):
        words = manifests.words
        self.assertEqual(words("Some_Function！"), words("some function"))
        self.assertTrue(manifests.near_duplicate(
            words("Return the middle element of an ordered numeric list"),
            words("Implement Python def middle values. Return the middle element of an ordered numeric list.")))
        self.assertFalse(manifests.near_duplicate(words("sign an invoice"), words("rotate a square matrix")))

    def test_review_then_export_from_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "python.zip"
            with ZipFile(archive, "w") as source:
                for split, repo, name, doc, body in (
                    ("train", "org/train", "convert", "Translate the hexadecimal representation from this input text into one integer for the caller.", "return int(text, 16)"),
                    ("valid", "org/valid", "trim", "Remove surrounding whitespace characters from the supplied string before returning the resulting clean text.", "return text.strip()"),
                ):
                    row = {"repo": repo, "language": "python", "func_name": name,
                           "url": f"https://github.com/{repo}/blob/revision/sample.py#L1",
                           "code": f'def {name}(text):\n    """{doc}"""\n    {body}'}
                    source.writestr(f"python/final/jsonl/{split}/example.jsonl.gz",
                                    gzip.compress(manifests.encode(row)))
            pilot = root / "pilot.jsonl"
            pilot.write_bytes(b"".join(manifests.encode({"task_id": f"pilot-{number}",
                              "prompt": f"Evaluate a matrix multiplication operation {number}.\n"
                                        f"assert matrix_{number}(1) == 1"})
                              for number in range(20)))
            licenses = root / "licenses.json"
            licenses.write_bytes(manifests.encode({"org/train": "MIT evidence", "org/valid": "MIT evidence"}))
            review = root / "review.json"
            output = root / "out"
            args = ["prepare_manifests.py", "--archive", str(archive), "--archive-sha256",
                    manifests.sha256(archive.read_bytes()), "--evaluation-manifest", str(pilot),
                    "--licenses", str(licenses)]
            with patch.object(manifests, "COUNTS", {"train": 1, "validation": 1}):
                with patch.object(sys, "argv", args + ["--review-plan", str(review)]):
                    with self.assertRaisesRegex(ValueError, "original 20-task"):
                        manifests.main()
                    with patch.object(manifests, "PILOT_MANIFEST_SHA256", manifests.sha256(pilot.read_bytes())):
                        manifests.main()
                self.assertFalse(output.exists())
                plan = json.loads(review.read_bytes())
                with self.assertRaisesRegex(ValueError, "Approval must match"):
                    manifests.export(output, plan, "wrong")
                self.assertFalse(output.exists())
                approved = manifests.sha256(review.read_bytes())
                with patch.object(sys, "argv", args + ["--out-dir", str(output),
                                                        "--approved-plan-sha256", approved]):
                    with patch.object(manifests, "PILOT_MANIFEST_SHA256", manifests.sha256(pilot.read_bytes())):
                        manifests.main()
            self.assertEqual(len(plan["evaluation_task_ids"]), 20)
            seen = set()
            for split in ("train", "validation"):
                records = manifests.index_records(output / f"{split}.jsonl")
                self.assertEqual(len(records), 1)
                task_id, record = next(iter(records.items()))
                self.assertEqual(set(record), {"task_id", "prompt"})
                self.assertNotIn(task_id, seen)
                seen.add(task_id)
                self.assertIn("Return only Python code.", record["prompt"])
                self.assertNotIn("return text.strip()", record["prompt"])
                self.assertNotIn("return int(text, 16)", record["prompt"])
                self.assertEqual((output / f"{split}.jsonl").read_bytes(),
                                 manifests.manifest_bytes(plan["splits"][split]))


if __name__ == "__main__":
    unittest.main()
