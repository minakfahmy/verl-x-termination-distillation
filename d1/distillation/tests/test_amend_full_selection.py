from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amend_full_selection import apply_amendment, archive_tree


class AmendmentTests(unittest.TestCase):
    def test_append_preserves_original_prompt_and_provenance(self):
        row = {"name": "f", "prompt": "def f():\n\nOriginal.", "description": "Original.",
               "task_id": "t", "source_url": "pinned"}
        change = {"name": "f", "clarification": "Return None.", "replace_description": False}
        result = apply_amendment(row, change)
        self.assertEqual(result["prompt"], row["prompt"] + "\n\nClarification: Return None.")
        self.assertEqual(result["source_url"], row["source_url"])
        self.assertEqual(row["description"], "Original.")
        change["replace_description"] = True
        self.assertEqual(apply_amendment(row, change)["prompt"], "def f():\n\nReturn None.")
        with self.assertRaisesRegex(ValueError, "suffix mismatch"):
            apply_amendment({**row, "description": "Wrong description."}, change)

    def test_publisher_archive_requires_matching_source_digest_and_complete_scope(self):
        commit = "a" * 40
        root = f"repo-{commit}/"
        rows = [{"task_id": "t", "source_path": "lib/f.py"}]
        data = b"def f(): pass\n"
        findings = {"t": {"file_evidence": {"source_sha256": sha256(data).hexdigest()}}}

        def archive(*extras):
            stream = BytesIO()
            with ZipFile(stream, "w") as output:
                output.writestr(root + "lib/f.py", data)
                output.writestr(root + "lib/COPYING", "notice")
                for path, content in extras:
                    output.writestr(root + path, content)
            stream.seek(0)
            return stream

        with patch("amend_full_selection.urlopen", return_value=archive()):
            tree, evidence = archive_tree(("owner/repo", commit), rows, findings)
        self.assertIn("lib/COPYING", {node["path"] for node in tree})
        self.assertIn("archive_sha256", evidence)
        with patch("amend_full_selection.urlopen", return_value=archive((".gitattributes", "secret export-ignore"))):
            with self.assertRaisesRegex(ValueError, "export exclusions"):
                archive_tree(("owner/repo", commit), rows, findings)
        findings["t"]["file_evidence"]["source_sha256"] = "wrong"
        with patch("amend_full_selection.urlopen", return_value=archive()):
            with self.assertRaisesRegex(ValueError, "source hash differs"):
                archive_tree(("owner/repo", commit), rows, findings)
