import gzip
import io
import json
from pathlib import Path
import pickle
import sys
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_licenses as audit


class LicenseAuditTests(unittest.TestCase):
    def test_reads_primitive_license_index_with_shared_values(self):
        documents = [("LICENSE", "Example text"), ("COPYING", "Example text")]
        index = {"org/one": documents, "org/two": documents}
        result, opcodes = audit.read_license_index(io.BytesIO(pickle.dumps(index, protocol=3)))
        self.assertEqual(result, index)
        self.assertGreater(opcodes["BINGET"], 0)

    def test_rejects_global_and_extra_bytes(self):
        with self.assertRaisesRegex(ValueError, "opcode GLOBAL"):
            audit.read_license_index(io.BytesIO(pickle.dumps(int, protocol=3)))
        with self.assertRaisesRegex(ValueError, "Trailing data"):
            audit.read_license_index(io.BytesIO(pickle.dumps({}, protocol=3) + b"x"))

    def test_reports_counts_revisions_and_unverified_mit_leads(self):
        archive_bytes = io.BytesIO()
        commit = "a" * 40
        mit = "\n".join(audit.MIT_CLAUSES)

        def row(repo, sha=commit):
            return {"repo": repo, "language": "python", "sha": sha,
                    "url": f"https://github.com/{repo}/blob/{commit}/example.py#L1"}

        with ZipFile(archive_bytes, "w") as archive:
            index = {"org/mixed": [("org/mixed/LICENSE-MIT", mit), ("org/mixed/COPYING", "Other terms")],
                     "org/plain": [("LICENSE", mit)],
                     "org/nonmit": [("LICENSE", "Title only: MIT License")]}
            archive.writestr("python_licenses.pkl", pickle.dumps(index, protocol=3))
            for split, rows in {
                "train": [row("org/mixed"), row("org/mixed"), row("org/nonmit")],
                "valid": [row("org/plain", "b" * 40), row("org/unknown")],
                "test": [row("org/heldout")],
            }.items():
                data = "".join(json.dumps(record) + "\n" for record in rows)
                archive.writestr(f"python/final/jsonl/{split}/shard.jsonl.gz", gzip.compress(data.encode()))
        with ZipFile(archive_bytes) as archive:
            report = audit.build_report(archive)

        self.assertEqual(report["example_counts"], {"train": 3, "validation": 2})
        rows = {row["repository"]: row for row in report["repositories"]}
        self.assertNotIn("org/heldout", rows)
        self.assertEqual(rows["org/mixed"]["status"], "potential_mit_mixed_documents")
        self.assertEqual(rows["org/mixed"]["counts"], {"train": 2})
        revision = rows["org/mixed"]["revisions"][0]
        self.assertTrue(revision["revision_agrees"])
        self.assertEqual(len(revision["source_url_examples"]), 1)
        self.assertIn(f"https://github.com/org/mixed/blob/{commit}/LICENSE-MIT",
                      revision["license_urls_to_verify"])
        self.assertEqual(rows["org/plain"]["status"], "potential_mit")
        self.assertFalse(rows["org/plain"]["revisions"][0]["revision_agrees"])
        self.assertEqual(rows["org/plain"]["revisions"][0]["license_urls_to_verify"], [])
        self.assertEqual(rows["org/nonmit"]["status"], "no_mit_signal")
        self.assertEqual(rows["org/unknown"]["status"], "no_archived_license_documents")


if __name__ == "__main__":
    unittest.main()
