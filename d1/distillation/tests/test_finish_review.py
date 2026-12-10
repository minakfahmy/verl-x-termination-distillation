from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finish"))
from review_batches import FIELDS, V3_SHA, audit, batch_scope, digest, expand


class BatchApprovalTests(unittest.TestCase):
    def test_checked_v3_preserves_split_and_requires_new_approval(self):
        packet, rows, groups, template = audit("v3")
        self.assertEqual(digest(packet), V3_SHA)
        self.assertEqual(len(groups), 21)
        self.assertEqual(sum(row["split"] == "train" for row in rows), 200)
        self.assertEqual(sum(row["split"] == "validation" for row in rows), 40)
        self.assertTrue(all(row["decision"] == "PENDING" for row in rows))
        names = {row["name"] for row in rows}
        self.assertTrue({"this_and_prev", "split_namespace", "is_child_uri", "prune_empty_node"} <= names)
        self.assertFalse({"pairwise", "to_triplets", "pl"} & names)
        with self.assertRaisesRegex(ValueError, "Explicit signed decision"):
            expand(template, groups, template)

    def test_pending_wrong_scope_and_explicit_attestation(self):
        evidence = {"task_id": "synthetic", "decision": "PENDING", **dict.fromkeys(FIELDS, "cached evidence")}
        groups = {"test": [evidence]}
        scope = batch_scope(groups["test"])
        batch = {"batch": "test", "scope_sha256": scope, "decision": "PENDING"}
        template = {"review_packet_sha256": "fixture", "batches": [batch]}
        record = {**template, "reviewer": "synthetic reviewer", "approval_reference": "test only"}
        with self.assertRaisesRegex(ValueError, "Explicit signed decision"):
            expand(template, groups, record)
        used = {**batch, "decision": "APPROVED", **dict.fromkeys(FIELDS, "synthetic decision")}
        with self.assertRaisesRegex(ValueError, "Explicit signed decision"):
            expand(template, groups, {**record, "batches": [{**used, "scope_sha256": "wrong"}]})
        result = expand(template, groups, {**record, "batches": [used]})
        self.assertEqual(result["rows"][0]["decision"], "APPROVED")
        self.assertIn(scope, result["rows"][0]["file_license_evidence"])
        self.assertEqual(evidence["decision"], "PENDING")
