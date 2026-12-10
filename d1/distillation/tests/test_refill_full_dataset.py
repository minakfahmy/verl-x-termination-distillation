import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_refill_sources as source_audit
import refill_full_dataset as refill
from prepare_full_signoff import notice_comparison, pending_approval


def row(name, split, repo):
    commit = "a" * 40
    url = f"https://github.com/{repo}/blob/{commit}/{name}.py#L2-L5"
    return {"name": name, "split": split, "repo": repo, "commit": commit, "source_url": url,
            "source_path": name + ".py", "description": name, "prompt": f"Implement {name}.",
            "solution_ast_sha256": name, "task_id": "csn-python-v2-" + hashlib.sha256(url.encode()).hexdigest()}


class FullRefillTests(unittest.TestCase):
    def test_notice_comparison_preserves_attribution_changes(self):
        item = row("one", "train", "a/train")
        archived = "MIT License\nCopyright (c) Alice\n"
        item["archive_license_documents"] = [
            {"archive_path": "a/train/LICENSE", "repository_relative_path": "LICENSE",
             "text_sha256": hashlib.sha256(archived.encode()).hexdigest()}]
        notice = {"url": f"https://github.com/a/train/blob/{item['commit']}/LICENSE"}
        index = {"a/train": [("a/train/LICENSE", archived)]}
        formatted = notice_comparison(item, notice, archived.replace("\n", "\r\n").encode(), index)
        self.assertTrue(formatted["whitespace_normalized_equal"])
        changed = notice_comparison(item, notice, archived.replace("Alice", "Bob").encode(), index)
        self.assertFalse(changed["whitespace_normalized_equal"])
        self.assertIn("+Copyright (c) Bob", changed["diff_archive_to_pinned"])
        with self.assertRaisesRegex(ValueError, "catalog hash"):
            notice_comparison(item, notice, archived.encode(), {"a/train": [("a/train/LICENSE", "wrong")]})

    def test_pending_form_binds_exact_bytes_and_blocks_unsigned_export(self):
        rows = [row("one", "train", "a/train"), row("two", "validation", "a/valid")]
        packet = {"status": "REVIEW_ONLY", "hashes": {"pilot": refill.PILOT_MANIFEST_SHA256},
                  "retained": rows, "additional_candidates": [], "blocking_task_ids": []}
        data = json.dumps(packet).encode()
        approval = pending_approval(data, rows)
        self.assertEqual(approval["review_packet_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(approval["rows"][0]["prompt_sha256"], hashlib.sha256(rows[0]["prompt"].encode()).hexdigest())
        self.assertTrue(all(r["decision"] == "PENDING" for r in approval["rows"]))
        with self.assertRaisesRegex(ValueError, "reviewer, reference"):
            refill.approved_manifests(data, approval)
        approval.update(reviewer="Synthetic reviewer", approval_reference="test-only")
        for item in approval["rows"]:
            item.update(decision="APPROVED", file_license_evidence="synthetic MIT",
                        prompt_quality_evidence="synthetic contract", semantic_overlap_evidence="synthetic screen")
        with patch.object(refill, "COUNTS", {"train": 1, "validation": 1}):
            self.assertEqual(set(refill.approved_manifests(data, approval)), {"train", "validation"})
            packet["blocking_task_ids"] = [rows[0]["task_id"]]
            blocked = json.dumps(packet).encode()
            approval["review_packet_sha256"] = hashlib.sha256(blocked).hexdigest()
            with self.assertRaisesRegex(ValueError, "blocking tasks"):
                refill.approved_manifests(blocked, approval)

    def test_source_and_split_validation(self):
        train = row("one", "train", "a/train")
        validation = row("two", "validation", "a/train")
        self.assertEqual(refill.pinned_source(train), "one.py")
        with self.assertRaisesRegex(ValueError, "archive path"):
            refill.pinned_source({**train, "source_path": "other.py"})
        selection = refill.Selection()
        selection.add(train)
        self.assertEqual(selection.conflict(validation), "cross_split_repository")
        self.assertEqual(selection.conflict(train), "duplicate_id_or_name")

    def test_export_checks_exact_reviews_and_manifest_schema(self):
        rows = [row("one", "train", "a/train"), row("two", "validation", "a/valid")]
        packet = json.dumps({"status": "REVIEW_ONLY", "hashes": {"pilot": refill.PILOT_MANIFEST_SHA256},
                             "retained": rows, "additional_candidates": []}).encode()
        approvals = {"approval_reference": "synthetic", "reviewer": "test",
                     "review_packet_sha256": hashlib.sha256(packet).hexdigest(), "rows": [
                         {"task_id": item["task_id"], "split": item["split"], "decision": "APPROVED",
                          "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
                          "file_license_evidence": "synthetic license", "prompt_quality_evidence": "synthetic quality",
                          "semantic_overlap_evidence": "synthetic separation"} for item in rows]}
        with patch.object(refill, "COUNTS", {"train": 1, "validation": 1}):
            exported = refill.approved_manifests(packet, approvals)
            self.assertEqual(set(json.loads(exported["train"])), {"task_id", "prompt"})
            approvals["rows"][0]["prompt_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "approval or license mismatch"):
                refill.approved_manifests(packet, approvals)
            approvals["rows"][0]["decision"] = "PENDING"
            with self.assertRaisesRegex(ValueError, "explicit"):
                refill.approved_manifests(packet, approvals)

    def test_source_evidence_keeps_root_match_and_header_conflict_separate(self):
        item = row("one", "train", "a/train")
        url = f"https://github.com/a/train/blob/{item['commit']}/LICENSE"
        notice = b"MIT license evidence"
        item.update(review_tier="refill", root_license_urls=[url], archive_license_documents=[
            {"repository_relative_path": "LICENSE", "text_sha256": hashlib.sha256(notice).hexdigest()}])
        source = item["source_url"].split("#")[0]
        good = source_audit.evidence(item, {url: (notice, None), source: (b"# SPDX-License-Identifier: MIT", None)})
        self.assertTrue(good["root_notices"][0]["matches_archive"])
        self.assertEqual(good["status"], "PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW")
        conflict = source_audit.evidence(item, {url: (notice, None), source: (b"# SPDX-License-Identifier: GPL-2.0-only", None)})
        self.assertEqual(conflict["status"], "PENDING_POSSIBLE_LICENSE_CONFLICT")
