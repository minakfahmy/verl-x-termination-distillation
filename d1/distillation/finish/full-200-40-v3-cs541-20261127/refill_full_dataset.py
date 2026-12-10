"""Build a deterministic 200/40 review packet or export a separately approved selection."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

from audit_licenses import SOURCE_LINK
from build_review_packet import pilot_screen, pool_candidates, shortlist_pool
from prepare_manifests import (
    COUNTS, PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, SEED,
    description_words, manifest_bytes, near_duplicate, pilot_entry_point, words,
)

GPL_SOURCE = "bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py"
GPL_PSTAT = GPL_SOURCE.replace("/stats.py", "/pstat.py")
ROOT_CONFLICT = "pybel/pybel-tools"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned_source(row):
    url = row["source_url"]
    match = SOURCE_LINK.fullmatch(url)
    if (not match or match[1].casefold() != row["repo"].casefold()
            or match[2].lower() != row["commit"].lower()
            or row["task_id"] != "csn-python-v2-" + hashlib.sha256(url.encode()).hexdigest()):
        raise ValueError(f"{row['task_id']}: invalid pinned source or URL-derived task ID")
    path, _, lines = url.split("/blob/", 1)[1].split("/", 1)[1].partition("#")
    if not path or not re.fullmatch(r"L[1-9]\d*(?:-L[1-9]\d*)?", lines):
        raise ValueError(f"{row['task_id']}: missing source line evidence")
    source_path = unquote(path)
    if "source_path" in row and row["source_path"] != source_path:
        raise ValueError(f"{row['task_id']}: archive path disagrees with source URL")
    return source_path


def reconcile(rows, packet):
    by_id = {row["task_id"]: (split, row) for split, group in packet["decisions"].items() for row in group}
    survivors, excluded, decisions = [], [], []
    historical = Counter()
    seen = set()
    for row in rows:
        tid = row["task_id"]
        split, original = by_id[tid]
        fields = ("repo", "commit", "source_url", "prompt", "name")
        if tid in seen or split != row["split"] or any(original[key] != row[key] for key in fields):
            raise ValueError(f"{tid}: historical recommendation disagrees with review packet")
        seen.add(tid)
        if row["selection"] == "PROVISIONAL":
            historical[split] += 1
            candidate = {**original, "split": split, "source_path": pinned_source(original)}
            if GPL_SOURCE in row["source_url"]:
                excluded.append({**candidate, "review_reason": "Pinned stats.py header declares GPLv2"})
            else:
                survivors.append(candidate)
        if row["original_disposition"] == "proposed" and row["recommendation"] == "NEEDS_HUMAN_REVIEW":
            decisions.append(row)
    kept = Counter(row["split"] for row in survivors)
    waiting = Counter(row["split"] for row in decisions)
    if historical != {"train": 88, "validation": 16} or kept != {"train": 82, "validation": 16} or (
        len(excluded) != 6 or waiting != {"train": 56, "validation": 13}
    ):
        raise ValueError("Original review ledger changed; reconcile the new counts before building")
    return survivors, excluded, decisions, seen


class Selection:
    def __init__(self):
        self.ids, self.names, self.asts = set(), set(), set()
        self.descriptions = []
        self.repo_splits = {}

    def conflict(self, row):
        if row["task_id"] in self.ids or tuple(words(row["name"])) in self.names:
            return "duplicate_id_or_name"
        if row["solution_ast_sha256"] in self.asts:
            return "duplicate_source_ast"
        if self.repo_splits.get(row["repo"].casefold(), row["split"]) != row["split"]:
            return "cross_split_repository"
        if any(near_duplicate(description_words(row["description"]), old) for old in self.descriptions):
            return "duplicate_description"
        return None

    def add(self, row):
        self.ids.add(row["task_id"])
        self.names.add(tuple(words(row["name"])))
        self.asts.add(row["solution_ast_sha256"])
        self.descriptions.append(description_words(row["description"]))
        self.repo_splits[row["repo"].casefold()] = row["split"]


def attach_evidence(row, repositories):
    path = pinned_source(row)
    repo = repositories[row["repo"]]
    revisions = [r for r in repo["revisions"] if r["revision_agrees"] and r["url_commit"] == row["commit"]]
    if repo["status"] != "potential_mit" or len(revisions) != 1 or not revisions[0]["license_urls_to_verify"]:
        raise ValueError(f"{row['task_id']}: missing traceable MIT lead")
    if not isinstance(row["prompt"], str) or not row["prompt"].strip():
        raise ValueError("Invalid manifest projection")
    return {**row, "source_path": path, "root_license_urls": revisions[0]["license_urls_to_verify"],
            "archive_license_documents": repo["archive_license_documents"],
            "license_review": "PENDING_FILE_LEVEL", "semantic_review": "PENDING",
            "prompt_quality_review": "PENDING", "approval": "PENDING"}


def prioritize(row, matches):
    reason = row["reason"].casefold()
    if matches or re.search(r"mbpp|overlap|paraphrase", reason):
        return 3, "Resolve possible MBPP+ equivalence before considering this row"
    if re.search(r"external|vis[a]|openpnm|library|third.party|schema|project|session|object", reason):
        return 2, "Check that the prompt can stand alone without a project-specific interface"
    return 1, "Resolve the prompt contract from the pinned source and check notices"


def weak_contract(row):
    """Conservative triage before manual checking of task completeness."""
    text = row["description"]
    return (
        len(description_words(text)) < 18
        or not re.search(r"\b(?:returns?|returning|yields?|output|rtype)\b", text, re.I)
        or bool(re.search(
            r"\b(?:shutitfile|casapy|opennpm|openpnm|pyvisa|subprocess|daemon|server credentials)\b"
            r"|(?m:^\s*(?:import|from\s+\S+\s+import|(?:async\s+)?def)\s+)",
            text, re.I,
        ))
    )


def approved_manifests(packet_bytes, approvals):
    def evidence(record, fields):
        return all(isinstance(record.get(key), str) and record[key].strip() for key in fields)

    if (not evidence(approvals, ("approval_reference", "reviewer"))
            or approvals.get("review_packet_sha256") != hashlib.sha256(packet_bytes).hexdigest()):
        raise ValueError("Approvals must identify the reviewer, reference and exact review packet hash")
    packet = json.loads(packet_bytes)
    if packet["status"] != "REVIEW_ONLY" or packet["hashes"]["pilot"] != PILOT_MANIFEST_SHA256:
        raise ValueError("Expected a full-dataset review packet against the frozen pilot")
    if packet.get("blocking_task_ids"):
        raise ValueError("Resolve the packet's blocking tasks before export")
    rows = {r["task_id"]: r for r in packet["retained"] + packet["additional_candidates"]}
    splits = {split: [] for split in COUNTS}
    selection = Selection()
    for decision in approvals["rows"]:
        row = rows.get(decision.get("task_id"))
        if row is None or decision.get("decision") != "APPROVED" or not evidence(
            decision, ("file_license_evidence", "prompt_quality_evidence", "semantic_overlap_evidence")
        ):
            raise ValueError("Every export row requires explicit file-license, quality and semantic sign-off")
        if (decision.get("prompt_sha256") != hashlib.sha256(row["prompt"].encode()).hexdigest()
                or decision.get("split") != row["split"]
                or any(file in row["source_url"] for file in (GPL_SOURCE, GPL_PSTAT))
                or row["repo"].casefold() == ROOT_CONFLICT):
            raise ValueError(f"{row['task_id']}: approval or license mismatch")
        pinned_source(row)
        if conflict := selection.conflict(row):
            raise ValueError(f"{row['task_id']}: {conflict}")
        selection.add(row)
        splits[row["split"]].append(row)
    if {split: len(rows) for split, rows in splits.items()} != COUNTS:
        raise ValueError("Approval must identify exactly 200 training and 40 validation prompts")
    return {split: manifest_bytes(rows) for split, rows in splits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--review-packet", type=Path)
    parser.add_argument("--approved-selection", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check-approval", action="store_true", help="Validate approval without writing manifests")
    args = parser.parse_args()
    if args.check_approval:
        if args.out_dir or not (args.approved_selection and args.review_packet) or args.archive:
            parser.error("--check-approval requires --review-packet and --approved-selection only")
    elif not args.out_dir:
        parser.error("--out-dir is required when building or exporting")
    if args.approved_selection or args.review_packet:
        if not (args.approved_selection and args.review_packet) or args.archive:
            parser.error("Export requires --review-packet and --approved-selection without --archive")
        approvals = json.loads(args.approved_selection.read_bytes())
        output = approved_manifests(args.review_packet.read_bytes(), approvals)
        if args.check_approval:
            print("Approval record validated for 200 training and 40 validation prompts.")
            return
        args.out_dir.mkdir(parents=True, exist_ok=False)
        for split, data in output.items():
            (args.out_dir / f"{split}.jsonl").write_bytes(data)
        (args.out_dir / "provenance.json").write_text(json.dumps({
            "review_packet_sha256": digest(args.review_packet),
            "approved_selection_sha256": digest(args.approved_selection),
            "approval_reference": approvals["approval_reference"],
            "manifest_sha256": {split: hashlib.sha256(data).hexdigest() for split, data in output.items()},
        }, indent=2) + "\n", encoding="utf-8")
        return
    if not args.archive:
        parser.error("Building a review packet requires --archive")
    root = Path(__file__).resolve().parent
    audit_path = root / "license-candidates.json"
    packet_path = root / "dataset-review-packet.json"
    csv_path = root / "final-prompt-recommendations.csv"
    pilot_path = root.parent / "baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl"
    if args.out_dir.exists():
        parser.error("Use a new review packet directory")
    audit = json.loads(audit_path.read_bytes())
    archive_sha = digest(args.archive)
    if archive_sha != audit["archive_sha256"] or digest(pilot_path) != PILOT_MANIFEST_SHA256:
        raise ValueError("CodeSearchNet archive or frozen pilot hash mismatch")
    packet = json.loads(packet_path.read_bytes())
    if packet["archive_sha256"] != archive_sha or packet["pilot_sha256"] != PILOT_MANIFEST_SHA256:
        raise ValueError("Review packet refers to different archive or pilot bytes")
    pilot = []
    for line in pilot_path.read_bytes().splitlines():
        row = json.loads(line)
        prompt = row["prompt"]
        pilot.append((row["task_id"], pilot_entry_point(row["task_id"], prompt),
                      description_words("\n".join(s for s in prompt.splitlines() if not PILOT_CODE_LINE.match(s)))))
    if len(pilot) != 20 or len({task[0] for task in pilot}) != 20:
        raise ValueError("Expected all 20 unique frozen evaluation tasks")
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        survivors, excluded, human, reviewed = reconcile(csv.DictReader(source), packet)
    repositories = {r["repository"]: r for r in audit["repositories"]}
    selection = Selection()
    for row in survivors:
        if conflict := selection.conflict(row):
            raise ValueError(f"Historical survivor {row['task_id']}: {conflict}")
        selection.add(row)
    retained = [attach_evidence(row, repositories) for row in survivors]
    for row in retained:
        row["pilot_flags"] = pilot_screen(row, pilot)[0]
    existing = {row["task_id"]: row for group in packet["decisions"].values() for row in group}
    decision_rows = []
    for row in human:
        matches, _ = pilot_screen(existing[row["task_id"]], pilot)
        priority, action = prioritize(row, matches)
        decision_rows.append({**row, "pilot_flags": matches, "priority": priority, "next_action": action,
                              "decision": "PENDING"})
    decision_rows.sort(key=lambda r: (r["priority"], r["split"] != "train", r["repo"], r["name"]))
    pools = shortlist_pool(audit)
    for pool in pools.values():
        pool.pop(ROOT_CONFLICT, None)
    groups, rejected_quality = pool_candidates(args.archive, pools)
    retained_counts = Counter(row["split"] for row in retained)
    rejection_counts, new = {}, []
    for split, target in COUNTS.items():
        deficit = target - retained_counts[split]
        rejections, selected, by_repo = Counter(), [], Counter()
        ranked = sorted((r for repo in pools[split] for r in groups.get(repo, ())),
                        key=lambda r: (hashlib.sha256(f"{SEED}:refill:{r['task_id']}".encode()).hexdigest(),
                                       r["task_id"]))
        for item in ranked:
            row = {**item, "split": split}
            if row["task_id"] in reviewed or any(file in row["source_url"] for file in (GPL_SOURCE, GPL_PSTAT)):
                rejections["prior_review_or_incompatible_source"] += 1
                continue
            if weak_contract(row):
                rejections["thin_or_project_specific_contract"] += 1
                continue
            if by_repo[row["repo"]] >= 12:
                rejections["repo_cap"] += 1
                continue
            if conflict := selection.conflict(row):
                rejections[conflict] += 1
                continue
            matches, _ = pilot_screen(row, pilot)
            if matches:
                rejections["possible_pilot_overlap"] += 1
                continue
            row = attach_evidence(row, repositories)
            selection.add(row)
            row["pilot_flags"] = []
            row["review_tier"] = "refill" if len(selected) < deficit else "reserve"
            selected.append(row)
            by_repo[row["repo"]] += 1
            if len(selected) >= deficit + (24 if split == "train" else 8):
                break
        new.extend(selected)
        rejection_counts[split] = dict(rejections)
    counts = {split: {"target": COUNTS[split], "retained": retained_counts[split],
                      "new_primary": sum(row["split"] == split and row["review_tier"] == "refill" for row in new),
                      "new_reserve": sum(row["split"] == split and row["review_tier"] == "reserve" for row in new)}
              for split in COUNTS}
    for row in counts.values():
        row["provisional_shortfall"] = row["target"] - row["retained"] - row["new_primary"]
        row["approved_in_this_packet"] = 0
    report = {"status": "REVIEW_ONLY", "counts": counts, "retained": retained, "gpl_exclusions": excluded,
              "additional_candidates": new, "human_decisions": decision_rows, "selection_rejections": rejection_counts,
              "archive_quality_rejections": rejected_quality, "hashes": {
                  "archive": archive_sha, "pilot": PILOT_MANIFEST_SHA256, "license_audit": digest(audit_path),
                  "historical_packet": digest(packet_path), "history_csv": digest(csv_path)},
              "checks": ["frozen pilot hash and IDs", "upstream split and repository separation",
                         "ID, name, source AST and lexical deduplication", "pilot lexical/concept screening",
                         "pinned URL, URL-derived ID, source path and root license evidence",
                         "two-field manifest projection"]}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "review-packet.json").write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n",
                                                   encoding="utf-8")
    lines = ["# Full dataset human decisions", "",
             "These are all 56 training and 13 validation proposals marked NEEDS_HUMAN_REVIEW.",
             "Priority 1 is contract review, 2 is dependency review, and 3 is possible pilot overlap.",
             "Every decision remains PENDING. Full IDs, prompts, source links and automated flags are in review-packet.json.",
             "", "| Priority | Split | Function and source | Existing issue | Reviewer action | Decision |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in decision_rows:
        reason = r["reason"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['priority']} | {r['split']} | [{r['name']}]({r['source_url']}) | {reason} | "
                     f"{r['next_action']} | PENDING |")
    (args.out_dir / "decision-sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
