"""Audit the exact v2 packet and expand a real batch attestation for the exporter."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_manifests import PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, description_words, pilot_entry_point
from build_review_packet import pilot_screen
from refill_full_dataset import COUNTS, GPL_PSTAT, GPL_SOURCE, ROOT_CONFLICT, Selection, approved_manifests, pinned_source


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "distillation/full-dataset-review"
V2 = REVIEW / "final-approval-v2"
PACKET = V2 / "review-packet.json"
PACKET_SHA = "393e2e3d3604dc8dfecdc6c539c0c7c97bcffb3a1e558fdc2674cdd192d941a9"
V3_SHA = "915c4865db7e6c9ce36e9aa9fd0c810a0e8b9848e5402aa3f3dfe66f4fb01c3b"
FINISH = Path(__file__).resolve().parent
FIELDS = ("file_license_evidence", "prompt_quality_evidence", "semantic_overlap_evidence")
EXCEPTIONS = {"wrap", "dict_factory", "distance_to_end", "split_extension", "prune_empty_node",
              "is_autosomal", "write_graph", "get_volumes_from", "execute",
              "max_interval_intersec", "absolute_abundance"}


def digest(data):
    return sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, ensure_ascii=True)
        out.write("\n")


def batch_scope(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def audit(version="v2"):
    directory = V2 if version == "v2" else REVIEW / "final-approval-v3"
    packet_bytes = (directory / "review-packet.json").read_bytes()
    packet = json.loads(packet_bytes)
    packet_sha = digest(packet_bytes)
    if packet["blocking_task_ids"] or packet["status"] != "REVIEW_ONLY":
        raise ValueError("Expected a checked review-only packet")
    changes, scope_by_id, earlier_by_name = {}, {}, {}
    if version == "v2" and packet_sha != PACKET_SHA:
        raise ValueError("Expected the exact checked v2 packet")
    if version == "v3":
        change_path = directory / "change-evidence.json"
        if (packet_sha != V3_SHA or packet["hashes"]["v2_packet"] != PACKET_SHA
                or digest(change_path.read_bytes()) != packet["hashes"]["change_evidence"]):
            raise ValueError("v3 provenance differs from the checked v2 packet or change evidence")
        changes = {item["source_url"]: (name, item) for name, item in load(change_path)["rows"].items()}
        earlier_by_name = {item["name"]: item["task_id"] for item in load(PACKET)["retained"]}
        scope_by_id = {task_id: group for group, ids in load(FINISH / "batch-scopes.json").items()
                       for task_id in ids}
    rows = packet["retained"]
    frozen = (ROOT / "baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl").read_bytes()
    if digest(frozen) != PILOT_MANIFEST_SHA256 or Counter(r["split"] for r in rows) != COUNTS:
        raise ValueError("Wrong pilot or v2 split counts")
    pilot = []
    for line in frozen.splitlines():
        item = json.loads(line)
        description = "\n".join(s for s in item["prompt"].splitlines() if not PILOT_CODE_LINE.match(s))
        pilot.append((item["task_id"], pilot_entry_point(item["task_id"], item["prompt"]), description_words(description)))
    if len(pilot) != 20 or len({r[0] for r in pilot}) != 20:
        raise ValueError("Wrong pilot task set")
    old = load(REVIEW / "amendment-final/row-evidence.json")
    existing = {r["task_id"]: r for r in old}
    reserves = load(V2 / "reserve-evidence.json")["checks"]
    selection = Selection()
    evidence_rows = []
    groups = {}
    semantic = {"max_interval_intersec": {"Mbpp/62"}, "absolute_abundance": {"Mbpp/66"}}
    adjudications = {}
    if version == "v3":
        semantic.update(anagrams={"Mbpp/19", "Mbpp/62"}, time_column_index={"Mbpp/62"},
                        print_tree_recursive={"Mbpp/66"})
        adjudications = {
            "anagrams": "Groups distinct strings by character multiset, unlike boolean duplicate detection or a numeric minimum.",
            "max_interval_intersec": "Computes overlap depth and a coordinate; Mbpp/62 computes a list minimum.",
            "absolute_abundance": "Computes sample percentages and remainders; Mbpp/66 counts positive elements.",
            "time_column_index": "Computes a rounded grid offset; Mbpp/62 finds a list minimum.",
            "print_tree_recursive": "Serializes a regression tree; Mbpp/66 counts positive elements.",
        }
    for row in rows:
        task_id, name, split = row["task_id"], row["name"], row["split"]
        pinned_source(row)
        if any(p in row["source_url"] for p in (GPL_SOURCE, GPL_PSTAT)) or row["repo"].casefold() == ROOT_CONFLICT:
            raise ValueError(f"Excluded source {task_id}")
        if conflict := selection.conflict(row):
            raise ValueError(f"{task_id}: {conflict}")
        selection.add(row)
        if not row["prompt"].strip() or f"def {name}(" not in row["prompt"]:
            raise ValueError(f"Missing requested function signature: {task_id}")
        flags, _ = pilot_screen(row, pilot)
        if any(kind != "possible_pilot_semantic_overlap" or tid not in semantic.get(name, set())
               for tid, kind in flags):
            raise ValueError(f"Unexpected pilot flag for {task_id}: {flags}")
        original_name, change = changes.get(row["source_url"], (name, {}))
        if name in reserves or "reserve" in change:
            source = reserves[name] if name in reserves else change["reserve"]
            if "error" in source or source["source_path"] != row["source_path"]:
                raise ValueError(f"Unverified replacement provenance: {task_id}")
            scope = source["scope"]
        else:
            source = existing[task_id]["file_evidence"]
            scope = "Cached pinned source and root notices. Confirm source-file scope and any applicable notices against the prior audit."
        if not source["source_sha256"] or not source["root_notices"] or any(
                n.get("error") or not n["sha256"] for n in source["root_notices"]):
            raise ValueError(f"Missing pinned source or root notice evidence: {task_id}")
        notices = "; ".join(f"{n['url']} SHA-256 {n['sha256']}" for n in source["root_notices"])
        evidence = {"task_id": task_id, "name": name, "split": split, "source_url": row["source_url"],
                    "prompt_sha256": digest(row["prompt"].encode()), "decision": "PENDING",
                    "file_license_evidence": f"Pinned source SHA-256 {source['source_sha256']}. {notices}. {scope}",
                    "prompt_quality_evidence": "Requested function signature present. Review the contract in the exact hashed prompt.",
                    "semantic_overlap_evidence": f"Screened all 20 pilot tasks. Automated flags: {flags}. Semantic judgment pending."}
        if change:
            evidence["prompt_quality_evidence"] += " Changed contract verified against the pinned span in change-evidence.json."
        if flags and name in adjudications:
            evidence["semantic_overlap_evidence"] += " Recommend distinct. " + adjudications[name]
        evidence_rows.append(evidence)
        if version == "v3":
            key = scope_by_id[earlier_by_name[original_name]]
        else:
            key = f"exception-{name}" if name in EXCEPTIONS else f"{split}-{sum(len(v) for k, v in groups.items() if k.startswith(split + '-')) // 25 + 1}"
        groups.setdefault(key, []).append(evidence)
    if version == "v3" and {"pairwise", "to_triplets"} & {row["name"] for row in rows}:
        raise ValueError("Unresolved cross-split adjacent-pair task")
    batches = [{"batch": group, "scope_sha256": batch_scope(items), "decision": "PENDING",
                **dict.fromkeys(FIELDS, "")} for group, items in groups.items()]
    if version == "v3":
        for entry in batches:
            items = groups[entry["batch"]]
            changed = [item["name"] for item in items if item["source_url"] in changes]
            flagged = [item["semantic_overlap_evidence"] for item in items
                       if "Recommend distinct" in item["semantic_overlap_evidence"]]
            entry.update(
                file_license_evidence=f"Pinned source and notice hashes for {len(items)} rows in approval-evidence.json. "
                "Confirm root and file-level coverage and retain applicable pinned notices; archive checks cover exported paths.",
                prompt_quality_evidence=("Check these changed contracts against decision-sheet.md and change-evidence.json: "
                                         + ", ".join(changed) if changed else
                                         "Prompt bytes unchanged from v2. Confirm the exact contracts in this scope."),
                semantic_overlap_evidence=(" ".join(flagged) if flagged else
                                           "All rows screened against the frozen 20-task pilot with no automated flags. "
                                           "Confirm semantic separation alongside the split and duplicate checks."),
            )
    template = {"review_packet_sha256": packet_sha, "reviewer": "", "approval_reference": "", "batches": batches}
    return packet_bytes, evidence_rows, groups, template


def expand(template, groups, attestation):
    if attestation["review_packet_sha256"] != template["review_packet_sha256"]:
        raise ValueError("Attestation is for different packet bytes")
    expected = {item["batch"]: item["scope_sha256"] for item in template["batches"]}
    supplied = {item["batch"]: item for item in attestation["batches"]}
    if len(supplied) != len(attestation["batches"]) or set(supplied) != set(expected):
        raise ValueError("Supply exactly one decision for each batch")
    decisions = []
    for group, items in groups.items():
        record = supplied[group]
        if (record["scope_sha256"] != expected[group] or batch_scope(items) != expected[group]
                or record["decision"] != "APPROVED"
                or any(not isinstance(record[key], str) or not record[key].strip() for key in FIELDS)):
            raise ValueError(f"Explicit signed decision and three evidence fields required for {group}")
        for row in items:
            decisions.append({**row, "decision": record["decision"], **{
                key: f"{row[key]} Reviewer attestation ({group} {expected[group]}): {record[key]}" for key in FIELDS}})
    return {**{key: attestation[key] for key in ("review_packet_sha256", "reviewer", "approval_reference")},
            "rows": decisions}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["audit", "apply"])
    cli.add_argument("--version", choices=["v2", "v3"], default="v2")
    cli.add_argument("--attestation", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    packet, evidence, groups, template = audit(args.version)
    if args.mode == "apply":
        if not args.attestation or not args.out:
            cli.error("apply requires --attestation and --out")
        approval = expand(template, groups, load(args.attestation))
        order = {row["task_id"]: i for i, row in enumerate(evidence)}
        approval["rows"].sort(key=lambda row: order[row["task_id"]])
        approved_manifests(packet, approval)
        write(args.out, approval)
        return
    if args.attestation or args.out:
        cli.error("audit has no optional arguments")
    for group, items in groups.items():
        print(f"{group}: {len(items)} rows, {batch_scope(items)}")
    for name, data in (
        ("approval-evidence.json", {"review_packet_sha256": template["review_packet_sha256"], "rows": evidence}),
        ("batch-attestation-pending.json", template),
        ("batch-scopes.json", {key: [row["task_id"] for row in items] for key, items in groups.items()}),
    ):
        path = (FINISH if args.version == "v2" else REVIEW / "final-approval-v3") / name
        if path.exists():
            if load(path) != data:
                raise ValueError(f"Existing draft differs: {path}")
        else:
            write(path, data)


if __name__ == "__main__":
    main()
