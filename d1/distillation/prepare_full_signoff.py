"""Build a checked review packet and an unsigned exporter-compatible approval form."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.error import URLError
from zipfile import BadZipFile, ZipFile

from amend_full_selection import apply_amendment, archive_tree, write_json
from audit_licenses import read_license_index
from refill_full_dataset import COUNTS, GPL_PSTAT, GPL_SOURCE, ROOT_CONFLICT, digest
from review_full_selection import (
    PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, Selection, contract_issues, description_words,
    fetch, license_marker, nested_notice_urls, pilot_entry_point, pilot_screen, pinned_source,
)


REPLACEMENTS = {"split_lines": "wrap", "downsample": "dict_factory",
                "nested_shape": "distance_to_end", "explode_azure_storage_url": "split_extension"}
LICENSE_ARCHIVE_SHA256 = "7223c6460bebfa85697b586da91e47bc5d64790a4d60bba5917106458ab6b40e"

REVISIONS = {
    "wrap": "Return the empty string if string is None or is the empty string. For any nonempty string, "
    "return start + string + end. start and end are strings, and end defaults to the empty string.",
    "absolute_abundance": "coverage is a nonempty mapping from genome names to sequences of sample records. "
    "Every sequence has exactly len(total_bases) records in the same sample order. total_bases is an indexed "
    "sequence of positive numeric sample totals. Each record has a nonnegative mapped-base count at index zero. "
    "No genome key is 'Unassembled'. Return a new mapping to lists of percentages, computed for each sample "
    "as (mapped bases / sample total) * 100. Add an 'Unassembled' list giving 100 minus the sum of the genome "
    "percentages at each sample index. Do not clamp that remainder.",
    "dict_factory": "Use a cursor exposing description, a sequence whose entries store the column name "
    "at index zero. Use the matching indexed values from row. Later duplicate column names replace earlier ones.",
    "distance_to_end": "Use a seekable binary stream with tell() and seek(). Restore its original position "
    "and return the end position minus the original position.",
    "split_extension": "Convert file_name to str. Return the first entry in special that matches its end "
    "as a literal case-sensitive suffix without requiring a preceding period. Otherwise return everything "
    "after the last period, including an empty result for a trailing period, or the entire string if there is no period.",
    "is_autosomal": "Accept canonical chromosome strings only: 1 through 22, X, Y, and MT, with optional "
    "lowercase chr prefix. Return True for the numeric autosomes, and False for X, Y, and MT. Other strings "
    "are outside this task's scope.",
    "write_graph": "Write a DOT graph to dotfile using standard Python file I/O and return None. Use a "
    "sequence of outgoing neighbor iterables with vertices numbered 0 through len(graph)-1. dotfile is a "
    "filesystem path; create or truncate it in text mode. Do not change the input graph. Directed "
    "edges use ->. Undirected edges use -- and omit entries with source greater than destination. node_mark "
    "is a set of vertex indices. node_label is None or a truthy collection indexed by vertex. arc_label is "
    "None or a truthy collection indexed first by source and then destination. Emit "
    "all vertices, label them by index or index followed by the supplied label in brackets, and fill "
    "marked vertices light grey. Without node labels, use circle nodes. If arc_label is supplied, omit arcs with value None and emit other "
    "labels as supplied. Color an arc red if its reverse pair is in arc_mark, or if it is undirected "
    "and its forward pair is in arc_mark. Restrict arc_mark to a set of integer pairs. Use the optional "
    "comment as the graph label. Assume labels and comments contain no quotation marks or newlines.",
    "get_volumes_from": "Return a list of strings. container_map supplies name and use_attached_parent_name. "
    "policy supplies default_volume_paths keyed by map name, plus naming callables aname and cname. config "
    "supplies ordered uses with name and readonly, and attaches with name. Split each use name at the first "
    "dot into head and tail, using an empty tail if absent. Ordinary uses are named with cname(map_name, "
    "head, tail). Append ':ro' for read-only uses. If include_volumes is true, use aname for any use name "
    "appearing in the current default-volume dictionary: pass (map_name, tail, head) in parent-name mode "
    "and (map_name, full_name) otherwise. Then append names for attaches using "
    "aname(map_name, attached.name, config_name if parent-name mode else None). The attached entries have "
    "no read-only suffix. If include_volumes is false, "
    "emit ordinary uses only, skipping names whose tail is a default-volume key in parent-name mode or "
    "whose full name is a default-volume key otherwise. Preserve input order. Use the supplied naming "
    "callables as string formatters. The function performs no file I/O or Docker operations and does not mutate inputs.",
    "execute": "Use a cursor with an execute method and a SQL statement as the first positional argument. "
    "With only a statement, forward it directly and return the result without printing. With parameters, "
    "require one tuple of positional values and as many ? placeholders as values, with no literal question "
    "marks. Print a debug rendering with the repr of each value substituted, preserving literal percent "
    "signs. Forward the original statement and tuple unchanged to the cursor and return its result.",
}


def notice_comparison(row, notice, data, archive_index):
    path = notice["url"].split("/blob/", 1)[1].split("/", 1)[1]
    documents = [doc for doc in row["archive_license_documents"] if doc["repository_relative_path"] == path]
    if len(documents) != 1:
        raise ValueError(f"Expected one archived notice for {path}")
    document = documents[0]
    texts = [content for archived_path, content in archive_index[row["repo"]]
             if archived_path == document["archive_path"]]
    if len(texts) != 1 or sha256(texts[0].encode("utf-8", errors="surrogatepass")).hexdigest() != document["text_sha256"]:
        raise ValueError("Archived notice does not reproduce catalog hash")
    pinned = data.decode("utf-8-sig")
    archived = texts[0]
    return {**notice, "archived_text_sha256": document["text_sha256"],
            "pinned_text": pinned, "archived_text": archived,
            "whitespace_normalized_equal": archived.split() == pinned.split(),
            "diff_archive_to_pinned": list(unified_diff(archived.splitlines(), pinned.splitlines(),
                                                        "CodeSearchNet catalog", "Pinned commit", lineterm=""))}


def reserve_evidence(row, cached, archive_index):
    """Check the actual pinned MIT text even if the archive catalog hash differs."""
    url = row["source_url"]
    source, error = fetch(url)
    if source is None or sha256(source).hexdigest() != cached["source_sha256"]:
        raise ValueError(f"pinned source unavailable or changed: {error}")
    if license_marker(source) or cached["header_license_signals"]:
        raise ValueError("possible competing source header")
    if any("source" in issue.lower() or "relative import" in issue
           for issue in contract_issues(row, source)):
        raise ValueError("could not verify pinned function span")
    notices = []
    for notice in cached["root_notices"]:
        notice_url = notice["url"]
        data, error = fetch(notice_url)
        if data is None or sha256(data).hexdigest() != notice["sha256"]:
            raise ValueError(f"pinned notice unavailable or changed: {error}")
        normalized = " ".join(data.decode("utf-8-sig").casefold().split())
        if (not re.search(r"\bmit license\b|\bthe mit license\b", normalized)
                or not all(phrase in normalized for phrase in (
                    "permission is hereby granted, free of charge", "without restriction",
                    "copyright notice and this permission notice", "provided",
                    "without warranty of any kind"))
                or re.search(r"general public license|apache license|creative commons", normalized)):
            raise ValueError(f"pinned notice does not pass the MIT text check: {notice_url}")
        notices.append(notice_comparison(row, notice, data, archive_index))
    if not notices:
        raise ValueError("no pinned root notices")
    tree, tree_evidence = archive_tree((row["repo"], row["commit"]), [row],
                                       {row["task_id"]: {"file_evidence": cached}})
    if nested_notice_urls(row, tree):
        raise ValueError("additional pinned notice requires scope review")
    if any(node["mode"] == "120000" and (row["source_path"] == node["path"] or
           row["source_path"].startswith(node["path"] + "/")) for node in tree):
        raise ValueError("linked source path requires separate license review")
    return {"source_sha256": cached["source_sha256"], "root_notices": notices, "tree": tree_evidence,
            "source_path": row["source_path"],
            "scope": "The pinned notice grants MIT terms for the software and documentation. The selected tracked "
                     "file is under that root, outside vendored paths, and no overriding notice was found in the "
                     "publisher archive or the file header. Coverage is recommended for human confirmation."}


def checked_reserve(row, cached, archive_index):
    try:
        return reserve_evidence(row, cached, archive_index)
    except (ValueError, KeyError, OSError, URLError, BadZipFile) as exc:
        return {"error": str(exc)}


def pending_approval(packet_bytes, rows):
    return {"reviewer": "", "approval_reference": "", "review_packet_sha256": sha256(packet_bytes).hexdigest(),
            "rows": [{"task_id": row["task_id"], "split": row["split"],
                      "prompt_sha256": sha256(row["prompt"].encode()).hexdigest(), "decision": "PENDING",
                      "file_license_evidence": "", "prompt_quality_evidence": "", "semantic_overlap_evidence": ""}
                     for row in rows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reserve-cache", type=Path)
    parser.add_argument("--license-archive", type=Path)
    args = parser.parse_args()
    if args.out_dir.exists() or digest(args.pilot) != PILOT_MANIFEST_SHA256:
        parser.error("Expected unused output directory and exact frozen pilot")
    root = args.review_dir
    draft_path = root / "amendment-final/draft-selection.json"
    draft = json.loads(draft_path.read_bytes())
    original_path = root / "review-packet.json"
    source_path = root / "source-evidence.json"
    source = json.loads(source_path.read_bytes())
    if source["review_packet_sha256"] != digest(original_path) or draft["hashes"]["previous_packet"] != digest(original_path):
        raise ValueError("Source checks and draft must bind the same original review packet")
    prior_path = root / "amendment-final/row-evidence.json"
    prior = {r["task_id"]: r for r in json.loads(prior_path.read_bytes())}
    held = [r for r in draft["retained"] if r["draft_review_status"] == "HOLD"]
    pool = json.loads(original_path.read_bytes())["additional_candidates"]
    existing = {row["task_id"] for row in draft["retained"]}
    reserves = {row["name"]: row for row in pool
                if row["task_id"] not in existing and row["name"] in REPLACEMENTS.values()}
    checks = {r["task_id"]: r for r in source["checks"]}
    if args.reserve_cache:
        cache = json.loads(args.reserve_cache.read_bytes())
        if cache["source_evidence_sha256"] != digest(source_path):
            raise ValueError("Reserve cache provenance mismatch")
    else:
        if not args.license_archive or digest(args.license_archive) != LICENSE_ARCHIVE_SHA256:
            parser.error("Fresh notice checks require the verified local CodeSearchNet --license-archive")
        with ZipFile(args.license_archive) as archive, archive.open("python_licenses.pkl") as stream:
            archive_index, _ = read_license_index(stream)
        with ThreadPoolExecutor(max_workers=4) as executor:
            work = {name: executor.submit(checked_reserve, row, checks[row["task_id"]], archive_index)
                    for name, row in reserves.items()}
        cache = {"source_evidence_sha256": digest(source_path), "license_archive_sha256": LICENSE_ARCHIVE_SHA256,
                 "checks": {name: future.result() for name, future in sorted(work.items())}}
    pilot = []
    for line in args.pilot.read_bytes().splitlines():
        item = json.loads(line)
        content = "\n".join(line for line in item["prompt"].splitlines() if not PILOT_CODE_LINE.match(line))
        pilot.append((item["task_id"], pilot_entry_point(item["task_id"], item["prompt"]), description_words(content)))
    if len(pilot) != 20 or len({r[0] for r in pilot}) != 20:
        raise ValueError("Expected exactly 20 pilot tasks")
    final, decisions, blocking = [], [], []
    selection = Selection()
    for original in draft["retained"]:
        row = original
        name, task_id = row["name"], row["task_id"]
        finding = prior[task_id]
        if sha256(row["prompt"].encode()).hexdigest() != finding["prompt_sha256"]:
            raise ValueError(f"Draft prompt hash changed for {task_id}")
        disposition = None
        reason = ""
        if original in held:
            if name in REPLACEMENTS:
                replacement = REPLACEMENTS[name]
                evidence = cache["checks"].get(replacement, {"error": "reserve was not available"})
                if "error" not in evidence:
                    row = reserves[replacement]
                    if row["split"] != original["split"]:
                        raise ValueError("Reserve split differs")
                    disposition = "REPLACE"
                    reason = f"{'; '.join(finding['issues'])}. Reserve pinned MIT text and source verified; catalog notice hash differs."
                else:
                    disposition, reason = "HOLD", evidence["error"]
            elif name == "max_interval_intersec":
                disposition, reason = "ACCEPT", "Mbpp/62 finds a list minimum. This sweeps intervals and returns depth and coordinate."
            elif name == "absolute_abundance":
                disposition, reason = "REVISE", "Require aligned equal-length samples and positive denominators. Mbpp/66 counts positive elements, while this computes normalized percentages and a remainder."
            elif name in REVISIONS:
                disposition, reason = "REVISE", "Resolve the input, output, and side-effect contract against the pinned implementation."
            else:
                disposition, reason = "HOLD", "Unresolved prior finding."
            if disposition in {"REVISE", "REPLACE"} and row["name"] in REVISIONS:
                row = apply_amendment(row, {"name": row["name"], "clarification": REVISIONS[row["name"]],
                                            "replace_description": name != "downsample"})
        pinned_source(row)
        if (row["repo"].casefold() == ROOT_CONFLICT or any(fragment in row["source_url"]
             for fragment in (GPL_SOURCE, GPL_PSTAT))):
            raise ValueError(f"Excluded license conflict: {row['task_id']}")
        flags, _ = pilot_screen(row, pilot)
        old_flags = finding["pilot_flags"]
        unexpected = [flag for flag in flags if flag not in old_flags or flag[1] != "possible_pilot_semantic_overlap"]
        if unexpected:
            disposition, reason = "HOLD", f"New pilot match: {unexpected}"
        if conflict := selection.conflict(row):
            raise ValueError(f"{row['task_id']}: {conflict}")
        selection.add(row)
        if disposition == "HOLD":
            blocking.append(row["task_id"])
        if disposition:
            decisions.append({"recommendation": disposition, "previous_task_id": task_id, "prior_name": name,
                              "source_url": row["source_url"], "task_id": row["task_id"],
                              "prompt_sha256": sha256(row["prompt"].encode()).hexdigest(), "prompt": row["prompt"],
                              "reason": reason, "pilot_flags": flags})
        final.append({**row, "approval": "PENDING",
                      "draft_review_status": "HOLD" if disposition == "HOLD" else "ACCEPT_CANDIDATE"})
    if Counter(row["split"] for row in final) != COUNTS:
        raise ValueError("Final selection must preserve 200/40")
    args.out_dir.mkdir(parents=True)
    packet = args.out_dir / "review-packet.json"
    write_json(packet, {"status": "REVIEW_ONLY", "hashes": {"pilot": PILOT_MANIFEST_SHA256,
               "draft": digest(draft_path), "row_evidence": digest(prior_path)}, "blocking_task_ids": blocking,
               "retained": final, "additional_candidates": []})
    write_json(args.out_dir / "approval-pending.json", pending_approval(packet.read_bytes(), final))
    write_json(args.out_dir / "reserve-evidence.json", cache)
    lines = ["# Final dataset decisions", "", f"Review packet SHA-256 `{digest(packet)}`",
             "", f"240 selected, {len(blocking)} factual blockers, 0 human approvals.", "",
             "Copy approval-pending.json to a separate approval record after review. Provide reviewer and "
             "approval_reference. For each accepted row, set decision to APPROVED and record verified "
             "file_license_evidence, prompt_quality_evidence, and semantic_overlap_evidence. Keep IDs, splits, "
             "prompt hashes and packet hash unchanged. Reviewers can reference documented batch decisions with "
             "exact scope and substantiated evidence; blank fields are deliberate.", "",
             "The GPLv2 pl task is excluded. The proposed MIT prune_empty_node swap is included for review "
             "and remains PENDING. See the prior batch sign-off for unchanged rows.", ""]
    for item in decisions:
        lines.extend([f"## {item['prior_name']} — {item['recommendation']}", "",
                      f"Prior task `{item['previous_task_id']}`. Selected task `{item['task_id']}`.",
                      f"Prompt SHA-256 `{item['prompt_sha256']}`.", "",
                      f"{item['reason']} [Pinned selected source]({item['source_url']})", "",
                      "```text", item["prompt"], "```", ""])
    (args.out_dir / "decision-sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(Counter(item["recommendation"] for item in decisions), f"blockers={len(blocking)}")


if __name__ == "__main__":
    main()
