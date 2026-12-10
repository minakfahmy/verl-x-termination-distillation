"""Produce a review-only shortlist and prompt packet from the audited local archive."""

import argparse
import ast
import builtins
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import gzip
import hashlib
import json
from pathlib import Path
import re
import symtable
import sys
import textwrap
from zipfile import ZipFile

from audit_licenses import PARTITIONS, SOURCE_LINK
from prepare_manifests import (
    COUNTS, PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, SEED, candidate,
    description_words, index_records, near_duplicate, pilot_entry_point, sha256, words,
)


# Conservative behavioral signals, keyed to the frozen pilot IDs.
PILOT_CONCEPTS = {
    11: (r"remov|delet|strip", r"first", r"last", r"char|occurr"),
    12: (r"sort|order", r"matrix|rows", r"sum|total"),
    14: (r"volume", r"triangl|triangular", r"prism"),
    16: (r"lowercase|lower case", r"underscore"),
    17: (r"perimeter", r"square"),
    18: (r"remov|delet|strip|filter", r"char|string", r"second|another|ban|exclude"),
    19: (r"duplicat|repeat|unique", r"array|list|sequence|iterable", r"any|contain|check|has|detect|test"),
    20: (r"woodall|woodball",),
    56: (r"revers", r"twice|double|two times", r"less|minus|subtract"),
    57: (r"digit", r"largest|greatest|maxim", r"form|arrang|sort|combin|permut|construct"),
    58: (r"opposite|different|unlike", r"sign"),
    59: (r"octagonal",),
    61: (r"substring", r"digit", r"sum|length"),
    62: (r"minim|smallest|least", r"list|array|sequence|iterable", r"find|return|get|select|element|number"),
    63: (r"maxim|largest|greatest", r"diff|gap", r"pair|tuple"),
    64: (r"sort|order", r"tuple|pair", r"second|index 1"),
    65: (r"flatten|nested|recursive", r"sum|total", r"list|array|elements"),
    66: (r"count|number of|how many", r"positive|greater than zero", r"list|array|sequence|iterable"),
    67: (r"bell number|set partition|partition.*set",),
    68: (r"monotonic|non decreasing|non increasing|monotone",),
}
STOP = set("a an and as by from given in is it of or that the to using with for returns return find function".split())
BUILTINS = set(dir(builtins))


def shortlist_pool(report):
    pools = {}
    for split, limit in (("train", 160), ("validation", 100)):
        eligible = [row for row in report["repositories"]
                    if row["status"] == "potential_mit" and row["counts"].get(split, 0) >= 20
                    and len(row["counts"]) == 1
                    and all(doc["mit_text_signal"] and doc["repository_relative_path"]
                            and "/" not in doc["repository_relative_path"]
                            for doc in row["archive_license_documents"])
                    and row["archive_license_documents"]
                    and row["revisions"]
                    and all(rev["revision_agrees"] and rev["license_urls_to_verify"]
                            for rev in row["revisions"])]
        pools[split] = {row["repository"]: row for row in sorted(
            eligible, key=lambda row: (-row["counts"][split], row["repository"])
        )[:limit]}
    return pools


def quality_reason(row, item):
    if item is None:
        return "failed_existing_function_prompt_filter"
    source = textwrap.dedent(row["code"])
    try:
        table = symtable.symtable(source, "<archive>", "exec")
    except SyntaxError:
        return "invalid_symbol_table"
    scopes = [table]
    while scopes:
        scope = scopes.pop()
        scopes.extend(scope.get_children())
        unknown = {symbol.get_name() for symbol in scope.get_symbols()
                   if symbol.is_referenced() and symbol.is_global()
                   and symbol.get_name() not in BUILTINS | {item["name"]}}
        if unknown:
            return "external_global_or_annotation"
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module.split(".")[0] not in sys.stdlib_module_names:
                return "external_import"
        if isinstance(node, ast.Import) and any(
            name.name.split(".")[0] not in sys.stdlib_module_names for name in node.names
        ):
            return "external_import"
    if re.search(r"https?://|\b(?:our|this) (?:project|repository|library)\b|\bTODO\b",
                 item["description"], re.I):
        return "project_context_or_external_link"
    return None


def pool_candidates(archive, pools):
    groups = defaultdict(list)
    quality_rejections = defaultdict(Counter)
    with ZipFile(archive) as source:
        for partition, split in PARTITIONS.items():
            shards = sorted(name for name in source.namelist()
                            if re.fullmatch(rf"python/final/jsonl/{partition}/[^/]+\.jsonl\.gz", name))
            if not shards:
                raise ValueError(f"No shards for {partition}")
            for shard in shards:
                with source.open(shard) as compressed, gzip.GzipFile(fileobj=compressed) as rows:
                    for line in rows:
                        row = json.loads(line)
                        repo = row["repo"]
                        if repo not in pools[split]:
                            continue
                        item = candidate(row)
                        reason = quality_reason(row, item)
                        if reason:
                            quality_rejections[repo][reason] += 1
                            continue
                        match = SOURCE_LINK.fullmatch(item["source_url"])
                        if not match or match[1].casefold() != repo.casefold() or match[2].lower() != row["sha"].lower():
                            quality_rejections[repo]["unresolved_source_revision"] += 1
                            continue
                        groups[repo].append({**item, "commit": match[2].lower(), "source_path": row["path"]})
    return groups, quality_rejections


def pilot_screen(item, pilot):
    description = description_words(item["description"])
    text = " ".join(words(item["name"]) + description)
    terms = set(description) - STOP
    matches = []
    scores = []
    for task_id, entry, expected in pilot:
        number = int(task_id.split("/")[-1])
        expected_terms = set(expected) - STOP
        common = terms & expected_terms
        score = len(common) / len(expected_terms) if expected_terms else 0
        ratio = SequenceMatcher(None, description, expected, autojunk=False).ratio()
        scores.append((score, ratio, task_id))
        if item["task_id"] == task_id:
            matches.append([task_id, "pilot_task_id"])
        if words(item["name"]) == words(entry):
            matches.append([task_id, "pilot_function_name"])
        if near_duplicate(description, expected):
            matches.append([task_id, "pilot_duplicate_description"])
        if (all(re.search(pattern, text) for pattern in PILOT_CONCEPTS[number])
                or (len(common) >= 3 and score >= 0.65 and ratio >= 0.35)):
            matches.append([task_id, "possible_pilot_semantic_overlap"])
    closest = [{"task_id": task_id, "pilot_term_coverage": round(score, 3),
                "description_sequence_similarity": round(ratio, 3)}
               for score, ratio, task_id in sorted(scores, reverse=True)[:3]]
    return matches, closest


def create_packet(groups, pools, pilot, quality_rejections):
    repositories, decisions, counts = {}, {}, Counter()
    seen_ids, seen_names, seen_asts, seen_text = set(), set(), set(), []
    for split, limit, cap in (("train", 14, 30), ("validation", 9, 12)):
        ranked_repos = sorted(pools[split], key=lambda repo: (-len(groups[repo]), repo))
        shortlist = [repo for repo in ranked_repos if groups[repo]][:limit]
        repositories[split] = [
            {**pools[split][repo], "license_decision": "pending_human_review",
             "quality_pass_count": len(groups[repo]), "quality_rejection_counts": quality_rejections[repo]}
            for repo in shortlist
        ]
        ranked = sorted((item for repo in shortlist for item in groups[repo]),
                        key=lambda item: sha256(f"{SEED}:{item['task_id']}".encode()))
        decisions[split] = []
        repo_counts = Counter()
        for item in ranked:
            matches, closest = pilot_screen(item, pilot)
            identity = item["task_id"]
            name = tuple(words(item["name"]))
            ast_hash = item["solution_ast_sha256"]
            description = description_words(item["description"])
            if matches:
                decision, reason = "rejected", "pilot_screen_match"
            elif counts[split] >= COUNTS[split]:
                decision, reason = "reserve", "split_target_reached"
            elif repo_counts[item["repo"]] >= cap:
                decision, reason = "reserve", "repository_diversity_cap"
            elif identity in seen_ids or name in seen_names or ast_hash in seen_asts:
                decision, reason = "rejected", "repeated_id_name_or_solution_ast"
            elif any(near_duplicate(description, previous) for previous in seen_text):
                decision, reason = "rejected", "candidate_description_overlap"
            else:
                decision, reason = "proposed", "passed_automated_checks_and_fits_split_quota"
                counts[split] += 1
                repo_counts[item["repo"]] += 1
                seen_ids.add(identity)
                seen_names.add(name)
                seen_asts.add(ast_hash)
                seen_text.append(description)
            decisions[split].append({
                **item, "decision": decision, "reason": reason, "pilot_matches": matches,
                "closest_pilot_tasks": closest, "license_review": "pending_human_review",
                "semantic_review": "pending_human_review",
            })
    return repositories, decisions, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive", "audit", "pilot", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    raw_report = args.audit.read_bytes()
    report = json.loads(raw_report)
    with args.archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    pilot_hash = sha256(args.pilot.read_bytes())
    if archive_hash != report["archive_sha256"] or pilot_hash != PILOT_MANIFEST_SHA256:
        raise ValueError("Archive or frozen pilot hash mismatch")
    records = index_records(args.pilot)
    if set(records) != {f"Mbpp/{number}" for number in PILOT_CONCEPTS}:
        raise ValueError("Review screening requires the exact 20 pilot IDs")
    pilot = [(task_id, pilot_entry_point(task_id, row["prompt"]),
              description_words("\n".join(line for line in row["prompt"].splitlines()
                                          if not PILOT_CODE_LINE.match(line))))
             for task_id, row in records.items()]
    pools = shortlist_pool(report)
    groups, rejections = pool_candidates(args.archive, pools)
    repositories, decisions, counts = create_packet(groups, pools, pilot, rejections)
    packet = {
        "status": "review_only_no_approvals",
        "archive_sha256": archive_hash, "audit_sha256": sha256(raw_report),
        "pilot_sha256": pilot_hash, "pilot_tasks": pilot, "targets": COUNTS,
        "proposed_counts": {split: counts.get(split, 0) for split in COUNTS},
        "shortfall": {split: COUNTS[split] - counts.get(split, 0) for split in COUNTS},
        "repositories": repositories, "decisions": decisions,
        "license_verification": report["verification_required"],
        "semantic_verification": "Compare every proposed prompt and source behavior against all 20 "
                                 "frozen pilot tasks, and check duplicate families across splits. "
                                 "Automated concept and text matches are provisional.",
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(packet, output, ensure_ascii=True, indent=2)
        output.write("\n")
    print(json.dumps({"proposed": packet["proposed_counts"], "shortfall": packet["shortfall"],
                      "shortlisted_repos": {split: len(rows) for split, rows in repositories.items()}}))


if __name__ == "__main__":
    main()
