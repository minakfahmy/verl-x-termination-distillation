"""Audit the chosen full dataset and prepare review batches without approving rows."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import textwrap
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from build_review_packet import pilot_screen
from check_refill_sources import evidence, fetch
from prepare_manifests import PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, description_words, pilot_entry_point
from refill_full_dataset import Selection, digest, pinned_source, weak_contract


def read_tree(key):
    repo, commit = key
    url = f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
    headers = {"User-Agent": "Qwen-dataset-review"}
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=10) as stream:
            tree = json.load(stream)
    except (URLError, TimeoutError) as exc:
        return None, str(exc)
    if tree.get("truncated") or not isinstance(tree.get("tree"), list):
        return None, "missing or truncated pinned tree"
    return tree["tree"], None


def nested_notice_urls(row, tree):
    source_path = PurePosixPath(row["source_path"])
    parents = set(source_path.parents)
    stem = f"https://github.com/{row['repo']}/blob/{row['commit']}/"
    related = []
    for node in tree:
        path = PurePosixPath(node["path"])
        # Include local notices and license directories along the source path.
        if node["type"] not in {"blob", "commit"} or path.suffix.lower() == ".py":
            continue
        for parent in parents & set(path.parents):
            parts = path.relative_to(parent).parts
            if re.fullmatch(r"(?:licen[cs]es?|copying|notice|copyright|third[-_ ]party|legal)(?:[._-].*)?",
                            parts[0], re.I):
                related.append((stem + quote(str(path), safe="/"), node.get("mode")))
                break
    return sorted({(url, mode) for url, mode in related
                   if url not in row["root_license_urls"] or mode in {"120000", "160000"}})


def license_marker(data):
    lines = data.decode("utf-8-sig", errors="replace").splitlines()
    header = " ".join(line.lstrip("# ").strip() for line in lines[:12])
    if re.search(r"distributable under the terms of the GNU General Public License \(GPL\) v2", header, re.I):
        declaration = next(i for i, line in enumerate(lines[:12], 1) if re.search("general public license", line, re.I))
        return declaration, "Pinned file header explicitly declares GPL v2", True
    for i, line in enumerate(lines, 1):
        match = re.search(r"SPDX-License-Identifier:\s*(.*?)\s*$", line, re.I)
        if match and match[1].upper() != "MIT":
            return i, match[1], bool(re.fullmatch(r"(?:A?GPL|LGPL)-[123](?:\.\d)?(?:-only|-or-later)?",
                                                  match[1], re.I))
        if i <= 100 and re.search(r"General Public License|Apache License|BSD [23]-Clause", line, re.I):
            return i, line.strip()[:140], False
    return None


def contract_issues(row, source):
    issues = []
    if weak_contract(row):
        issues.append("Check that inputs, operation and output are specified without project context")
    signature = re.search(r"(?m)^def .*:$", row["prompt"])
    if not signature:
        issues.append("Missing single-line requested function signature")
    if re.search(r"\b(?:config|database|tensorflow|pandas|numpy|torch|django|flask|api key|"
                 r"database connection|request object|model instance)\b", row["description"], re.I):
        issues.append("Check named external dependency, object or runtime assumption")
    if source is not None:
        span = row["source_url"].rsplit("#L", 1)[1].split("-L")
        start, end = int(span[0]), int(span[-1])
        lines = source.decode("utf-8-sig", errors="replace").splitlines()
        if not 1 <= start <= end <= len(lines):
            issues.append("Source line range does not resolve")
        else:
            try:
                tree = ast.parse(textwrap.dedent("\n".join(lines[start - 1:end])))
            except (SyntaxError, ValueError):
                issues.append("Pinned source span needs manual syntax/context review")
            else:
                functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if not any(node.name == row["name"] for node in functions):
                    issues.append("Requested function name is absent from the parsed pinned source span")
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level:
                        issues.append("Function uses a relative import")
                        break
    return issues


def audit_row(row, tree_info, files, pilot):
    tree, tree_error = tree_info
    source, _ = files[row["source_url"].split("#", 1)[0]]
    live = evidence({**row, "review_tier": row.get("review_tier", "retained")}, files)
    issues, reject = [], False
    if live["status"] != "PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW":
        issues.append(live["status"])
    if tree_error:
        issues.append("Nested and vendored notice inventory unresolved: " + tree_error)
    if re.search(r"(?:^|/)(?:vendor(?:ed)?|third[_-]?party|external|bundled)(?:/|$)", row["source_path"], re.I):
        issues.append("Vendored source path needs separate license evidence")
    nested = []
    for url, mode in nested_notice_urls(row, tree or []):
        data, error = files.get(url, (None, "not fetched"))
        result = {"url": url, "mode": mode, "sha256": hashlib.sha256(data).hexdigest() if data else None,
                  "marker": license_marker(data) if data else None, "error": error}
        nested.append(result)
        issues.append("Check applicability of pinned additional notice: " + url)
    marker = license_marker(source) if source is not None else None
    if marker:
        issues.append(f"File license marker at line {marker[0]}: {marker[1]}")
        reject = marker[2]
    contract = contract_issues(row, source)
    flags, nearest = pilot_screen(row, pilot)
    if flags:
        issues.append("Possible benchmark overlap: " + ", ".join(f"{tid} ({kind})" for tid, kind in flags))
    if any(kind == "pilot_task_id" for _, kind in flags):
        reject = True
    recommendation = "REJECT" if reject else "REVISE" if contract else "HOLD" if issues else "ACCEPT_CANDIDATE"
    return {"task_id": row["task_id"], "split": row["split"], "name": row["name"], "prompt": row["prompt"],
            "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(), "source_url": row["source_url"],
            "commit": row["commit"], "tree_checked": tree_error is None, "file_evidence": live,
            "nested_notices": nested, "contract_issues": contract, "issues": issues,
            "pilot_flags": flags, "nearest_pilot": nearest, "recommendation": recommendation,
            "decision": "PENDING"}


def batch_index(payload):
    rows = payload["selected"]
    reserves = [row for row in payload["reserves"] if row["recommendation"] == "ACCEPT_CANDIDATE"]
    swaps = []
    for row in rows:
        if row["recommendation"] != "REJECT":
            continue
        reserve = next((r for r in reserves if r["split"] == row["split"]), None)
        if reserve:
            reserves.remove(reserve)
            swaps.append({"split": row["split"], "reject": row["task_id"], "propose": reserve["task_id"]})
    batches = {}
    for split in ("train", "validation"):
        ready = [r for r in rows if r["split"] == split and r["recommendation"] == "ACCEPT_CANDIDATE"]
        for i in range(0, len(ready), 25):
            entries = [{key: row[key] for key in ("task_id", "prompt_sha256", "source_url")}
                       for row in ready[i:i + 25]]
            raw = json.dumps(entries, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
            batches[f"{split}-{i // 25 + 1}"] = {"sha256": hashlib.sha256(raw).hexdigest(),
                                               "rows": entries, "approval": "PENDING"}
    missing_trees = {}
    for row in rows + payload["reserves"]:
        if not row["tree_checked"]:
            repo = row["source_url"].split("/blob/", 1)[0]
            missing_trees.setdefault(f"{repo}/tree/{row['commit']}", []).append(row["task_id"])
    return {"review_packet_sha256": payload["review_packet_sha256"],
            "clean_batches": batches, "proposed_same_split_swaps": swaps,
            "unresolved_tree_groups": dict(sorted(missing_trees.items()))}


def write_findings(out, payload):
    preferred, alternatives = payload["selected"], payload["reserves"]
    (out / "findings.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "batch-index.json").write_text(json.dumps(batch_index(payload), indent=2) + "\n", encoding="utf-8")
    lines = ["# Full dataset decision batches", "", "All human approvals are PENDING. Accept is a "
             "recommendation. HOLD means evidence needs review. See batch-index.json for scope, hashes "
             "and grouped unresolved commits.", ""]
    for recommendation in ("REJECT", "REVISE", "HOLD", "ACCEPT_CANDIDATE"):
        lines.extend([f"## {recommendation}", ""])
        for row in preferred:
            if row["recommendation"] != recommendation:
                continue
            pending = row["issues"] + row["contract_issues"]
            lines.extend([f"### {row['split']} · {row['name']}", "",
                          f"`{row['task_id']}` · [Pinned source]({row['source_url']})",
                          f"License: {row['file_evidence']['status']}. "
                          f"Repository tree: {'read' if row['tree_checked'] else 'unresolved'}.",
                          "Issues: " + (" / ".join(pending) if pending else "No automated issues. Review file coverage and semantic separation."),
                          "", "```text", row["prompt"], "```", ""])
    lines.extend(["## Same-split reserves", ""])
    for row in alternatives:
        lines.extend([f"- {row['split']}: `{row['task_id']}` [{row['name']}]({row['source_url']}) "
                      f"· {row['recommendation']} · " + (" / ".join(row["issues"] + row["contract_issues"]) or "PENDING"),
                      "", "```text", row["prompt"], "```", ""])
    (out / "decision-batches.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Use a fresh review output directory")
    if digest(args.pilot) != PILOT_MANIFEST_SHA256:
        raise ValueError("Frozen pilot checksum mismatch")
    pilot = []
    for line in args.pilot.read_bytes().splitlines():
        item = json.loads(line)
        prompt = item["prompt"]
        pilot.append((item["task_id"], pilot_entry_point(item["task_id"], prompt),
                      description_words("\n".join(line for line in prompt.splitlines() if not PILOT_CODE_LINE.match(line)))))
    packet_path = args.review_dir / "review-packet.json"
    packet = json.loads(packet_path.read_bytes())
    checked = json.loads((args.review_dir / "source-evidence.json").read_bytes())
    if checked["review_packet_sha256"] != digest(packet_path):
        raise ValueError("Selection evidence refers to a different packet")
    by_id = {row["task_id"]: row for row in packet["additional_candidates"]}
    selected = packet["retained"] + [by_id[tid] for queue in checked["preferred_queues"].values()
                                    for tid in queue["review_first"]]
    reserves = [by_id[tid] for queue in checked["preferred_queues"].values() for tid in queue["clean_screen_reserve"]]
    if Counter(row["split"] for row in selected) != {"train": 200, "validation": 40}:
        raise ValueError("Selected rows must be exactly 200/40")
    selection = Selection()
    for row in selected + reserves:
        pinned_source(row)
        if conflict := selection.conflict(row):
            raise ValueError(f"{row['task_id']}: {conflict}")
        selection.add(row)
    rows = selected + reserves
    keys = sorted({(row["repo"], row["commit"]) for row in rows})
    with ThreadPoolExecutor(max_workers=16) as pool:
        trees = dict(zip(keys, pool.map(read_tree, keys)))
        urls = {url for row in rows for url in [row["source_url"].split("#", 1)[0], *row["root_license_urls"]]}
        for row in rows:
            tree, _ = trees[row["repo"], row["commit"]]
            urls.update(url for url, mode in nested_notice_urls(row, tree or []) if mode not in {"120000", "160000"})
        ordered = sorted(urls)
        files = dict(zip(ordered, pool.map(fetch, ordered)))
    screened = [audit_row(row, trees[row["repo"], row["commit"]], files, pilot) for row in rows]
    preferred, alternatives = screened[:len(selected)], screened[len(selected):]
    counts = {split: dict(Counter(row["recommendation"] for row in preferred if row["split"] == split))
              for split in ("train", "validation")}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_findings(args.out_dir, {
        "review_packet_sha256": digest(packet_path), "pilot_sha256": digest(args.pilot),
        "approved": {"train": 0, "validation": 0}, "recommendation_counts": counts,
        "selected": preferred, "reserves": alternatives,
    })
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
