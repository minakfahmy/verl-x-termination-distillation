"""Prepare a pending 200/40 draft from the existing full-dataset audit."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import stat
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from review_full_selection import (
    PILOT_CODE_LINE, PILOT_MANIFEST_SHA256, Selection, description_words, digest,
    fetch, license_marker, nested_notice_urls, pilot_entry_point, pilot_screen,
    pinned_source, read_tree,
)


def archive_tree(key, rows, findings):
    """Use a bounded publisher archive and match source bytes against the audit."""
    repo, commit = key
    url = f"https://codeload.github.com/{repo}/zip/{commit}"
    limit = 48 * 1024 * 1024
    with urlopen(url, timeout=12) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("publisher archive exceeds 48 MiB review limit")
    with ZipFile(BytesIO(data)) as archive:
        roots = {name.split("/", 1)[0] for name in archive.namelist()}
        if len(roots) != 1 or not next(iter(roots)).lower().endswith("-" + commit.lower()):
            raise ValueError("unexpected publisher archive commit root")
        root = next(iter(roots)) + "/"
        for row in rows:
            info = archive.getinfo(root + row["source_path"])
            if info.file_size > limit:
                raise ValueError("oversized source member")
            if sha256(archive.read(info)).hexdigest() != findings[row["task_id"]]["file_evidence"]["source_sha256"]:
                raise ValueError("publisher archive source hash differs from cached raw source")
        tree = []
        for info in archive.infolist():
            if not info.filename.startswith(root):
                raise ValueError("unexpected archive root")
            path = info.filename[len(root):].rstrip("/")
            if path:
                mode = "120000" if stat.S_ISLNK(info.external_attr >> 16) else "100644"
                tree.append({"path": path, "type": "tree" if info.is_dir() else "blob", "mode": mode})
                if (PurePosixPath(path).name == ".gitattributes" and mode != "120000"
                        and (info.file_size > 65536 or b"export-ignore" in archive.read(info))):
                    raise ValueError("archive export exclusions require the Git tree")
        # GitHub archives can omit submodule content. Keep those commits pending.
        if any(node["path"] == ".gitmodules" for node in tree):
            raise ValueError("archive declares submodules; Git tree required")
    return tree, {"method": "publisher archive matched to cached source hashes", "url": url,
                  "archive_sha256": sha256(data).hexdigest()}


def refresh(key, rows, findings):
    tree, error = read_tree(key)
    evidence = {"method": "GitHub recursive Git tree",
                "url": f"https://api.github.com/repos/{key[0]}/git/trees/{key[1]}?recursive=1"}
    if tree is None:
        try:
            tree, evidence = archive_tree(key, rows, findings)
        except (ValueError, KeyError, BadZipFile, URLError, TimeoutError, OSError) as exc:
            return {"error": f"{error}; publisher archive: {exc}", **evidence}, {}
    checks = {}
    for row in rows:
        notices = []
        for url, mode in nested_notice_urls(row, tree):
            data, error = (None, "linked notice requires manual scope review") if mode in {
                "120000", "160000"} else fetch(url)
            notices.append({"url": url, "mode": mode, "error": error,
                            "sha256": sha256(data).hexdigest() if data is not None else None,
                            "marker": license_marker(data) if data else None})
        source_path = PurePosixPath(row["source_path"])
        scope = [n["path"] for n in tree if n.get("mode") in {"120000", "160000"}
                 and PurePosixPath(n["path"]) in (*source_path.parents, source_path)]
        checks[row["task_id"]] = {"notices": notices, "linked_source_ancestors": scope}
    return evidence, checks


def apply_amendment(row, amendment):
    if not amendment:
        return row.copy()
    if amendment["name"] != row["name"]:
        raise ValueError(f"Amendment name mismatch for {row['task_id']}")
    description = row["description"]
    if not row["prompt"].endswith(description):
        raise ValueError(f"Original prompt suffix mismatch for {row['task_id']}")
    revised = amendment["clarification"]
    if not amendment["replace_description"]:
        revised = description + "\n\nClarification: " + revised
    return {**row, "description": revised, "prompt": row["prompt"][:-len(description)] + revised}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--notice-cache", type=Path)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Use a fresh output directory")
    pilot_hash = digest(args.pilot)
    if pilot_hash != PILOT_MANIFEST_SHA256:
        raise ValueError("Frozen pilot checksum mismatch")
    pilot = []
    for line in args.pilot.read_bytes().splitlines():
        item = json.loads(line)
        prompt = item["prompt"]
        pilot.append((item["task_id"], pilot_entry_point(item["task_id"], prompt),
                      description_words("\n".join(line for line in prompt.splitlines()
                                                  if not PILOT_CODE_LINE.match(line)))))
    if len(pilot) != 20 or len({item[0] for item in pilot}) != 20:
        raise ValueError("Expected 20 distinct pilot tasks")
    packet_path = args.review_dir / "review-packet.json"
    packet = json.loads(packet_path.read_bytes())
    audit_path = args.review_dir / "final-screen/findings.json"
    audit = json.loads(audit_path.read_bytes())
    if audit["review_packet_sha256"] != digest(packet_path) or audit["pilot_sha256"] != pilot_hash:
        raise ValueError("Audit refers to a different packet or pilot")
    batch = json.loads((args.review_dir / "final-screen/batch-index.json").read_bytes())
    amendments = json.loads((args.review_dir / "prompt-amendments.json").read_bytes())
    if set(amendments) != {row["task_id"] for row in audit["selected"] if row["recommendation"] == "REVISE"} | {
            swap["propose"] for swap in batch["proposed_same_split_swaps"]}:
        raise ValueError("Amendments must cover all revision rows and swaps")
    rows = {r["task_id"]: r for r in packet["retained"] + packet["additional_candidates"]}
    findings = {r["task_id"]: r for r in audit["selected"] + audit["reserves"]}
    preferred = [r["task_id"] for r in audit["selected"]]
    for swap in batch["proposed_same_split_swaps"]:
        old, new = swap["reject"], swap["propose"]
        if (findings[old]["recommendation"] != "REJECT" or
                findings[new]["recommendation"] != "ACCEPT_CANDIDATE" or
                rows[old]["split"] != rows[new]["split"] or new in preferred):
            raise ValueError("Invalid same-split swap")
        preferred[preferred.index(old)] = new
    if Counter(rows[tid]["split"] for tid in preferred) != {"train": 200, "validation": 40}:
        raise ValueError("Draft is missing candidates")
    groups = defaultdict(list)
    for task_id, finding in findings.items():
        row = rows[task_id]
        pinned_source(row)
        if sha256(row["prompt"].encode()).hexdigest() != finding["prompt_sha256"]:
            raise ValueError(f"Cached prompt mismatch for {task_id}")
        if not finding["tree_checked"]:
            groups[row["repo"], row["commit"]].append(row)
    if args.notice_cache:
        cache = json.loads(args.notice_cache.read_bytes())
        if cache["audit_sha256"] != digest(audit_path):
            raise ValueError("Notice cache refers to a different audit")
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = {key: pool.submit(refresh, key, group, findings) for key, group in groups.items()}
        cache = {"audit_sha256": digest(audit_path), "groups": {}, "rows": {}}
        for (repo, commit), future in sorted(results.items()):
            group, checks = future.result()
            cache["groups"][f"{repo}@{commit}"] = group
            cache["rows"].update(checks)
    selection = Selection()
    draft, evidence = [], []
    for task_id in preferred:
        original = rows[task_id]
        finding = findings[task_id]
        amendment = amendments.get(task_id)
        row = apply_amendment(original, amendment)
        if finding["recommendation"] == "REJECT":
            raise ValueError(f"Rejected task retained: {task_id}")
        if conflict := selection.conflict(row):
            raise ValueError(f"{task_id}: {conflict}")
        selection.add(row)
        flags, nearest = pilot_screen(row, pilot)
        issues = list(finding["issues"])
        if notice := cache["rows"].get(task_id):
            issues = [issue for issue in issues if not issue.startswith("Nested and vendored notice inventory unresolved")]
            issues.extend("Review applicability of pinned notice " + n["url"] for n in notice["notices"])
            issues.extend("Review linked source ancestor " + path for path in notice["linked_source_ancestors"])
        elif not finding["tree_checked"]:
            group = cache["groups"].get(f"{row['repo']}@{row['commit']}", {})
            issues = [issue for issue in issues if not issue.startswith("Nested and vendored notice inventory unresolved")]
            issues.append("Nested and vendored notice inventory unresolved: " + group.get("error", "no verified tree"))
        if flags:
            issues.append("Pilot flags for amended prompt: " + json.dumps(flags))
        if amendment and amendment["hold"]:
            issues.append("Confirm narrower contract against source before approval")
        if not amendment:
            issues.extend(finding["contract_issues"])
        evidence.append({"task_id": task_id, "name": row["name"], "split": row["split"],
                         "source_url": row["source_url"], "original_prompt_sha256": finding["prompt_sha256"],
                         "prompt_sha256": sha256(row["prompt"].encode()).hexdigest(),
                         "file_evidence": finding["file_evidence"], "issues": issues, "pilot_flags": flags,
                         "nearest_pilot": nearest, "approval": "PENDING",
                         "recommendation": "HOLD" if issues else "ACCEPT_CANDIDATE"})
        draft.append({**row, "approval": "PENDING", "draft_review_status": evidence[-1]["recommendation"]})
    args.out_dir.mkdir(parents=True)
    write_json(args.out_dir / "notice-checks.json", cache)
    draft_path = args.out_dir / "draft-selection.json"
    write_json(draft_path, {"status": "DRAFT_PENDING_REVIEW", "hashes": {"pilot": pilot_hash,
               "previous_packet": digest(packet_path), "audit": digest(audit_path)},
               "retained": draft, "additional_candidates": [], "swaps": batch["proposed_same_split_swaps"]})
    counts = Counter((item["split"], item["recommendation"]) for item in evidence)
    write_json(args.out_dir / "row-evidence.json", evidence)
    lines = ["# Pending 200/40 batch sign-off", "",
             "Supplemental Qwen experiment. Every human decision remains PENDING.", "",
             f"Draft SHA-256 `{digest(draft_path)}`", "",
             "| Split | Ready for human sign-off | Held | Approved |", "| --- | ---: | ---: | ---: |"]
    for split in ("train", "validation"):
        lines.append(f"| {split} | {counts[split, 'ACCEPT_CANDIDATE']} | {counts[split, 'HOLD']} | 0 |")
    lines.extend(["", "Review the same-split swap before signing batch decisions. Verify source license scope, "
                  "prompt quality, and semantic separation from the frozen pilot. Screens are heuristic.", "",
                  "See [row evidence](row-evidence.json) for source hashes, root notices, the original and revised prompt "
                  "hashes, and pilot matches. See [notice checks](notice-checks.json) for pinned retrieval attempts and "
                  "additional notice details. Publisher archives do not independently prove coverage of hidden or "
                  "export-excluded paths.", "",
                  "The draft status prevents export through the existing approval gate. After review, create a new "
                  "checked REVIEW_ONLY packet and obtain explicit approvals bound to that packet's bytes.", "",
                  "## Same-split swap", ""])
    for swap in batch["proposed_same_split_swaps"]:
        swap_finding = findings[swap["propose"]]
        lines.append(f"- Exclude `{swap['reject']}` ({rows[swap['reject']]['name']}, confirmed GPLv2). "
                     f"Review `{swap['propose']}` ({rows[swap['propose']]['name']}).")
        lines.append(f"- The replacement's source SHA-256 is `{swap_finding['file_evidence']['source_sha256']}`. "
                     "The prior pinned Git tree found no additional applicable notice candidates. The source header "
                     "raised no competing license flag. Preserve the copyright and full MIT notice for covered material.")
        for notice in swap_finding["file_evidence"]["root_notices"]:
            lines.append(f"- [Pinned root notice]({notice['url']}) SHA-256 `{notice['sha256']}`. "
                         f"Matches archived evidence: {notice['matches_archive']}.")
    held = defaultdict(list)
    ready = defaultdict(list)
    for item in evidence:
        if item["issues"]:
            for issue in item["issues"]:
                group = (item["source_url"].split("/blob/")[0] + "/tree/" +
                         rows[item["task_id"]]["commit"]) if issue.startswith(
                             "Nested and vendored notice inventory unresolved") else issue
                held[group].append(item)
        else:
            ready[item["split"]].append(item)
    lines.extend(["", "## Resolve held groups first", ""])
    pilot_contracts = {
        "max_interval_intersec": "Recommend distinct. It sweeps half-open intervals and returns overlap depth "
        "and a maximizing coordinate. Mbpp/62 returns the smallest element of a list.",
        "absolute_abundance": "Recommend distinct. It computes per-sample normalized percentages and their "
        "unassembled remainder. Mbpp/66 counts positive elements in a list.",
    }
    for group, items in sorted(held.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        lines.extend([f"### {group}", ""])
        for item in items:
            lines.append(f"- {item['split']} {item['name']} `{item['task_id']}` "
                         + " | ".join(item["issues"]) + f" [Pinned source]({item['source_url']})")
            if item["pilot_flags"] and item["name"] in pilot_contracts:
                lines.append("  " + pilot_contracts[item["name"]] + " Human overlap decision remains PENDING.")
        lines.append("")
    for split, items in ready.items():
        for i in range(0, len(items), 25):
            batch_rows = items[i:i+25]
            batch_hash = sha256(json.dumps([(r["task_id"], r["prompt_sha256"]) for r in batch_rows],
                                          separators=(",", ":")).encode()).hexdigest()
            lines.extend([f"## {split} sign-off batch {i // 25 + 1}", "", f"Scope SHA-256 `{batch_hash}`", ""])
            lines.extend(f"- {r['name']} `{r['task_id']}` [Pinned source]({r['source_url']})" for r in batch_rows)
            lines.append("")
    lines.extend(["## Changed prompts", ""])
    for row in draft:
        if row["task_id"] in amendments:
            lines.extend([f"### {row['name']} `{row['task_id']}`", "", f"[Pinned source]({row['source_url']})",
                          "", "```text", row["prompt"], "```", ""])
    (args.out_dir / "batch-signoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(dict(counts))


if __name__ == "__main__":
    main()
