"""Fetch pinned source evidence for review candidates without executing upstream code."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.error import URLError
from urllib.request import urlopen

from refill_full_dataset import pinned_source
from prepare_manifests import COUNTS


def fetch(url):
    raw = url.split("#", 1)[0].replace("https://github.com/", "https://raw.githubusercontent.com/", 1)
    if raw == url or not raw.startswith("https://raw.githubusercontent.com/") or "/blob/" not in raw:
        raise ValueError("Source URL must point to a pinned GitHub blob")
    try:
        with urlopen(raw.replace("/blob/", "/", 1), timeout=10) as source:
            data = source.read(8 * 1024**2 + 1)
        if len(data) > 8 * 1024**2:
            return None, "file exceeds source-audit size limit"
        return data, None
    except (URLError, TimeoutError) as exc:
        return None, str(getattr(exc, "reason", exc))


def evidence(row, files):
    source, error = files[row["source_url"].split("#", 1)[0]]
    notices = []
    for url in row["root_license_urls"]:
        data, problem = files[url]
        sha = hashlib.sha256(data).hexdigest() if data is not None else None
        expected = {(item["repository_relative_path"], item["text_sha256"])
                    for item in row["archive_license_documents"]}
        path = url.split("/blob/", 1)[1].split("/", 1)[1]
        notices.append({"url": url, "sha256": sha, "matches_archive": (path, sha) in expected, "error": problem})
    markers = []
    if source is not None:
        header = source.decode("utf-8-sig", errors="replace").splitlines()[:100]
        for i, line in enumerate(header, 1):
            spdx = re.search(r"SPDX-License-Identifier:\s*(.*?)\s*$", line, re.I)
            if (spdx and spdx[1].upper() != "MIT") or re.search(
                r"GNU (?:Lesser |Affero )?General Public License|\b(?:A?GPL|LGPL)[- ]?(?:v?\d|\b)"
                r"|Apache License|BSD [23]-Clause", line, re.I
            ):
                markers.append(f"line {i}")
    status = "PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW"
    if markers or any(n["sha256"] and not n["matches_archive"] for n in notices):
        status = "PENDING_POSSIBLE_LICENSE_CONFLICT"
    elif error or any(n["error"] for n in notices):
        status = "PENDING_SOURCE_UNAVAILABLE"
    return {"split": row["split"], "tier": row["review_tier"], "task_id": row["task_id"],
            "source_url": row["source_url"], "source_sha256": hashlib.sha256(source).hexdigest()
            if source is not None else None, "source_error": error, "header_license_signals": markers,
            "root_notices": notices, "status": status}


def preferred_queues(packet, checks):
    result = {}
    for split, target in COUNTS.items():
        deficit = target - packet["counts"][split]["retained"]
        ready_for_human_review = [row for row in checks if row["split"] == split and
                                  row["status"] == "PENDING_NESTED_NOTICES_AND_HUMAN_REVIEW"]
        result[split] = {
            "review_first": [row["task_id"] for row in ready_for_human_review[:deficit]],
            "clean_screen_reserve": [row["task_id"] for row in ready_for_human_review[deficit:]],
            "reserve_promotions": sum(row["tier"] == "reserve" for row in ready_for_human_review[:deficit]),
            "screened_lead_shortfall": max(0, deficit - len(ready_for_human_review)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh source-evidence file")
    packet = args.review_packet.read_bytes()
    decoded = json.loads(packet)
    rows = decoded["additional_candidates"]
    urls = set()
    for row in rows:
        pinned_source(row)
        urls.add(row["source_url"].split("#", 1)[0])
        urls.update(row["root_license_urls"])
    ordered = sorted(urls)
    with ThreadPoolExecutor(max_workers=16) as pool:
        files = dict(zip(ordered, pool.map(fetch, ordered)))
    checks = [evidence(row, files) for row in rows]
    counts = {split: dict(Counter(r["status"] for r in checks if r["split"] == split))
              for split in ("train", "validation")}
    output = {"review_packet_sha256": hashlib.sha256(packet).hexdigest(), "status_counts": counts,
              "preferred_queues": preferred_queues(decoded, checks),
              "note": "Root hash and first 100 source lines were checked. Nested and vendored notices "
                      "and coverage must be verified before approval.", "checks": checks}
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
        handle.write("\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
