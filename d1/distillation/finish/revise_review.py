"""Verify pinned changes and build a versioned, pending dataset review."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_licenses import read_license_index
from check_refill_sources import fetch
from prepare_full_signoff import LICENSE_ARCHIVE_SHA256, checked_reserve
from refill_full_dataset import COUNTS, Selection, digest as file_digest, pinned_source
from amend_full_selection import apply_amendment
from review_batches import FINISH, PACKET, REVIEW, digest, load, write


def verify_span(row, expected):
    source, error = fetch(row["source_url"])
    if source is None or digest(source) != expected:
        raise ValueError(f"{row['name']}: pinned source missing or changed: {error}")
    match = re.search(r"#L(\d+)-L(\d+)$", row["source_url"])
    start, end = map(int, match.groups())
    lines = source.decode("utf-8-sig").splitlines()
    if not 1 <= start <= end <= len(lines):
        raise ValueError(f"{row['name']}: source span out of range")
    return {"source_url": row["source_url"], "source_sha256": expected,
            "span": "\n".join(lines[start - 1:end])}


def prepare(args):
    previous = PACKET.read_bytes()
    packet = load(PACKET)
    plans = load(FINISH / "v3-changes.json")
    original = load(REVIEW / "review-packet.json")
    audit = load(REVIEW / "source-evidence.json")
    if audit["review_packet_sha256"] != digest((REVIEW / "review-packet.json").read_bytes()):
        raise ValueError("Reserve audit does not match its source packet")
    cached = {r["task_id"]: r for r in audit["checks"]}
    cached.update({r["task_id"]: r["file_evidence"] for r in load(REVIEW / "amendment-final/row-evidence.json")})
    historical = {r["name"]: r for r in packet["retained"]}
    selected_ids = {r["task_id"] for r in packet["retained"]}
    available = {r["name"]: r for r in original["additional_candidates"] if r["task_id"] not in selected_ids}
    if not set(plans) <= set(historical):
        raise ValueError("Change names must already be in the v2 packet")
    if args.out.exists() or (args.cache is None and (
            args.archive is None or file_digest(args.archive) != LICENSE_ARCHIVE_SHA256)):
        raise ValueError("Expected a fresh output directory and verified archive or a matching evidence cache")

    def verify(item):
        name, plan = item
        old = historical[name]
        candidate = available[plan["replacement"]] if "replacement" in plan else old
        if old["split"] != candidate["split"]:
            raise ValueError("Reserve is in a different split")
        pinned_source(candidate)
        source = verify_span(candidate, cached[candidate["task_id"]]["source_sha256"])
        if candidate is not old:
            reserve = checked_reserve(candidate, cached[candidate["task_id"]], index)
            if "error" in reserve:
                raise ValueError(f"{candidate['name']}: {reserve['error']}")
            source["reserve"] = reserve
        return name, source

    binding = {"previous_packet_sha256": digest(previous),
               "plan_sha256": digest((FINISH / "v3-changes.json").read_bytes())}
    if args.cache:
        evidence = load(args.cache)
        if evidence["binding"] != binding:
            raise ValueError("Evidence cache is for a different plan")
    else:
        with ZipFile(args.archive) as archive, archive.open("python_licenses.pkl") as stream:
            index, _ = read_license_index(stream)
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {name: executor.submit(verify, (name, plan)) for name, plan in plans.items()}
            verified, failures = {}, []
            for name, future in futures.items():
                try:
                    _, verified[name] = future.result()
                except ValueError as exc:
                    failures.append(f"{name}: {exc}")
        if failures:
            raise ValueError("\n".join(failures))
        evidence = {"binding": binding, "rows": verified}
    output, decisions = [], []
    selection = Selection()
    for old in packet["retained"]:
        plan = plans.get(old["name"])
        row = old
        if plan:
            row = available[plan["replacement"]] if "replacement" in plan else old
            record = evidence["rows"][old["name"]]
            if record["source_url"] != row["source_url"]:
                raise ValueError("Evidence does not describe selected source")
            row = apply_amendment(row, {"name": row["name"], "clarification": plan["description"],
                                        "replace_description": True})
            decisions.append((old, row, plan))
        if conflict := selection.conflict(row):
            raise ValueError(f"{row['name']}: {conflict}")
        selection.add(row)
        output.append({**row, "approval": "PENDING", "draft_review_status": "ACCEPT_CANDIDATE"})
    if Counter(row["split"] for row in output) != COUNTS:
        raise ValueError("Selection does not preserve 200/40")
    args.out.mkdir(parents=True)
    write(args.out / "change-evidence.json", evidence)
    path = args.out / "review-packet.json"
    write(path, {**packet, "hashes": {**packet["hashes"], "v2_packet": digest(previous),
                                     "change_evidence": digest((args.out / "change-evidence.json").read_bytes())},
                 "retained": output})
    lines = ["# Exact v3 decisions", "", f"Packet SHA-256 `{digest(path.read_bytes())}`.", "",
             "All decisions remain PENDING. Review the changed prompts and same-split reserve notices.", ""]
    for old, row, plan in decisions:
        lines.extend([f"## {old['name']} → {row['name']}", "",
                      f"Previous ID `{old['task_id']}`. Selected ID `{row['task_id']}`.",
                      f"Prompt SHA-256 `{digest(row['prompt'].encode())}`.", "",
                      f"{plan['reason']} [Pinned selected source]({row['source_url']})", "",
                      "```python", row["prompt"], "```", ""])
    (args.out / "decision-sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(decisions)} changes; packet {digest(path.read_bytes())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())
