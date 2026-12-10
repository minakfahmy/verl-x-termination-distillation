"""Verify smoke review text and, after sign-off, export its exact prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from prepare_data import PILOT_MANIFEST_SHA256


REJECTED_ID = "csn-python-v2-a7e5be3fe2b79e363cf9cc1d16fff8178346610cad92d18ea563f9657d862e94"
COUNTS = {"train": 8, "validation": 4}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def one(pattern, block):
    matches = re.findall(pattern, block, re.M | re.S)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {pattern!r} in {block.splitlines()[0]}")
    return matches[0]


def manifest_bytes(review, pilot):
    if sha(pilot) != PILOT_MANIFEST_SHA256:
        raise ValueError("Frozen MBPP+ pilot manifest checksum mismatch")
    pilot_ids = {json.loads(line)["task_id"] for line in pilot.splitlines() if line.strip()}
    text = review.decode("utf-8").replace("\r\n", "\n")
    if "\r" in text or not re.match(r"# Revised Qwen smoke subset for review \(v[34]\)\n", text):
        raise ValueError("Expected a v3 or v4 review document with LF or CRLF line endings")
    sections = dict(re.findall(r"^## (Train|Validation)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    if set(sections) != {"Train", "Validation"} or text.count("\n```text\n") != 12:
        raise ValueError("Unexpected split structure or prompt count")
    seen_ids, seen_prompts, seen_names, train_repos = set(), set(), set(), set()
    output = {}
    for split, count in COUNTS.items():
        blocks = re.split(r"(?=^### )", sections[split.title()], flags=re.M)
        rows = []
        for block in blocks:
            if not block.strip():
                continue
            name = one(r"^### (\w+)\n", block)
            task_id = one(r"^- Task ID `(csn-python-v2-[0-9a-f]{64})`", block)
            repo = one(r"Repository `([^\n`]+)` at", block).casefold()
            expected = one(r"Revised prompt SHA-256 `([0-9a-f]{64})`", block)
            prompt = one(r"^```text\n(.*?)\n```$", block)
            if sha(prompt.encode("utf-8")) != expected:
                raise ValueError(f"{name}: revised prompt SHA-256 mismatch")
            if (name == "lss" or task_id == REJECTED_ID or task_id in pilot_ids
                    or task_id in seen_ids or name.casefold() in seen_names
                    or " ".join(prompt.split()).casefold() in seen_prompts):
                raise ValueError(f"{name}: excluded or duplicate smoke task")
            if split == "validation" and repo in train_repos:
                raise ValueError(f"{name}: repository shared across splits")
            if not re.search(rf"^def {re.escape(name)}\(", prompt, re.M):
                raise ValueError(f"{name}: function signature mismatch")
            seen_ids.add(task_id)
            seen_names.add(name.casefold())
            seen_prompts.add(" ".join(prompt.split()).casefold())
            if split == "train":
                train_repos.add(repo)
            rows.append(json.dumps({"task_id": task_id, "prompt": prompt}, ensure_ascii=False))
        if len(rows) != count:
            raise ValueError(f"{split}: expected {count} prompts, found {len(rows)}")
        output[split] = ("\n".join(rows) + "\n").encode("utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--approved-review-sha256", help="SHA-256 recorded in explicit human sign-off")
    args = parser.parse_args()
    review = args.review.read_bytes()
    digest = sha(review)
    output = manifest_bytes(review, args.pilot.read_bytes())
    if args.out_dir is not None:
        if args.approved_review_sha256 != digest:
            parser.error("export requires the signed-off review document SHA-256")
        args.out_dir.mkdir(parents=True, exist_ok=False)
        for split, data in output.items():
            (args.out_dir / f"{split}.jsonl").write_bytes(data)
    print(f"review_sha256={digest}")
    for split, data in output.items():
        print(f"{split}: {COUNTS[split]} prompts, manifest_sha256={sha(data)}")


if __name__ == "__main__":
    main()
