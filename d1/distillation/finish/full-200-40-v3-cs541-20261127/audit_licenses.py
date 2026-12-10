"""Build a review-only license inventory from a local CodeSearchNet Python v2 ZIP."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import pickletools
import re
from urllib.parse import quote
from zipfile import ZipFile


PARTITIONS = {"train": "train", "valid": "validation"}
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
COMMIT = re.compile(r"[0-9a-fA-F]{40}")
SOURCE_LINK = re.compile(r"https://github\.com/([^/]+/[^/]+)/blob/([0-9a-fA-F]{40})/.+")
MIT_CLAUSES = (
    "permission is hereby granted, free of charge",
    "the above copyright notice and this permission notice",
    "without warranty of any kind",
)
VERIFY = [
    "Check the source URL and matching record SHA at the exact archived Git commit.",
    "Open the indicated license path at that commit and compare its terms with SPDX MIT.",
    "Verify that MIT covers each selected source file and docstring. Check file headers, "
    "nested licenses, vendored code, and multiple-license notices.",
    "Record commit-pinned evidence and retain copyright and permission notices. "
    "Leave ambiguous, inaccessible or conflicting evidence unresolved.",
]


def read_license_index(stream):
    """Read the observed protocol-3 primitive containers without calling an unpickler."""
    mark = object()
    stack, memo = [], {}
    marks = []
    opcodes = Counter()
    for opcode, value, offset in pickletools.genops(stream):
        name = opcode.name
        opcodes[name] += 1
        if name == "PROTO" and offset == 0 and value == 3:
            continue
        if name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "BINUNICODE":
            stack.append(value)
        elif name in {"BINPUT", "LONG_BINPUT"}:
            memo[value] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[value])
        elif name == "MARK":
            marks.append(len(stack))
            stack.append(mark)
        elif name == "TUPLE2" and len(stack) >= 2 and all(type(item) is str for item in stack[-2:]):
            stack[-2:] = [tuple(stack[-2:])]
        elif name == "APPEND" and len(stack) >= 2 and type(stack[-2]) is list and type(stack[-1]) is tuple:
            stack[-2].append(stack.pop())
        elif name in {"APPENDS", "SETITEMS"} and marks:
            start = marks.pop()
            target, items = stack[start - 1], stack[start + 1:]
            if name == "APPENDS" and type(target) is list and all(type(item) is tuple for item in items):
                target.extend(items)
            elif (name == "SETITEMS" and type(target) is dict and len(items) % 2 == 0
                  and all(type(key) is str for key in items[::2])
                  and all(type(item) is list for item in items[1::2])):
                for key, item in zip(items[::2], items[1::2]):
                    if key in target:
                        raise ValueError(f"Duplicate license index key {key!r}")
                    target[key] = item
            else:
                raise ValueError(f"Invalid license containers at byte {offset}")
            del stack[start:]
        elif (name == "STOP" and len(stack) == 1 and type(stack[0]) is dict
              and opcodes["PROTO"] == 1 and not marks):
            if stream.read(1):
                raise ValueError("Trailing data after license pickle STOP")
            return stack[0], dict(sorted(opcodes.items()))
        else:
            raise ValueError(f"Unsupported or invalid license pickle opcode {name} at byte {offset}")
    raise ValueError("Missing license pickle STOP")


def inventory(archive):
    repositories = {}
    totals = Counter()
    for partition, split in PARTITIONS.items():
        pattern = re.compile(rf"python/final/jsonl/{partition}/[^/]+\.jsonl\.gz")
        shards = sorted(name for name in archive.namelist() if pattern.fullmatch(name))
        if not shards or len(shards) != len(set(shards)):
            raise ValueError(f"Missing or duplicate shards for {partition}")
        for shard in shards:
            with archive.open(shard) as compressed, gzip.GzipFile(fileobj=compressed) as rows:
                for line_number, line in enumerate(rows, 1):
                    row = json.loads(line)
                    repo, url, revision = row["repo"], row.get("url"), row.get("sha")
                    if not REPOSITORY.fullmatch(repo) or row.get("language") != "python":
                        raise ValueError(f"{shard}:{line_number}: invalid Python repository record")
                    source = SOURCE_LINK.fullmatch(url) if isinstance(url, str) else None
                    url_commit = (source[2].lower() if source and source[1].casefold() == repo.casefold()
                                  else None)
                    record_sha = revision if isinstance(revision, str) and revision else None
                    data = repositories.setdefault(repo, {"counts": Counter(), "revisions": {}})
                    data["counts"][split] += 1
                    totals[split] += 1
                    group = data["revisions"].setdefault((url_commit, record_sha), {
                        "counts": Counter(), "source_url_examples": [],
                    })
                    group["counts"][split] += 1
                    examples = group["source_url_examples"]
                    if isinstance(url, str) and url and len(examples) < 3 and url not in examples:
                        examples.append(url)
    return repositories, totals


def evidence(repo, entries):
    documents = []
    for path, content in entries:
        normalized = " ".join(content.casefold().split())
        relative = path[len(repo) + 1:] if path.casefold().startswith(repo.casefold() + "/") else path
        parts = PurePosixPath(relative).parts
        if not parts or relative.startswith("/") or ".." in parts or "\\" in relative:
            relative = None
        documents.append({
            "archive_path": path,
            "repository_relative_path": relative,
            "text_sha256": hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest(),
            "mit_text_signal": all(clause in normalized for clause in MIT_CLAUSES),
        })
    return documents


def build_report(archive):
    members = [name for name in archive.namelist() if name == "python_licenses.pkl"]
    if len(members) != 1:
        raise ValueError("Expected exactly one python_licenses.pkl member")
    with archive.open(members[0]) as stream:
        license_index, opcodes = read_license_index(stream)
    repositories, totals = inventory(archive)
    report_rows, statuses = [], Counter()
    for repo, data in sorted(repositories.items()):
        documents = evidence(repo, license_index.get(repo, []))
        mit_documents = [document for document in documents if document["mit_text_signal"]]
        status = ("potential_mit_mixed_documents" if len(mit_documents) < len(documents)
                  else "potential_mit") if mit_documents else "no_mit_signal"
        if not documents:
            status = "no_archived_license_documents"
        statuses[status] += 1
        revisions = []
        for (url_commit, record_sha), group in sorted(
            data["revisions"].items(), key=lambda item: tuple(value or "" for value in item[0])
        ):
            agrees = (url_commit is not None and record_sha is not None
                      and COMMIT.fullmatch(record_sha) is not None and url_commit == record_sha.lower())
            revisions.append({
                "url_commit": url_commit, "record_sha": record_sha, "revision_agrees": agrees,
                **group,
                "license_urls_to_verify": [
                    f"https://github.com/{repo}/blob/{url_commit}/{quote(doc['repository_relative_path'])}"
                    for doc in documents if agrees and doc["repository_relative_path"]
                ],
            })
        report_rows.append({"repository": repo, "counts": data["counts"], "status": status,
                            "archive_license_documents": documents, "revisions": revisions})
    return {
        "purpose": "Repository inventory and unverified license leads. No approvals are issued.",
        "verification_required": VERIFY,
        "source_url_examples_per_revision": 3,
        "pickle": {"member": members[0], "protocol": 3, "opcodes": opcodes,
                   "structure": "dict[str, list[tuple[str, str]]]", "repositories": len(license_index)},
        "example_counts": totals,
        "repository_counts_by_status": statuses,
        "repositories": report_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != args.archive_sha256.lower():
            parser.error(f"Archive SHA-256 mismatch (actual {digest})")
        with ZipFile(stream) as archive:
            report = build_report(archive)
    report["archive_sha256"] = digest
    with args.report.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(f"Wrote {args.report} with {len(report['repositories'])} repositories")
    print(json.dumps(report["repository_counts_by_status"], sort_keys=True))


if __name__ == "__main__":
    main()
