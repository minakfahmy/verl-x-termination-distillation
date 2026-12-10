"""Plan and export reviewed CodeSearchNet v2 Python prompts using local files only."""

import argparse
import ast
from difflib import SequenceMatcher
import gzip
import json
from pathlib import Path
import re
import textwrap
import unicodedata
from zipfile import ZipFile

from prepare_data import PILOT_MANIFEST_SHA256, index_records, sha256


SOURCE = "https://s3.amazonaws.com/code-search-net/CodeSearchNet/v2/python.zip"
COUNTS = {"train": 200, "validation": 40}
SEED = "qwen-csn-v2-pilot-1"
PILOT_ASSERT_CALL = re.compile(r"(?m)^[ \t]*assert[ \t]+([^\W\d]\w*)[ \t]*\(")
PILOT_DEFINITION = re.compile(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+([^\W\d]\w*)[ \t]*\(")
PILOT_CODE_LINE = re.compile(r"^[ \t]*(?:assert\b|(?:async[ \t]+)?def\b)")
TASK_PREFIX = re.compile(r"^(?:write|implement|create) (?:a |the |this )?(?:python )?function(?: (?:to|that))?\b")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n"


def plan_bytes(plan):
    return (json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def words(value):
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return re.findall(r"[^\W_]+", value.casefold())


def pilot_entry_point(task_id, prompt):
    names = set(PILOT_ASSERT_CALL.findall(prompt) or PILOT_DEFINITION.findall(prompt))
    if len(names) != 1:
        detail = "none found" if not names else f"ambiguous names {', '.join(sorted(names))}"
        raise ValueError(f"{task_id}: cannot extract evaluation entry point ({detail})")
    return names.pop()


def description_words(value):
    return TASK_PREFIX.sub("", " ".join(words(value))).split()


def near_duplicate(left, right):
    if left == right:
        return True
    if not left or not right:
        return False
    left_terms, right_terms = set(left), set(right)
    if len(left_terms & right_terms) / len(left_terms | right_terms) >= 0.70:
        return True
    match = SequenceMatcher(None, left, right, autojunk=False)
    if match.ratio() >= 0.80:
        return True
    return match.find_longest_match().size >= max(6, 0.80 * min(len(left), len(right)))


def candidate(row):
    if row["language"] != "python" or not row["url"].startswith("https://github.com/"):
        return None
    try:
        tree = ast.parse(textwrap.dedent(row["code"]))
    except (SyntaxError, ValueError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    function = tree.body[0]
    if function.decorator_list or row["func_name"] != function.name or function.name.startswith("_"):
        return None
    if any(arg.arg in {"self", "cls"} for arg in ast.walk(function.args) if isinstance(arg, ast.arg)):
        return None
    description = ast.get_docstring(function) or ""
    if not 12 <= len(words(description)) <= 120 or len(description) > 1000:
        return None
    if re.search(r"(?m)^\s*(?:>>>|```|\.\.\s)|\bassert\b", description):
        return None
    signature = f"def {function.name}({ast.unparse(function.args)})"
    if function.returns is not None:
        signature += f" -> {ast.unparse(function.returns)}"
    if len(signature) > 140 or "\n" in signature:
        return None
    name = function.name
    function.body.pop(0)  # The docstring was read above.
    function.name = "function"
    solution_hash = sha256(ast.dump(function).encode("utf-8"))
    return {
        "task_id": "csn-python-v2-" + sha256(row["url"].encode("utf-8")),
        "prompt": f"Implement this Python function. Return only Python code.\n\n{signature}:\n\n{description}",
        "description": description,
        "name": name,
        "repo": row["repo"],
        "source_url": row["url"],
        "solution_ast_sha256": solution_hash,
    }


def read_candidates(archive, licenses):
    groups = {split: [] for split in COUNTS}
    with ZipFile(archive) as source:
        for split, partition in (("train", "train"), ("validation", "valid")):
            shards = sorted(name for name in source.namelist()
                            if re.search(rf"(?:^|/){partition}/[^/]+\.jsonl\.gz$", name))
            if not shards:
                raise ValueError(f"No CodeSearchNet shards for {partition}")
            for shard in shards:
                with source.open(shard) as compressed, gzip.GzipFile(fileobj=compressed) as rows:
                    for line in rows:
                        row = json.loads(line)
                        if row["repo"] in licenses:
                            item = candidate(row)
                            if item is not None:
                                groups[split].append(item)
    return groups


def select(groups, pilot, excluded):
    pilot_names = {tuple(words(pilot_entry_point(task_id, row["prompt"])))
                   for task_id, row in pilot.items()}
    pilot_words = [description_words("\n".join(line for line in row["prompt"].splitlines()
                                                if not PILOT_CODE_LINE.match(line)))
                   for row in pilot.values()]
    seen_ids = set(pilot) | set(excluded)
    seen_names = set(pilot_names)
    seen_solutions = set()
    seen_descriptions = list(pilot_words)
    train_repos = set()
    selected = {}
    for split, count in COUNTS.items():
        selected[split] = []
        ranked = sorted(groups[split], key=lambda item: (
            sha256(f"{SEED}:{item['task_id']}".encode()), encode(item)))
        for item in ranked:
            name = tuple(words(item["name"]))
            description = description_words(item["description"])
            if (item["task_id"] in seen_ids or name in seen_names
                    or item["repo"].casefold() in train_repos
                    or item["solution_ast_sha256"] in seen_solutions):
                continue
            if any(near_duplicate(description, prior) for prior in seen_descriptions):
                continue
            selected[split].append(item)
            seen_ids.add(item["task_id"])
            seen_names.add(name)
            seen_solutions.add(item["solution_ast_sha256"])
            seen_descriptions.append(description)
            if len(selected[split]) == count:
                break
        if len(selected[split]) != count:
            raise ValueError(f"{split}: found {len(selected[split])} eligible prompts, need {count}")
        train_repos.update(item["repo"].casefold() for item in selected[split])
    return selected


def manifest_bytes(items):
    return b"".join(encode({key: item[key] for key in ("task_id", "prompt")}) for item in items)


def export(out_dir, plan, approved_hash):
    if approved_hash != sha256(plan_bytes(plan)):
        raise ValueError("Approval must match the SHA-256 of the current review plan")
    manifests = {split: manifest_bytes(items) for split, items in plan["splits"].items()}
    out_dir.mkdir(parents=True, exist_ok=False)
    for split, data in manifests.items():
        (out_dir / f"{split}.jsonl").write_bytes(data)
    (out_dir / "provenance.json").write_bytes(encode({
        "review_plan_sha256": approved_hash,
        "manifest_sha256": {split: sha256(data) for split, data in manifests.items()},
        "plan": plan,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, help="JSON array of rejected CodeSearchNet task IDs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--review-plan", type=Path)
    mode.add_argument("--out-dir", type=Path)
    parser.add_argument("--approved-plan-sha256")
    args = parser.parse_args()
    if args.out_dir is not None and not args.approved_plan_sha256:
        parser.error("--out-dir requires --approved-plan-sha256")

    if sha256(args.evaluation_manifest.read_bytes()) != PILOT_MANIFEST_SHA256:
        raise ValueError("Supply the original 20-task MBPP+ pilot manifest")
    pilot = index_records(args.evaluation_manifest)
    if len(pilot) != 20 or any(set(row) != {"task_id", "prompt"}
                              or not isinstance(row["prompt"], str) or not row["prompt"].strip()
                              for row in pilot.values()):
        raise ValueError("Invalid original MBPP+ pilot manifest")
    archive_hash = sha256(args.archive.read_bytes())
    if archive_hash != args.archive_sha256:
        raise ValueError("CodeSearchNet archive SHA-256 mismatch")
    licenses = json.loads(args.licenses.read_bytes())
    if not isinstance(licenses, dict) or not licenses or any(
        not isinstance(evidence, str) or not evidence.strip() for evidence in licenses.values()
    ):
        raise ValueError("Licenses must map approved owner/repo keys to MIT license evidence")
    excluded = json.loads(args.exclude.read_bytes()) if args.exclude else []
    if not isinstance(excluded, list) or any(not isinstance(value, str) for value in excluded):
        raise ValueError("Exclusions must be a JSON array of task IDs")
    selected = select(read_candidates(args.archive, licenses), pilot, excluded)
    plan = {
        "source": SOURCE,
        "archive_sha256": archive_hash,
        "seed": SEED,
        "evaluation_manifest_sha256": PILOT_MANIFEST_SHA256,
        "evaluation_task_ids": sorted(pilot),
        "excluded_task_ids": sorted(set(excluded)),
        "mit_license_evidence": licenses,
        "splits": selected,
    }
    if args.review_plan is not None:
        data = plan_bytes(plan)
        with args.review_plan.open("xb") as handle:
            handle.write(data)
        print(f"Review plan SHA-256 {sha256(data)}")
    else:
        export(args.out_dir, plan, args.approved_plan_sha256)


if __name__ == "__main__":
    main()
