"""Join local prompt manifests with archived teacher generations into train/validation JSONL."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

PILOT_MANIFEST_SHA256 = "d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f"


def index_records(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not task_id.strip() or task_id in records:
            raise ValueError(f"{path}: invalid or duplicate task ID {task_id!r}")
        records[task_id] = row
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def teacher_stop(generation, prompt):
    """Validate termination evidence and return a rejection reason, if any."""
    if "finish_reason" not in generation:
        if generation.get("eos_observed") is not True or generation.get("token_cap_reached") is not False:
            return "missing_eos_or_token_cap"
        return None

    settings = generation["generation_settings"]
    ids = generation["generated_token_ids"]
    cap = generation["max_new_tokens"]
    eos_ids = settings["eos_token_ids"]
    end_id = settings["assistant_end_token_id"]
    eos = bool(ids and ids[-1] in eos_ids)
    assistant_end = bool(ids and ids[-1] == end_id)
    reason = "eos" if eos else "length" if len(ids) == cap else "unexpected_stop"
    if (generation["prompt"] != prompt or not ids or len(ids) > cap
            or len(ids) != generation["generated_token_count_including_eos"]
            or settings["max_new_tokens"] != cap or settings["assistant_end_marker"] != "<|im_end|>"
            or end_id not in eos_ids or any(token in eos_ids for token in ids[:-1])
            or generation["eos_observed"] is not eos
            or generation["assistant_end_observed"] is not assistant_end
            or generation["token_cap_reached"] is not (len(ids) == cap)
            or generation["truncated"] is not (reason == "length")
            or generation["finish_reason"] != reason):
        raise ValueError(f"{generation['task_id']}: inconsistent teacher termination evidence")
    if reason == "length":
        return "truncated_token_limit"
    if not assistant_end:
        return "unexpected_stop" if not eos else "wrong_eos_marker"
    return None


def solution_rejection(tree, prompt):
    signature = re.search(r"^def ([A-Za-z_][A-Za-z_0-9]*)\(", prompt, re.M)
    if signature is None:
        raise ValueError("Expected a requested top-level Python function")
    matches = [node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name == signature[1]]
    if len(matches) != 1:
        return "missing_or_duplicate_requested_function"
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return "top_level_prose"
    for node in ast.walk(matches[0]):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
            return "placeholder_function"
        if isinstance(node, ast.Raise):
            exception = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exception, ast.Name) and exception.id == "NotImplementedError":
                return "placeholder_function"
    body = matches[0].body
    if all(isinstance(node, ast.Pass) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)) for node in body):
        return "placeholder_function"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "evaluation"):
        parser.add_argument(f"--{name}-manifest", type=Path, required=True)
    for name in ("train", "validation"):
        parser.add_argument(f"--{name}-raw", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    prepared, provenance = inspect_inputs(args)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    for split, rows in prepared.items():
        path = args.out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        provenance[split]["prepared_sha256"] = sha256(path.read_bytes())
    (args.out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(", ".join(f"{name}: {len(rows)} accepted" for name, rows in prepared.items()))


def inspect_inputs(args, *, require_usable=True):
    """Validate and filter both splits without writing files."""
    seen_ids, seen_prompts = set(), set()
    prepared = {}
    provenance = {}
    for split in ("evaluation", "train", "validation"):
        manifest = getattr(args, f"{split}_manifest")
        prompts = index_records(manifest)
        manifest_hash = sha256(manifest.read_bytes())
        if split == "evaluation" and (manifest_hash != PILOT_MANIFEST_SHA256 or len(prompts) != 20):
            raise ValueError("Supply the original 20-task MBPP+ pilot manifest as --evaluation-manifest")
        provenance[split] = {"manifest": str(manifest), "manifest_sha256": manifest_hash}
        for task_id, row in prompts.items():
            if set(row) != {"task_id", "prompt"} or not isinstance(row["prompt"], str):
                raise ValueError(f"{manifest}: invalid prompt record for {task_id}")
            normalized = " ".join(row["prompt"].split()).casefold()
            if not normalized or task_id in seen_ids or normalized in seen_prompts:
                raise ValueError(f"{manifest}: empty or overlapping task {task_id}")
            seen_ids.add(task_id)
            seen_prompts.add(normalized)
        if split == "evaluation":
            continue

        raw = getattr(args, f"{split}_raw")
        generations = index_records(raw)
        if generations.keys() != prompts.keys():
            raise ValueError(f"{raw}: task IDs must match the manifest exactly")
        accepted, rejected = [], {}
        for task_id, row in prompts.items():
            prompt = row["prompt"]
            generation = generations[task_id]
            if (generation.get("manifest_sha256") != manifest_hash
                    or generation.get("prompt_sha256") != sha256(prompt.encode("utf-8"))):
                raise ValueError(f"{raw}: provenance mismatch for {task_id}")
            if generation.get("status") != "success":
                if require_usable:
                    raise ValueError(f"{raw}: generation failed for {task_id}")
                rejected[task_id] = "generation_error"
                continue
            if reason := teacher_stop(generation, prompt):
                rejected[task_id] = reason
                continue
            solution = generation["generated_text"].strip("\r\n").rstrip()
            fence = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", solution, re.S | re.I)
            if fence:
                solution = fence[1]
            try:
                tree = ast.parse(solution)
                if "finish_reason" in generation:
                    compile(tree, "<teacher response>", "exec")
            except (SyntaxError, ValueError):
                rejected[task_id] = "invalid_python_syntax"
                continue
            if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body):
                rejected[task_id] = "missing_top_level_function"
                continue
            if "finish_reason" in generation and (reason := solution_rejection(tree, prompt)):
                rejected[task_id] = reason
                continue
            accepted.append({"task_id": task_id, "prompt": prompt, "completion": solution})
        if require_usable and not accepted:
            raise ValueError(f"{raw}: no usable teacher completions")
        prepared[split] = accepted
        provenance[split].update(raw=str(raw), raw_sha256=sha256(raw.read_bytes()),
                                 accepted=len(accepted), rejected=rejected)

    return prepared, provenance


if __name__ == "__main__":
    main()
