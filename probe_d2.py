import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

source = Path("results/s_train_rows.jsonl")
rows = [json.loads(line) for line in source.read_text().splitlines()]
audit = json.loads(Path("results/d2_stop_audit.json").read_text())
score_manifest = json.loads(
    Path("results/d1_teacher_scores/manifest.json").read_text()
)
if hashlib.sha256(source.read_bytes()).hexdigest() != score_manifest["training_data_sha256"]:
    raise RuntimeError("Training data differs from the scored traces.")

audit_by_id = {row["task_id"]: row for row in audit["records"]}
model_id = score_manifest["student"]
revision = score_manifest["student_revision"]
close_id = score_manifest["close_token_id"]

tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    model_id, revision=revision, dtype=torch.bfloat16
).to("cuda").eval()

rollouts = {
    row["task_id"]: row
    for row in (
        json.loads(line)
        for line in Path("results/s_student_rollouts.jsonl").read_text().splitlines()
    )
}
newline_ids = tokenizer.encode("\n\n", add_special_tokens=False)
destination = Path("results/d2_probe_candidates.jsonl")

completed = set()
if destination.exists():
    for line in destination.read_text().splitlines():
        record = json.loads(line)
        completed.add((record["task_id"], record["prefix_tokens"]))

protocol = {
    "name": "Exploratory revised D2",
    "spacing": 64,
    "minimum_candidates": 4,
    "shortlist": "Teacher top three earlier-stop probabilities",
    "probability_floor": None,
    "answer_budget": 512,
    "decoding": "greedy",
    "student": model_id,
    "student_revision": revision,
    "training_data_sha256": score_manifest["training_data_sha256"],
    "reason_for_revision": "Zero eligible traces under the original probability floor",
}
Path("results/d2_revised_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

with destination.open("a", encoding="utf-8") as output:
    for row in rows:
        entry = audit_by_id[row["task_id"]]["spacing_64"]
        if entry["candidate_count"] < 4:
            continue

        for candidate in entry["top_three"]:
            position = candidate["prefix_tokens"]
            key = (row["task_id"], position)
            if key in completed:
                continue

            response_prefix = (
                row["response_ids"][:position] + [close_id] + newline_ids
            )
            input_ids = torch.tensor(
                [row["prompt_ids"] + response_prefix], device="cuda"
            )

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=512,
                    do_sample=False,
                )

            answer_ids = generated[0, input_ids.shape[1]:].tolist()
            original = rollouts[row["task_id"]]
            output.write(json.dumps({
                "task_id": row["task_id"],
                "prefix_tokens": position,
                "teacher_close_probability":
                    candidate["teacher_close_probability"],
                "prompt_ids": row["prompt_ids"],
                "response_ids": response_prefix + answer_ids,
                "answer": tokenizer.decode(
                    answer_ids, skip_special_tokens=True
                ),
                "test_imports": original["test_imports"],
                "tests": original["tests"],
            }) + "\n")
            output.flush()
            completed.add(key)
            print(
                f"Saved task {row['task_id']} at prefix {position}",
                flush=True,
            )

print(f"Saved {len(completed)} probe candidates to {destination}", flush=True)
