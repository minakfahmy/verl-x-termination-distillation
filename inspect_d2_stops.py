import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

rows = [
    json.loads(line)
    for line in Path("results/s_train_rows.jsonl").read_text().splitlines()
]
score_folder = Path("results/d1_teacher_scores")
manifest = json.loads((score_folder / "manifest.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(
    manifest["student"],
    revision=manifest["student_revision"],
)
close_id = manifest["close_token_id"]
threshold = 0.001

def candidates(response, stop, spacing):
    positions = []
    previous = 0
    for position in range(1, stop):
        token_text = tokenizer.decode(
            [response[position - 1]],
            skip_special_tokens=False,
        )
        if position - previous >= spacing and token_text.endswith("\n"):
            positions.append(position)
            previous = position
    return positions

records = []
for row in rows:
    response = row["response_ids"]
    if close_id not in response:
        raise RuntimeError(f"No closing token in task {row['task_id']}")
    stop = response.index(close_id)

    scores = torch.load(
        score_folder / f'{row["task_id"]}.pt',
        map_location="cpu",
        weights_only=True,
    )
    if scores["response_ids"] != response:
        raise RuntimeError("Teacher scores differ from saved training tokens.")

    record = {
        "task_id": row["task_id"],
        "reasoning_tokens": stop,
        "synthetic_close": row["synthetic_close"],
    }

    for spacing in (256, 64):
        positions = candidates(response, stop, spacing)
        ranked = sorted(
            [
                {
                    "prefix_tokens": position,
                    "teacher_close_probability":
                        scores["close_logp"][position].exp().item(),
                }
                for position in positions
            ],
            key=lambda item: item["teacher_close_probability"],
            reverse=True,
        )
        best = ranked[0]["teacher_close_probability"] if ranked else 0.0
        record[f"spacing_{spacing}"] = {
            "candidate_count": len(positions),
            "best_close_probability": best,
            "eligible": len(positions) >= 4 and best >= threshold,
            "top_three": ranked[:3],
        }

    records.append(record)

destination = Path("results/d2_stop_audit.json")
destination.write_text(json.dumps({
    "threshold": threshold,
    "minimum_candidates": 4,
    "candidate_rule": "Token-aligned newline endings before the closing token",
    "records": records,
}, indent=2))

print(f"Reviewed {len(records)} training traces")
for spacing in (256, 64):
    key = f"spacing_{spacing}"
    enough = sum(r[key]["candidate_count"] >= 4 for r in records)
    eligible = sum(r[key]["eligible"] for r in records)
    best = max(r[key]["best_close_probability"] for r in records)
    print(f"Spacing {spacing}:")
    print(f"  Traces with at least four candidates: {enough}")
    print(f"  Eligible at probability >= {threshold}: {eligible}")
    print(f"  Highest earlier-stop probability: {best:.6g}")

print(f"Saved audit to {destination}")
