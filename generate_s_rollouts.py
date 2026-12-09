import ast
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

destination = Path("results/s_student_rollouts.jsonl")
if destination.exists():
    raise SystemExit(
        "Student rollout file already exists. Check it before restarting."
    )

query = urlencode({
    "dataset": "google-research-datasets/mbpp",
    "config": "sanitized",
    "split": "train",
    "offset": 0,
    "length": 100,
})
with urlopen(
    f"https://datasets-server.huggingface.co/rows?{query}", timeout=60
) as response:
    rows = [item["row"] for item in json.load(response)["rows"]]

if len(rows) != 100:
    raise RuntimeError(f"Expected 100 training problems, got {len(rows)}")

Path("results/s_training_tasks.json").write_text(json.dumps(rows, indent=2))

model_id = "Qwen/Qwen3-4B-Thinking-2507"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16
).to("cuda").eval()

close_id = tokenizer.convert_tokens_to_ids("</think>")
end_ids = model.generation_config.eos_token_id
end_ids = [end_ids] if isinstance(end_ids, int) else list(end_ids or [])

with destination.open("w", encoding="utf-8") as output:
    for row in rows:
        tested_names = {
            node.id
            for test in row["test_list"]
            for node in ast.walk(ast.parse(test))
            if isinstance(node, ast.Name)
        }
        names = [
            node.name
            for node in ast.parse(row["code"]).body
            if isinstance(node, ast.FunctionDef) and node.name in tested_names
        ]
        hint = f'Use the function name(s) {", ".join(names)}. ' if names else ""
        prompt = (
            row["prompt"] + "\n" + hint
            + "Return only Python code in one fenced code block."
        )
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(
            chat, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        prompt_length = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            sequence = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                eos_token_id=end_ids + [close_id],
            )
            reasoning_ids = sequence[0, prompt_length:].tolist()
            natural = reasoning_ids[-1] == close_id
            ended = reasoning_ids[-1] in end_ids and not natural

            answer_ids = []
            if not ended:
                if not natural:
                    cue = tokenizer.encode(
                        "\n</think>\n\n", add_special_tokens=False
                    )
                    sequence = torch.cat([
                        sequence,
                        torch.tensor([cue], device="cuda"),
                    ], dim=1)

                answer_sequence = model.generate(
                    input_ids=sequence,
                    attention_mask=torch.ones_like(sequence),
                    max_new_tokens=512,
                    do_sample=False,
                )
                answer_ids = answer_sequence[0, sequence.shape[1]:].tolist()

        output.write(json.dumps({
            "task_id": row["task_id"],
            "student": model_id,
            "student_revision": getattr(model.config, "_commit_hash", None),
            "prompt": prompt,
            "prompt_ids": inputs["input_ids"][0].tolist(),
            "reasoning_ids": reasoning_ids,
            "answer_ids": answer_ids,
            "natural": natural,
            "ended_without_close": ended,
            "answer": tokenizer.decode(
                answer_ids, skip_special_tokens=True
            ),
            "test_imports": row["test_imports"],
            "tests": row["test_list"],
        }) + "\n")
        output.flush()
        print(
            f'Saved training task {row["task_id"]}, natural={natural}',
            flush=True,
        )

print(f"Saved 100 student rollouts to {destination}")
