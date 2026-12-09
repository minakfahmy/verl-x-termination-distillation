import ast
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

query = urlencode({
    "dataset": "google-research-datasets/mbpp",
    "config": "sanitized",
    "split": "test",
    "offset": 12,
    "length": 24,
})
with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as response:
    rows = [item["row"] for item in json.load(response)["rows"]]
if len(rows) != 24:
    raise RuntimeError(f"Expected 24 test problems, got {len(rows)}")

train_ids = {
    json.loads(line)["task_id"]
    for line in Path("results/teacher_train_v2.jsonl").read_text().splitlines()
}
if train_ids.intersection(row["task_id"] for row in rows):
    raise RuntimeError("A training task appears in the test set")

model_id = "Qwen/Qwen3-4B-Thinking-2507"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16
).to("cuda").eval()
model = PeftModel.from_pretrained(base, "results/teacher_adapter_v2_2585947").eval()

close_id = tokenizer.convert_tokens_to_ids("</think>")
end_ids = model.generation_config.eos_token_id
end_ids = [end_ids] if isinstance(end_ids, int) else list(end_ids or [])
cue = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)

@torch.inference_mode()
def answer(prompt):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
    prompt_length = inputs["input_ids"].shape[1]

    reasoning = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        eos_token_id=end_ids + [close_id],
    )
    new_tokens = reasoning[0, prompt_length:]
    last_token = new_tokens[-1].item()
    natural = last_token == close_id

    if not natural and last_token in end_ids:
        return {"natural": False, "answer": ""}

    if not natural:
        reasoning = torch.cat([
            reasoning, torch.tensor([cue], device="cuda")
        ], dim=1)

    output = model.generate(
        input_ids=reasoning,
        attention_mask=torch.ones_like(reasoning),
        max_new_tokens=512,
        do_sample=False,
    )
    final_tokens = output[0, reasoning.shape[1]:]
    return {
        "natural": natural,
        "answer": tokenizer.decode(final_tokens, skip_special_tokens=True),
    }

destination = Path("results/development_v2.jsonl")
with destination.open("w", encoding="utf-8") as output:
    for row in rows:
        tested_names = {
            node.id
            for test in row["test_list"]
            for node in ast.walk(ast.parse(test))
            if isinstance(node, ast.Name)
        }
        names = [
            node.name for node in ast.parse(row["code"]).body
            if isinstance(node, ast.FunctionDef) and node.name in tested_names
        ]
        name_hint = f'Use the function name(s) {", ".join(names)}. ' if names else ""
        prompt = (
            f'{row["prompt"]}\n{ name_hint }'
            "Return only Python code in one fenced code block."
        )

        with model.disable_adapter():
            original = answer(prompt)
        trained = answer(prompt)

        print(
            f'Task {row["task_id"]} | original closed: {original["natural"]}'
            f' | trained closed: {trained["natural"]}'
        )
        output.write(json.dumps({
            "task_id": row["task_id"],
            "original": original,
            "trained": trained,
            "test_imports": row["test_imports"],
            "tests": row["test_list"],
        }) + "\n")
        output.flush()

print(f"Saved 24 paired results to {destination}")
