import ast
import json
from urllib.parse import urlencode
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

query = urlencode({
    "dataset": "google-research-datasets/mbpp",
    "config": "sanitized",
    "split": "train",
    "offset": 0,
    "length": 100,
})
with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as response:
    rows = [item["row"] for item in json.load(response)["rows"]]
if len(rows) != 100:
    raise RuntimeError(f"Expected 100 training problems, got {len(rows)}")

teacher = "Qwen/Qwen3-8B"
tokenizer = AutoTokenizer.from_pretrained(teacher)
model = AutoModelForCausalLM.from_pretrained(
    teacher, dtype=torch.bfloat16
).to("cuda").eval()

with open("results/teacher_candidates_v2.jsonl", "w", encoding="utf-8") as output:
    for row in rows:
        definitions = [
            node.name for node in ast.parse(row["code"]).body
            if isinstance(node, ast.FunctionDef)
        ]
        tested_names = {
            node.id
            for test in row["test_list"]
            for node in ast.walk(ast.parse(test))
            if isinstance(node, ast.Name)
        }
        names = [name for name in definitions if name in tested_names]
        if not names:
            print(f'Skipped task {row["task_id"]}: no tested function found', flush=True)
            continue

        prompt = (
            f'{row["prompt"]}\n'
            f'Use the function name(s) {", ".join(names)}. '
            "First explain the algorithm and relevant edge cases in at most 80 words. Then return the complete solution in one Python fenced code block. End after the code block."
        )
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=768, do_sample=False)
        answer = tokenizer.decode(
            tokens[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        output.write(json.dumps({
            "task_id": row["task_id"],
            "teacher": teacher,
            "prompt": prompt,
            "answer": answer,
            "test_imports": row["test_imports"],
            "tests": row["test_list"],
        }) + "\n")
        output.flush()
        print(f'Saved task {row["task_id"]}', flush=True)
