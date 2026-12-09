import json
import os
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen3-4B-Thinking-2507"
rows = [
    json.loads(line)
    for line in Path("results/teacher_train_v2.jsonl").read_text().splitlines()
]
if len(rows) != 60:
    raise SystemExit(f"Expected 60 training examples, found {len(rows)}")

torch.manual_seed(42)
rng = random.Random(42)
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16
).to("cuda")

model = get_peft_model(base, LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
))
model.train()
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-4)

examples = []
for row in rows:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"].split(" First explain the algorithm", 1)[0] + " Return only Python code in one fenced code block."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(
        row["reasoning"] + "\n</think>\n\n" + row["answer"] + "<|im_end|>",
        add_special_tokens=False,
    )
    examples.append((prompt_ids, answer_ids))

for epoch in range(1, 4):
    rng.shuffle(examples)
    total_loss = 0.0

    for prompt_ids, answer_ids in examples:
        inputs = torch.tensor([prompt_ids + answer_ids], device="cuda")
        labels = torch.tensor(
            [[-100] * len(prompt_ids) + answer_ids], device="cuda"
        )
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss in epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch}/3 | mean training loss {total_loss / len(examples):.4f}")

destination = Path("results") / f'teacher_adapter_v2_{os.environ["SLURM_JOB_ID"]}'
model.save_pretrained(destination)
print(f"Saved adapter to {destination}")
