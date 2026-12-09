import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch
from huggingface_hub import model_info
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

source = Path("results/s_train_rows.jsonl")
rows = [json.loads(line) for line in source.read_text().splitlines()]
if len(rows) != 66 or len({r["task_id"] for r in rows}) != 66:
    raise SystemExit("Expected 66 unique verified student traces.")

model_id = "Qwen/Qwen3-4B-Thinking-2507"
revision = model_info(model_id).sha
seed = 0
torch.manual_seed(seed)

tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
close_id = tokenizer.convert_tokens_to_ids("</think>")
if close_id != 151668:
    raise RuntimeError("Closing token differs from the training data.")

base = AutoModelForCausalLM.from_pretrained(
    model_id,
    revision=revision,
    dtype=torch.bfloat16,
).to("cuda")

model = get_peft_model(base, LoraConfig(
    task_type="CAUSAL_LM",
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules="all-linear",
))
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
model.config.use_cache = False
model.train()
model.print_trainable_parameters()

parameters = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(parameters, lr=1e-4)
losses = []

for step, row in enumerate(rows, 1):
    prompt = row["prompt_ids"]
    response = row["response_ids"]
    if not prompt or not response:
        raise RuntimeError(f"Empty sequence in task {row['task_id']}")

    inputs = torch.tensor([prompt + response], device="cuda")
    labels = inputs.clone()
    labels[:, :len(prompt)] = -100

    optimizer.zero_grad(set_to_none=True)
    loss = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        labels=labels,
        use_cache=False,
    ).loss
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss at step {step}")

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        parameters, 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    losses.append(loss.item())
    print(
        f"Step {step}/66 | task {row['task_id']} | CE {loss.item():.4f}",
        flush=True,
    )

destination = Path("results") / f'S_adapter_{os.environ["SLURM_JOB_ID"]}'
destination.mkdir(exist_ok=False)
model.save_pretrained(destination)
tokenizer.save_pretrained(destination)

manifest = {
    "arm": "S",
    "loss": "Response-token cross-entropy on verified student rollouts",
    "base_model": model_id,
    "base_revision": revision,
    "training_data": str(source),
    "training_data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "task_ids_in_order": [row["task_id"] for row in rows],
    "epochs": 1,
    "updates": 66,
    "batch_size": 1,
    "seed": seed,
    "learning_rate": 1e-4,
    "optimizer": "AdamW",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "target_modules": "all-linear",
    "exact_training_replay_verified": False,
    "rollout_model_revision_recorded": False,
    "step_losses": losses,
    "versions": {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "peft")
    },
}
(destination / "run_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)
print(f"Saved S adapter to {destination}", flush=True)
print(f"Mean training CE: {sum(losses) / len(losses):.4f}", flush=True)
