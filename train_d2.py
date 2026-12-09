import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch
from huggingface_hub import model_info
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

source = Path("results/d2_train_rows.jsonl")
rows = [json.loads(line) for line in source.read_text().splitlines()]
if len(rows) != 66 or len({r["task_id"] for r in rows}) != 66:
    raise SystemExit("Expected 66 unique verified student traces.")


score_folder = Path("results/d2_teacher_scores")
teacher_manifest = json.loads(
    (score_folder / "manifest.json").read_text()
)
s_manifest = json.loads(
    Path("results/S_adapter_2593999/run_manifest.json").read_text()
)
actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()

if [r["task_id"] for r in rows] != s_manifest["task_ids_in_order"]:
    raise RuntimeError("D2 task IDs or order differ from S.")
if actual_hash != teacher_manifest["training_data_sha256"]:
    raise RuntimeError("Teacher scores use different training data.")
if [r["task_id"] for r in rows] != teacher_manifest["task_ids_in_order"]:
    raise RuntimeError("Teacher scoring order does not match S.")
if s_manifest["base_revision"] != teacher_manifest["student_revision"]:
    raise RuntimeError("Student revisions do not match.")
for row in rows:
    if not (score_folder / f'{row["task_id"]}.pt').is_file():
        raise RuntimeError(f'Missing teacher scores for {row["task_id"]}')

model_id = "Qwen/Qwen3-4B-Thinking-2507"
revision = s_manifest["base_revision"]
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
    scores = torch.load(
        score_folder / f'{row["task_id"]}.pt',
        map_location="cpu",
        weights_only=True,
    )
    if scores["response_ids"] != response:
        raise RuntimeError("Teacher scores do not match the response tokens.")

    output = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=False,
    )
    predictions = output.logits[0, len(prompt)-1:-1]
    if predictions.shape[0] != len(response):
        raise RuntimeError("Response position alignment failed.")

    ce_sum = predictions.new_zeros((), dtype=torch.float32)
    kl_sum = predictions.new_zeros((), dtype=torch.float32)

    for start in range(0, len(response), 32):
        stop = start + 32
        logits = predictions[start:stop].float()
        targets = inputs[0, len(prompt)+start:len(prompt)+stop]
        ce_sum = ce_sum + torch.nn.functional.cross_entropy(
            logits, targets, reduction="sum"
        )

        student_logp = logits.log_softmax(-1)
        top_ids = scores["top_ids"][start:stop].to("cuda")
        teacher_top = scores["top_logp"][start:stop].to("cuda")
        teacher_close = scores["close_logp"][start:stop].to("cuda")
        teacher_tail = scores["tail_logp"][start:stop].to("cuda")

        student_top = student_logp.gather(1, top_ids)
        student_close = student_logp[:, close_id]

        tail_mask = torch.zeros_like(student_logp, dtype=torch.bool)
        tail_mask.scatter_(1, top_ids, True)
        tail_mask[:, close_id] = True
        student_tail = student_logp.masked_fill(
            tail_mask, -torch.inf
        ).logsumexp(-1)

        per_token_kl = (
            (teacher_top.exp() * (teacher_top - student_top)).sum(-1)
            + teacher_close.exp() * (teacher_close - student_close)
            + teacher_tail.exp() * (teacher_tail - student_tail)
        )
        kl_sum = kl_sum + per_token_kl.sum()

    ce_loss = ce_sum / len(response)
    kl_loss = kl_sum / len(response)
    loss = 0.75 * ce_loss + 0.25 * kl_loss
    print(
        f"CE={ce_loss.item():.4f} KL={kl_loss.item():.4f}",
        flush=True,
    )
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss at step {step}")

    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        parameters, 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    losses.append(loss.item())
    print(
        f"Step {step}/66 | task {row['task_id']} | revised D2 loss {loss.item():.4f}",
        flush=True,
    )

destination = Path("results") / f'D2_revised_adapter_{os.environ["SLURM_JOB_ID"]}'
destination.mkdir(exist_ok=False)
model.save_pretrained(destination)
tokenizer.save_pretrained(destination)

manifest = {
    "arm": "D2_revised",
    "loss": "0.75 CE + 0.25 bucketed forward KL, temperature 1",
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
    "teacher_scoring_manifest": teacher_manifest,
    "d2_selection": json.loads(Path("results/d2_selection.json").read_text()),
    "d2_protocol": json.loads(Path("results/d2_revised_protocol.json").read_text()),
    "step_losses": losses,
    "versions": {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "peft")
    },
}
(destination / "run_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)
print(f"Saved revised D2 adapter to {destination}", flush=True)
print(f"Mean training revised D2 loss: {sum(losses) / len(losses):.4f}", flush=True)
