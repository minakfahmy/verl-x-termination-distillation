"""Train a local Qwen student on prepared teacher responses and export a merged checkpoint."""

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random

from prepare_data import PILOT_MANIFEST_SHA256, index_records, sha256


def encode_row(tokenizer, row):
    user = [{"role": "user", "content": row["prompt"]}]
    assistant = {"role": "assistant", "content": row["completion"]}
    prompt = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(user + [assistant], tokenize=True)
    if full[:len(prompt)] != prompt:
        raise ValueError(f"{row['task_id']}: unexpected Qwen chat template boundary")
    tail = full[len(prompt):]
    eos = tokenizer.eos_token_id
    if eos is None or tail.count(eos) != 1 or tail.index(eos) == 0:
        raise ValueError(f"{row['task_id']}: expected completion followed by one EOS")
    completion = tail[:tail.index(eos) + 1]
    return prompt + completion, [-100] * len(prompt) + completion, len(completion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "student-dir", "data-dir", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("QWEN_DISTILLATION_APPROVED") != "YES" or not os.environ.get("SLURM_JOB_ID"):
        parser.error("Training requires an approved Slurm allocation")
    if not args.student_dir.is_dir() or args.out_dir.exists():
        parser.error("Supply a local student checkpoint and a new output directory")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    provenance = json.loads((args.data_dir / "provenance.json").read_text(encoding="utf-8"))
    if provenance["evaluation"]["manifest_sha256"] != PILOT_MANIFEST_SHA256:
        parser.error("Expected data prepared against the original MBPP+ pilot manifest")
    max_length = config["max_seq_length"]
    epochs = config["epochs"]
    accumulation = config["gradient_accumulation_steps"]
    if not (max_length >= 2 and epochs >= 1 and accumulation >= 1):
        parser.error("Invalid sequence length, epoch count, or accumulation setting")

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected exactly one BF16-capable CUDA GPU")
    torch.manual_seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(config["seed"])
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.student_dir, local_files_only=True, trust_remote_code=False)
    splits, data_hashes, skipped = {}, {}, {}
    for split in ("train", "validation"):
        path = args.data_dir / f"{split}.jsonl"
        data_hashes[split] = sha256(path.read_bytes())
        if data_hashes[split] != provenance[split]["prepared_sha256"]:
            raise ValueError(f"{path}: data differs from the preparation record")
        splits[split], skipped[split] = [], []
        for task_id, row in index_records(path).items():
            example = encode_row(tokenizer, row)
            if len(example[0]) > max_length:
                skipped[split].append(task_id)
                continue
            splits[split].append(example)
        if not splits[split]:
            raise ValueError(f"No examples fit the sequence cap in {split}")

    model = AutoModelForCausalLM.from_pretrained(
        args.student_dir, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])

    def example_loss(example):
        ids, labels, _ = example
        loss = model(input_ids=torch.tensor([ids], device=device),
                     labels=torch.tensor([labels], device=device), use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training or validation loss")
        return loss

    args.out_dir.mkdir(parents=True, exist_ok=False)
    history = []
    train = splits["train"]
    for epoch in range(1, epochs + 1):
        rng.shuffle(train)
        model.train()
        loss_total = 0.0
        for start in range(0, len(train), accumulation):
            batch = train[start:start + accumulation]
            token_count = sum(example[2] for example in batch)
            optimizer.zero_grad(set_to_none=True)
            for example in batch:
                loss = example_loss(example)
                loss_total += loss.item() * example[2]
                (loss * (example[2] / token_count)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        validation = splits["validation"]
        with torch.inference_mode():
            val_loss = sum(example_loss(item).item() * item[2] for item in validation)
        metrics = {"epoch": epoch, "train_ce": loss_total / sum(item[2] for item in train),
                   "validation_ce": val_loss / sum(item[2] for item in validation)}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise RuntimeError("Nonfinite epoch metrics")
        print(json.dumps(metrics), flush=True)
        history.append(metrics)

    model.save_pretrained(args.out_dir / "adapter", safe_serialization=True)
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(args.out_dir / "merged", safe_serialization=True)
    tokenizer.save_pretrained(args.out_dir / "merged")
    metadata = {"config": config, "student_checkpoint": str(args.student_dir.resolve()),
                "data_sha256": data_hashes, "data_provenance": provenance, "overlength_ids": skipped,
                "examples": {name: len(rows) for name, rows in splits.items()}, "history": history,
                "slurm_job_id": os.environ["SLURM_JOB_ID"], "gpu": torch.cuda.get_device_name(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "versions": {name: version(name) for name in ("torch", "transformers", "peft")}}
    (args.out_dir / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
