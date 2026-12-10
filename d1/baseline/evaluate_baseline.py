#!/usr/bin/env python3
"""Generate baseline responses for an explicitly approved task manifest.

Requires authorized GPU Slurm job and installed dependencies. No generated code
is executed. This does NOT score correctness or claim pass@1.

Input JSONL: {"task_id":"dev-001","prompt":"Write ..."}
Output JSONL: per-task raw outputs, token counts, end-token behavior and timing.
Uses BF16 to match the verified working Qwen smoke test (job 2528025).
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import hashlib
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time


def termination_metadata(ids, eos_set, assistant_end_id, cap):
    last_id = ids[-1] if ids else None
    if last_id in eos_set:
        reason = "eos"
    elif len(ids) == cap:
        reason = "length"
    else:
        reason = "unexpected_stop"
    return {
        "finish_reason": reason,
        "assistant_end_observed": last_id == assistant_end_id,
        "truncated": reason == "length",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="Approved, public/nonprotected development task JSONL")
    p.add_argument("--out", type=Path, required=True, help="New output .jsonl path")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--teacher-metadata", action="store_true")
    args = p.parse_args()
    if not (1 <= args.max_new_tokens <= 1024):
        p.error("max-new-tokens must be between 1 and 1024")
    if not os.getenv("SLURM_JOB_ID"):
        p.error("Generation requires an authorized Slurm job")
    if not args.model_dir.is_dir():
        p.error("model dir missing")
    if not args.manifest.is_file():
        p.error("manifest missing")
    if args.out.exists():
        p.error("refusing to overwrite existing output")
    if args.out.resolve() == args.manifest.resolve():
        p.error("output cannot overwrite manifest")
    # Require a manifest with no test snippets or hidden data. Human approval is
    # still necessary; this check is not a substitute for authorization.
    tasks = []
    seen = set()
    with args.manifest.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != {"task_id", "prompt"}:
                raise ValueError(f"line {line_no}: expected only task_id and prompt")
            tid, prompt = row["task_id"], row["prompt"]
            if not isinstance(tid, str) or not tid or tid in seen:
                raise ValueError(f"line {line_no}: invalid/duplicate task_id")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"line {line_no}: missing prompt")
            seen.add(tid)
            tasks.append((tid, prompt))
    if not tasks:
        raise ValueError("Approved manifest is empty")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor
    if sys.version_info[:3] != (3, 12, 3) or torch.__version__ != "2.6.0+cu124":
        raise RuntimeError("Unexpected Python/PyTorch environment")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one authorized CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Authorized GPU does not report BF16 support")
    torch.manual_seed(541)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval()
    actual_dtype = str(next(model.parameters()).dtype)
    if actual_dtype != "torch.bfloat16":
        raise RuntimeError(f"Unexpected model parameter dtype: {actual_dtype}")
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    if eos is None:
        raise RuntimeError("Missing EOS")
    eos_set = set(eos if isinstance(eos, list) else [eos])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else next(iter(eos_set))
    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
        eos_token_id=eos, pad_token_id=pad, use_cache=True
    )
    teacher_settings = {}
    if args.teacher_metadata:
        marker = "<|im_end|>"
        assistant_end_id = tokenizer.convert_tokens_to_ids(marker)
        if (marker not in tokenizer.all_special_tokens or assistant_end_id not in eos_set
                or tokenizer.eos_token_id != assistant_end_id):
            raise RuntimeError("Expected Qwen assistant end marker among model EOS IDs")
        teacher_settings = {
            "model_dir": str(args.model_dir.resolve()),
            "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "generation_settings": {
                "max_new_tokens": args.max_new_tokens, "do_sample": False, "num_beams": 1,
                "use_cache": True, "seed": 541, "attention_implementation": "eager",
                "eos_token_ids": sorted(eos_set), "pad_token_id": pad,
                "assistant_end_marker": marker, "assistant_end_token_id": assistant_end_id,
                "torch": torch.__version__, "transformers": version("transformers"),
            },
        }
    class RejectNonfiniteLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite generation logits detected; refusing output")
            return scores

    logits_guard = RejectNonfiniteLogits()
    manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mode ensures no replacement on concurrent submissions.
    with args.out.open("x", encoding="utf-8") as out:
        for task_id, task_prompt in tasks:
            messages = [{"role": "user", "content": task_prompt}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(device)
            prompt_len = inputs["input_ids"].shape[1]
            base_record = {
                "task_id": task_id,
                "manifest_sha256": manifest_sha256,
                "prompt_sha256": hashlib.sha256(task_prompt.encode("utf-8")).hexdigest(),
                "model_parameter_dtype": actual_dtype,
                "max_new_tokens": args.max_new_tokens,
                "decoding": "greedy",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            }
            if args.teacher_metadata:
                base_record.update(teacher_settings, prompt=task_prompt, prompt_token_count=prompt_len)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            try:
                with torch.inference_mode():
                    result = model.generate(
                        **inputs,
                        generation_config=gen_config,
                        logits_processor=[logits_guard],
                    )
                torch.cuda.synchronize(device)
                duration = time.perf_counter() - start
                ids = result[0, prompt_len:].tolist()
                item = {
                    **base_record,
                    "status": "success",
                    "generated_text": tokenizer.decode(ids, skip_special_tokens=True),
                    "generated_token_ids": ids,
                    "generated_token_count_including_eos": len(ids),
                    "eos_observed": bool(ids and ids[-1] in eos_set),
                    "token_cap_reached": len(ids) >= args.max_new_tokens,
                    "generation_seconds": round(duration, 6),
                }
                if args.teacher_metadata:
                    item.update(termination_metadata(ids, eos_set, assistant_end_id, args.max_new_tokens))
            except Exception:
                item = {
                    **base_record,
                    "status": "generation_error",
                    "error_traceback": traceback.format_exc(),
                }
                if args.teacher_metadata:
                    item.update(finish_reason="generation_error", assistant_end_observed=None, truncated=None)
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                out.flush()
                raise  # Keep a nonzero Slurm exit; partial output cannot be finalized.
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            out.flush()
    print(f"Wrote {len(tasks)} raw generations to {args.out}; correctness NOT evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
