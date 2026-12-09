import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

source = Path("results/d2_train_rows.jsonl")
data_hash = hashlib.sha256(source.read_bytes()).hexdigest()
rows = [json.loads(line) for line in source.read_text().splitlines()]
s_manifest = json.loads(
    Path("results/S_adapter_2593999/run_manifest.json").read_text()
)
if [row["task_id"] for row in rows] != s_manifest["task_ids_in_order"]:
    raise RuntimeError("D2 task IDs or order differ from S.")

folder = Path("results/d2_teacher_scores")
folder.mkdir(exist_ok=True)
manifest_path = folder / "manifest.json"

teacher_id = "Qwen/Qwen3-8B"
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    if manifest["training_data_sha256"] != data_hash:
        raise RuntimeError("Existing teacher scores use different data.")
    teacher_revision = manifest["teacher_revision"]
else:
    teacher_revision = json.loads(Path("results/d1_teacher_scores/manifest.json").read_text())["teacher_revision"]

student_tokenizer = AutoTokenizer.from_pretrained(
    s_manifest["base_model"],
    revision=s_manifest["base_revision"],
)
teacher_tokenizer = AutoTokenizer.from_pretrained(
    teacher_id, revision=teacher_revision
)

if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
    raise RuntimeError("Teacher and student token IDs do not match.")
if student_tokenizer.all_special_tokens != teacher_tokenizer.all_special_tokens:
    raise RuntimeError("Special-token definitions differ.")

close_id = student_tokenizer.convert_tokens_to_ids("</think>")
manifest = {
    "teacher": teacher_id,
    "teacher_revision": teacher_revision,
    "student": s_manifest["base_model"],
    "student_revision": s_manifest["base_revision"],
    "training_data_sha256": data_hash,
    "task_ids_in_order": [row["task_id"] for row in rows],
    "close_token_id": close_id,
    "top_k_nonclose": 64,
    "temperature": 1.0,
    "dtype": "bfloat16",
    "bucket_definition": "64 highest-probability non-close tokens, close, tail",
}
manifest_path.write_text(json.dumps(manifest, indent=2))

model = AutoModelForCausalLM.from_pretrained(
    teacher_id,
    revision=teacher_revision,
    dtype=torch.bfloat16,
).to("cuda").eval()

for index, row in enumerate(rows, 1):
    destination = folder / f'{row["task_id"]}.pt'
    if destination.exists():
        print(f"Already scored {index}/66: task {row['task_id']}", flush=True)
        continue

    prompt = row["prompt_ids"]
    response = row["response_ids"]
    inputs = torch.tensor([prompt + response], device="cuda")

    with torch.inference_mode():
        # Position before each response token predicts that token.
        logits = model(input_ids=inputs, use_cache=False).logits
        response_logits = logits[0, len(prompt)-1:-1]
        if response_logits.shape[0] != len(response):
            raise RuntimeError("Response position alignment failed.")

        ids_parts = []
        logp_parts = []
        close_parts = []
        tail_parts = []

        for start in range(0, len(response), 32):
            logp = response_logits[start:start+32].float().log_softmax(-1)
            close_logp = logp[:, close_id].clone()
            logp[:, close_id] = -torch.inf

            top_logp, top_ids = logp.topk(64, dim=-1)
            logp.scatter_(1, top_ids, -torch.inf)
            tail_logp = torch.logsumexp(logp, dim=-1)

            mass = (
                top_logp.exp().sum(-1)
                + close_logp.exp()
                + tail_logp.exp()
            )
            if not torch.allclose(
                mass, torch.ones_like(mass), atol=2e-5, rtol=0
            ):
                raise RuntimeError("Teacher bucket probabilities do not sum to one.")

            ids_parts.append(top_ids.cpu())
            logp_parts.append(top_logp.cpu())
            close_parts.append(close_logp.cpu())
            tail_parts.append(tail_logp.cpu())

        scores = {
            "task_id": row["task_id"],
            "response_ids": response,
            "top_ids": torch.cat(ids_parts),
            "top_logp": torch.cat(logp_parts),
            "close_logp": torch.cat(close_parts),
            "tail_logp": torch.cat(tail_parts),
        }
        temporary = destination.with_suffix(".tmp")
        torch.save(scores, temporary)
        temporary.replace(destination)
        del logits, response_logits

    print(f"Scored {index}/66: task {row['task_id']}", flush=True)

print("D2 teacher scoring complete: 66 traces", flush=True)
