# Released model adapters (Hugging Face)

All adapters are LoRA adapters (PEFT) for the 4-bit (NF4) student `Qwen/Qwen3.8-27B` at revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. No base weights are duplicated.

| Repository | Contents | Release revision |
|---|---|---|
| [`MOHDMUBASHIR/ULTRON-27B-S`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-S) | **S** (verified self-training) of the registered study: final adapters of seed pairs 0, 1 and 2 at step 295 (`pair-N/adapter-step000295/`) | `d3243120642ef618445bff7becd5c3bffc3bac55` |
| [`MOHDMUBASHIR/ULTRON-27B-D1`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D1) | **D1** (teacher distillation, λ = 0.75) of the registered study: final adapters of seed pairs 0 and 1 at step 295 | `fad7f10558a8958bd65e6f53d98d6a0ba1e1cb1a` |
| [`MOHDMUBASHIR/ULTRON-27B-D2`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2) | **D2-pilot** final adapter (step 295) and its final resumable checkpoint | `f5e4cd27fc8edcea07ecabee2594eb500f6388d7` |
| [`MOHDMUBASHIR/ULTRON-Pilot-Models`](https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models) | pilot and engineering runs: C1 training pilot (S, D1, replay-D1), re-pilot (S, D1, replay-D1), H4 arms A/B; final adapters and final resumable checkpoints | `d54d9eb3d990c678e15763a670c381e278cc85c7` |
| [`MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters) | every saved intermediate adapter of the runs above (41 adapters); optimizer checkpoints not included | `a355551ac53d39a5756c4800aab52a4ddfcd5e69` |

**S and D1** were released on 2026-12-06. Each file equals the original on the training cluster (sha256, checked before
and after upload), and both repositories were verified by anonymous download. Not released:
- the D1 run of seed pair 2, which ended before its final step;
- optimizer checkpoints;
- intermediate adapters;
- logs and run records of these runs.

The registered (K = 2) evaluation of these adapters was **not completed**; their model cards report no outcome.

## Training configuration of the S and D1 adapters
From the study's shared hyper-parameter file (sha256 `e344ef19…`) and the trainer's fixed settings:

| Setting | S | D1 |
|---|---|---|
| Loss | cross-entropy only (no teacher term) | 0.75 CE + 0.25 bucketed KL (top-64, exact `</think>` bucket, tail) |
| Optimiser | peak lr 1e-5, cosine decay over 295 updates, no warm-up, AdamW, gradient clip 1.0 | same |
| Steps and batching | 295 updates, one epoch, micro-batch 1 | same |
| LoRA | r 16, α 32, dropout 0, all linear layers | same |
| Base and precision | NF4 double-quantised base, BF16 compute, deterministic mode | same |
| Seed pairs released | 0, 1, 2 | 0, 1 |

## Training configuration of the D2-pilot adapter
Read from the checkpoint's stored config:

| Setting | Value |
|---|---|
| Trainer arm | D1 |
| λ | 0.75, so the loss is 0.75 CE + 0.25 bucketed KL |
| τ | 1 |
| `close_weight` | 4/3, applied to the CE weight of the `</think>` target |
| Optimiser | lr 1e-5, AdamW β (0.9, 0.999), no weight decay, no warm-up |
| Steps and batching | 295 steps, one epoch, micro-batch 1, accumulation 1 |
| Gradient clip | 1.0 |
| Seed | 0 |
| LoRA | r 16, α 32, dropout 0, all linear layers |
| Base and precision | NF4 base, BF16 autocast, deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) |
| Placement | two GPUs, host-staged (`split2h`) |

The S pilot runs use arm S (λ = 1, no teacher term) with the same optimiser settings.

## Load an adapter
```python
import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto")
model = PeftModel.from_pretrained(
    base, "MOHDMUBASHIR/ULTRON-27B-D2",
    subfolder="d2pilot-run-p81/D2PILOT/export/d2pilot-p81-pair0/adapter-step000295",
    revision="f5e4cd27fc8edcea07ecabee2594eb500f6388d7")
# S or D1: e.g. "MOHDMUBASHIR/ULTRON-27B-S", subfolder="pair-0/adapter-step000295",
#              revision="d3243120642ef618445bff7becd5c3bffc3bac55"
```

**Pass the base model explicitly.** Each `adapter_config.json` is byte-identical to the original, so its
`base_model_name_or_path` is a cluster path.

## Verify a download
Every repository has a `MANIFEST.tsv`. In the D2, Pilot and Intermediate repositories its columns are: original path,
sha256, bytes, path in repo or alias. To check the files you downloaded:

```bash
awk -F'\t' 'NR>1{print $2"  "$4}' MANIFEST.tsv | shasum -a 256 -c --ignore-missing
```
In the S and D1 repositories the columns are `path_in_repo`, `bytes`, `sha256` and `original_turing_path`:
```bash
awk -F'\t' 'NR>1{print $3"  "$1}' MANIFEST.tsv | shasum -a 256 -c --ignore-missing
```

## Licences
- **Student-derived parts:** Apache-2.0.
- **S adapters:** trained without the teacher; student-derived parts Apache-2.0. The repository also carries the
  teacher's notice, as every ULTRON release repository does.
- **Distillation adapters (D1, D2-pilot, replay and H4 arms):** also derivative works of the teacher
  `Qwen/Qwen3.8-Flash-Next-FP8` (revision `236dfdf285828023ca3bcd3f37366c58a3469b13`). The Qwen community licence
  1.0 therefore applies; its notice is in each repository's `NOTICE-teacher-LICENSE.txt`.
