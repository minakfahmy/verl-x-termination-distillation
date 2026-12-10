# Qwen smoke v4 execution on Turing

## Completed and preserved

| Stage | Result supplied from Turing |
| --- | --- |
| Teacher, train | 2599771, COMPLETED, 8 raw outputs |
| Teacher, validation | 2599772, COMPLETED, 4 raw outputs |
| Prepared data | `distillation/data/smoke-v4-2599771-2599772` |
| Student LoRA | 2599785, COMPLETED/0:0, train CE 0.27946091230579223, validation CE 0.29524644315242765 |
| Artifacts | `distillation/runs/student-2599785/{adapter,merged}`, safetensors reported readable |
| Runtime | `.venv-kd-smoke` with Torch 2.6.0+cu124, Transformers 4.51.3, PEFT 0.15.2 and Accelerate 1.6.0 |
| Baseline MBPP+ | 20 original generations from 2528353, correctness pending |
| Distilled MBPP+ | 20 generations from direct Slurm job 2599850, correctness pending |

The older workflow provisioned PEFT, joined raw outputs and launched training. Those stages are complete. The teacher request had already been corrected on Turing to `gpu:1,gpumem:24G`. This workflow uses the existing environment and artifacts. Keep the pinned teacher revision `c03e6d358207e414f1eca0bb1891e29f1db0e242` and the [smoke attribution and notices](smoke-v4-attribution.md). The audit can be run directly from `audit-v4` using a co-located newer `prepare_data.py` and the parent `smoke_manifest.py`.

## Historical audit setup

**Windows PowerShell**, from the local project root. The user is already transferring `prepare_data.py` to `audit-v4`. Do not copy it to the Turing parent folder.

```powershell
Set-Location -LiteralPath 'C:\Users\sandh\qwen-distillation'
```

**Windows PowerShell**

```powershell
scp .\distillation\check_smoke_run.py .\distillation\compare_smoke.py 'smaheshwari@turing.wpi.edu:/scratch/smaheshwari/sandhia-qwen/distillation/audit-v4/'
```

**Windows PowerShell**. Transfer `smoke_manifest.py` separately only if the parent copy is absent or lacks v4 support. Keep the original Turing `distillation/prepare_data.py` and the existing attribution records in place.

```powershell
ssh smaheshwari@turing.wpi.edu
```

## Step 2. Audit the completed jobs

**Turing Bash**

```bash
cd /scratch/smaheshwari/sandhia-qwen
```

**Turing Bash**. Set the approved review SHA from the actual approval record, especially if Turing normalized line endings. Set `BASE_PYTHON` to the existing verified inference interpreter before Step 3. The audit itself uses the existing student venv.

```bash
set -euo pipefail
audit_python="$PWD/.venv-kd-smoke/bin/python"
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
export KD_STUDENT_DIR="$PWD/models/Qwen2.5-Coder-1.5B-Instruct"
data=distillation/data/smoke-v4-2599771-2599772
read -r -p 'Approved Turing v4 review SHA-256: ' APPROVED_REVIEW_SHA256
```

**Turing Bash**

```bash
"$audit_python" -B distillation/audit-v4/check_smoke_run.py teacher \
  --review distillation/smoke-subset-review-v4.md --review-sha256 "$APPROVED_REVIEW_SHA256" \
  --pilot "$pilot" --teacher-dir "$(cat distillation/runs/teacher-2599771/teacher-path.txt)" \
  --train-job 2599771 --validation-job 2599772 > distillation/audit-v4/teacher-2599771-2599772.json
```

Confirm the archived teacher path is within the previously verified pinned snapshot. The checker compares both teacher paths against the argument. Read the audit JSON for filtering, EOS, cap hits and hashes.

**Turing Bash**

```bash
"$audit_python" -B distillation/audit-v4/check_smoke_run.py student --job 2599785 \
  --student-dir "$KD_STUDENT_DIR" --data-dir "$data" --config distillation/config.json \
  --teacher-audit distillation/audit-v4/teacher-2599771-2599772.json \
  > distillation/audit-v4/student-2599785.json
```

This compares the completed prepared hashes and provenance with the audited teacher data and checks finite losses, LoRA and merged safetensors structure and saved tokenizer files. If the repository config differs from the recorded job config, use the exact archived job config as the `--config` input, leaving the original untouched. Header checks establish file structure; generation will test model loading.

## Current handoff

Both inference arms already completed. The next work is read-only paired-input validation, separate authorized scoring and the final comparison. Use [the current scoring handoff](smoke-v4-scoring.md) and [the research report](final-smoke-report.md). Preserve the original outputs and completed artifacts. The larger 200/40 experiment remains incomplete.
