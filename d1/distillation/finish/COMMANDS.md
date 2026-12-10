# Full 200/40 execution commands

Run the Windows commands from the local project root. Each Turing block runs from the Turing project root in the same Bash session. Preserve logs and receipts. No full job has been submitted.

## Windows PowerShell

The signed v3 approval and exports already exist. The approval and export commands below record how they were produced.

```powershell
Get-FileHash distillation/manifests/full-200-40/*.jsonl,distillation/manifests/full-200-40/provenance.json
```

After genuine sign-off:

```powershell
py -3.12 -B distillation/finish/review_batches.py apply --version v3 --attestation distillation/full-dataset-review/final-approval-v3/batch-attestation.json --out distillation/finish/full-approval.json
```

```powershell
py -3.12 -B distillation/refill_full_dataset.py --review-packet distillation/full-dataset-review/final-approval-v3/review-packet.json --approved-selection distillation/finish/full-approval.json --check-approval
```

After validation and authorized export:

```powershell
py -3.12 -B distillation/refill_full_dataset.py --review-packet distillation/full-dataset-review/final-approval-v3/review-packet.json --approved-selection distillation/finish/full-approval.json --out-dir distillation/manifests/full-200-40
```

The approved v3 transfer archive is `distillation/finish/full-200-40-v3.zip`. Upload it to `/scratch/smaheshwari/sandhia-qwen/distillation` using the authenticated Open OnDemand file manager. If Windows OpenSSH already has working authorized authentication, SCP is also available.

```powershell
scp.exe .\distillation\finish\full-200-40-v3.zip smaheshwari@turing.wpi.edu:/scratch/smaheshwari/sandhia-qwen/distillation/
```

```powershell
ssh smaheshwari@turing.wpi.edu
```

## Turing Bash

### Verify the transfer and select the proven paths

```bash
set -euo pipefail
set -o noclobber
cd /scratch/smaheshwari/sandhia-qwen
stage="$PWD/distillation/full-200-40-v3"
archive="$stage.zip"
if [[ ! -e "$stage" && ! -L "$stage" ]]; then
  mkdir "$stage"
  unzip -j -n "$archive" 'full-200-40-v3/*' -d "$stage"
fi
pilot="$PWD/baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl"
base="$PWD/baseline/runs/eval-2528353/raw_outputs.jsonl"
export KD_STUDENT_DIR="$PWD/models/Qwen2.5-Coder-1.5B-Instruct"
export KD_TEACHER_DIR
KD_TEACHER_DIR=$(cat distillation/runs/teacher-2599771/teacher-path.txt)
export BASE_PYTHON="$PWD/.venv-kd-smoke/bin/python"
export KD_PYTHON="$BASE_PYTHON"
export KD_TEACHER_EVALUATOR="$stage/evaluate_baseline.py"
packet_sha=915c4865db7e6c9ce36e9aa9fd0c810a0e8b9848e5402aa3f3dfe66f4fb01c3b
test -x "$KD_PYTHON"
(cd "$stage" && sha256sum -c SHA256SUMS)
printf '%s  %s\n' "$packet_sha" "$stage/review-packet.json" | sha256sum -c
printf '%s  %s\n' 08ec0daf09dbe88de25fbb9c0c088e2a55605d0c5084b7c0257f6ab7b3f67e69 "$stage/train.jsonl" 52ab179430a7f982ca4dc5da153da305cac3be8c35e3ea30edc6b935e7beed05 "$stage/validation.jsonl" | sha256sum -c
printf '%s  %s\n' d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f "$pilot" | sha256sum -c
"$KD_PYTHON" -B "$stage/refill_full_dataset.py" --review-packet "$stage/review-packet.json" --approved-selection "$stage/full-approval.json" --check-approval
PYTHONPATH="$stage" "$KD_PYTHON" -B -c 'from pathlib import Path; from refill_full_dataset import approved_manifests; import json,sys; d=Path(sys.argv[1]); expected=approved_manifests((d/"review-packet.json").read_bytes(),json.loads((d/"full-approval.json").read_bytes())); assert all((d/(s+".jsonl")).read_bytes()==b for s,b in expected.items())' "$stage"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$KD_PYTHON" -B -c 'import os,sys; from importlib.metadata import version; from transformers import AutoTokenizer; assert sys.version_info[:3] == (3,12,3) and version("torch") == "2.6.0+cu124"; t=AutoTokenizer.from_pretrained(os.environ["KD_TEACHER_DIR"],local_files_only=True,trust_remote_code=False); assert t.chat_template and t.eos_token_id == t.convert_tokens_to_ids("<|im_end|>"); print(sys.version.split()[0],version("torch"),version("transformers"),os.environ["KD_TEACHER_DIR"])'
test -d "$KD_STUDENT_DIR"
sha256sum "$stage"/*.py "$stage"/*.sbatch "$stage"/*.sh distillation/train.py distillation/train.sbatch distillation/config.json baseline/evaluate_baseline.py > "$stage/execution-inputs.sha256"
```

### Teacher generation

The proposed wall times are two hours for training generation and 30 minutes for validation generation. After authorization for both jobs, supply the approved limit for each. The reservation stops duplicate submissions. If interrupted, reconcile its contents and Slurm before retrying.

```bash
read -r -p 'Approved teacher train wall time: ' FULL_TEACHER_TRAIN_TIME
read -r -p 'Approved teacher validation wall time: ' FULL_TEACHER_VALIDATION_TIME
: "${FULL_TEACHER_TRAIN_TIME:?}" "${FULL_TEACHER_VALIDATION_TIME:?}"
export QWEN_DISTILLATION_APPROVED=YES
mkdir "$stage/teacher-submissions"
train_receipt=$(KD_MANIFEST="$stage/train.jsonl" sbatch --parsable --time="$FULL_TEACHER_TRAIN_TIME" "$stage/teacher_generate.sbatch")
printf '%s\n' "${train_receipt%%;*}" > "$stage/teacher-submissions/train.job"
val_receipt=$(KD_MANIFEST="$stage/validation.jsonl" sbatch --parsable --time="$FULL_TEACHER_VALIDATION_TIME" "$stage/teacher_generate.sbatch")
printf '%s\n' "${val_receipt%%;*}" > "$stage/teacher-submissions/validation.job"
```

```bash
train_id=$(cat "$stage/teacher-submissions/train.job")
val_id=$(cat "$stage/teacher-submissions/validation.job")
sacct -X -j "$train_id,$val_id" -o JobID,State,ExitCode,Elapsed,AllocTRES
```

After both complete with exit code 0:0, audit and join. Review the audit's rejected IDs and reasons before student authorization.

```bash
"$KD_PYTHON" -B "$stage/check_smoke_run.py" teacher --review "$stage/review-packet.json" --review-sha256 "$packet_sha" --pilot "$pilot" --teacher-dir "$KD_TEACHER_DIR" --full-manifests "$stage" --full-approval "$stage/full-approval.json" --train-job "$train_id" --validation-job "$val_id" | tee "$stage/teacher-audit.json"
export KD_DATA_DIR="$PWD/distillation/data/full-200-40-$train_id-$val_id"
"$KD_PYTHON" -B "$stage/prepare_data.py" --train-manifest "distillation/runs/teacher-$train_id/manifest.jsonl" --train-raw "distillation/runs/teacher-$train_id/raw_outputs.jsonl" --validation-manifest "distillation/runs/teacher-$val_id/manifest.jsonl" --validation-raw "distillation/runs/teacher-$val_id/raw_outputs.jsonl" --evaluation-manifest "$pilot" --out-dir "$KD_DATA_DIR"
cat "$KD_DATA_DIR/provenance.json"
```

### LoRA and paired inference

After reviewing filtering and obtaining student GPU authorization:

```bash
read -r -p 'Approved full student wall time: ' FULL_STUDENT_TIME
: "${FULL_STUDENT_TIME:?}"
export KD_CONFIG="$PWD/distillation/config.json" QWEN_DISTILLATION_APPROVED=YES
mkdir "$stage/student-submission"
receipt=$(sbatch --parsable --time="$FULL_STUDENT_TIME" distillation/train.sbatch)
printf '%s\n' "${receipt%%;*}" > "$stage/student-submission/job"
```

After completion:

```bash
student_id=$(cat "$stage/student-submission/job")
"$KD_PYTHON" -B "$stage/check_smoke_run.py" student --job "$student_id" --data-dir "$KD_DATA_DIR" --student-dir "$KD_STUDENT_DIR" --teacher-audit "$stage/teacher-audit.json" --config "$KD_CONFIG" > "$stage/student-audit.json"
find "distillation/runs/student-$student_id/adapter" "distillation/runs/student-$student_id/merged" -type f -print0 | sort -z | xargs -0 sha256sum > "$stage/student-checkpoint.sha256"
```

After separate authorization for the inference GPU job, reuse the original baseline outputs.

```bash
export QWEN_EVAL_APPROVED=YES
KD_COMPARISON_SCRIPT="$stage/compare_smoke.py" KD_INFER_SBATCH="$stage/infer_distilled.sbatch" bash "$stage/submit_distilled_eval.sh" "$student_id"
```

After the inference job completes:

```bash
run="$PWD/distillation/runs/mbppplus-student-$student_id"
export FULL_DISTILLED_JOB
FULL_DISTILLED_JOB=$(cat "$run/execution-job-id")
new="$run/raw_outputs.jsonl"
export FULL_PAIRED="$stage/paired-$FULL_DISTILLED_JOB" FULL_PAIR_EVIDENCE="$stage/pair-evidence.json"
pair_args=(--manifest "$pilot" --baseline-raw "$base" --distilled-raw "$new" --distilled-job "$FULL_DISTILLED_JOB")
"$KD_PYTHON" -B "$stage/compare_smoke.py" samples "${pair_args[@]}" --out-dir "$FULL_PAIRED"
"$KD_PYTHON" -B "$stage/compare_smoke.py" verify-pair "${pair_args[@]}" --paired-dir "$FULL_PAIRED" > "$FULL_PAIR_EVIDENCE"
"$KD_PYTHON" -B "$stage/compare_smoke.py" generation-metrics "${pair_args[@]}" > "$stage/generation-metrics.json"
sacct -j "2528353,$train_id,$val_id,$student_id,$FULL_DISTILLED_JOB" -P -o JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS,TRESUsageInMax > "$stage/accounting.txt"
```

### Isolated CPU scoring and report

The scoring owner must independently verify the pair and provide its SHA-256, the vetted SIF and its SHA-256, authorized CPU allocation and output paths, and distinct authorization for the probe and scoring. The benchmark must be the approved publisher-derived version in [the isolation protocol](../smoke-v4-scoring.md). Set `EVAL_SIF`, `EVAL_SIF_SHA256`, `PROBE_OUTPUT`, `SCORING_OUTPUT`, `FULL_PAIR_EVIDENCE_SHA256`, and `QWEN_SCORING_APPROVAL` to those real values. Execute the first job only under probe authorization.

```bash
export EVAL_SIF EVAL_SIF_SHA256 QWEN_SCORING_RUNNER="$stage/score_pilot_apptainer.py"
SCORING_OUTPUT="$PROBE_OUTPUT" sbatch --parsable --time=00:05:00 "$stage/score_pilot_cpu.sbatch" probe
```

After the scoring owner verifies the inert probe and grants scoring authorization:

```bash
export FULL_PAIR_EVIDENCE_SHA256 QWEN_SCORING_APPROVAL SCORING_OUTPUT
export QWEN_PROBE_EVIDENCE="$PROBE_OUTPUT/execution.json"
printf '%s  %s\n' "$FULL_PAIR_EVIDENCE_SHA256" "$FULL_PAIR_EVIDENCE" | sha256sum -c
sbatch --parsable "$stage/score_pilot_cpu.sbatch" score
```

After verified scoring, set `SCORING_EVIDENCE` to the trusted owner record documented in the isolation protocol.

```bash
"$KD_PYTHON" -B "$stage/compare_smoke.py" report --full "${pair_args[@]}" --paired-dir "$FULL_PAIRED" --inference-evidence "$FULL_PAIR_EVIDENCE" --benchmark distillation/audit-v4/mbppplus-pilot-20.jsonl --baseline-results "$SCORING_OUTPUT/baseline/samples_eval_results.json" --distilled-results "$SCORING_OUTPUT/distilled/samples_eval_results.json" --scoring-evidence "$SCORING_EVIDENCE" --scoring-execution "$SCORING_OUTPUT/execution.json" --teacher-audit "$stage/teacher-audit.json" --student-audit "$stage/student-audit.json" --accounting "$stage/accounting.txt" --gpu-snapshot "$run/gpu-before.csv" --teacher-revision c03e6d358207e414f1eca0bb1891e29f1db0e242 > "$stage/comparison.md"
```
