#!/bin/bash
#SBATCH --job-name=qwen-kd-teacher
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1,gpumem:24G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=distillation/slurm-%x-%j.out

set -euo pipefail
[[ ${QWEN_DISTILLATION_APPROVED:-} == YES ]] || { echo "Approval required" >&2; exit 2; }
: "${SLURM_JOB_ID:?}" "${SLURM_SUBMIT_DIR:?}" "${KD_PYTHON:?}" "${KD_TEACHER_DIR:?}" "${KD_MANIFEST:?}"
cd "$SLURM_SUBMIT_DIR"
run_dir="distillation/runs/teacher-$SLURM_JOB_ID"
mkdir -p distillation/runs
mkdir "$run_dir"
cp "$KD_MANIFEST" "$run_dir/manifest.jsonl"
cp "${KD_TEACHER_EVALUATOR:-baseline/evaluate_baseline.py}" "$run_dir/evaluate_baseline.py"
printf '%s\n' "$(realpath "$KD_TEACHER_DIR")" > "$run_dir/teacher-path.txt"
nvidia-smi
"$KD_PYTHON" -B "$run_dir/evaluate_baseline.py" --model-dir "$KD_TEACHER_DIR" \
  --manifest "$run_dir/manifest.jsonl" --out "$run_dir/raw_outputs.jsonl" --max-new-tokens 512 --teacher-metadata
