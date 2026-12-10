#!/bin/bash
#SBATCH --job-name=qwen-distilled-mbpp
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1,gpumem:16G
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00

set -euo pipefail
[[ ${QWEN_EVAL_APPROVED:-} == YES ]] || { echo "Evaluation GPU approval required" >&2; exit 2; }
: "${SLURM_JOB_ID:?}" "${SLURM_SUBMIT_DIR:?}"
[[ $# == 4 ]] || exit 2
python=$1
model=$2
run=$3
cap=$4
cd "$SLURM_SUBMIT_DIR"
(
  set -o noclobber
  printf '%s\n' "$SLURM_JOB_ID" > "$run/execution-job-id"
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv > "$run/gpu-before.csv"
)
"$python" -B "$run/evaluate_baseline.py" --model-dir "$model" --manifest "$run/manifest.jsonl" \
  --out "$run/raw_outputs.jsonl" --max-new-tokens "$cap"
(
  set -o noclobber
  nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv > "$run/gpu-after.csv"
)
