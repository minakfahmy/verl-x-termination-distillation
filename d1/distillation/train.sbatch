#!/bin/bash
#SBATCH --job-name=qwen-kd-train
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1,gpumem:16G
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=distillation/slurm-%x-%j.out

set -euo pipefail
[[ ${QWEN_DISTILLATION_APPROVED:-} == YES ]] || { echo "Approval required" >&2; exit 2; }
: "${SLURM_JOB_ID:?}" "${SLURM_SUBMIT_DIR:?}" "${KD_PYTHON:?}" "${KD_STUDENT_DIR:?}" "${KD_DATA_DIR:?}"
cd "$SLURM_SUBMIT_DIR"
config="${KD_CONFIG:-distillation/config.json}"
nvidia-smi
"$KD_PYTHON" -B distillation/train.py --config "$config" \
  --student-dir "$KD_STUDENT_DIR" --data-dir "$KD_DATA_DIR" \
  --out-dir "distillation/runs/student-$SLURM_JOB_ID"
