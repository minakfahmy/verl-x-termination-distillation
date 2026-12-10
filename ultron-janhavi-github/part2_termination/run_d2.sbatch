#!/bin/bash
#SBATCH --job-name=ultron-d2
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Exploratory D2 on an existing turing_term.py results folder, e.g.
#   sbatch --export=ALL,OUT_DIR=shared_0.6B,EVAL_TASKS_FILE=final_tasks.json run_d2.sbatch
set -euo pipefail
cd /scratch/$USER/ultron
source .venv/bin/activate
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONWARNINGS="ignore::SyntaxWarning"
echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
echo "OUT_DIR=${OUT_DIR:-unset} EVAL_TASKS_FILE=${EVAL_TASKS_FILE:-unset} SPACING=${SPACING:-64} MIN_FIRST=${MIN_FIRST:-64} MIN_GAP=${MIN_GAP:-32}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python turing_d2.py
echo "=== done at $(date -u) ==="
