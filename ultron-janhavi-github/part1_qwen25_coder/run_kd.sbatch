#!/bin/bash
#SBATCH --job-name=ultron-kd
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# One A30 for every run, so T0, S and D1 are timed on the same GPU type.
set -euo pipefail
cd /scratch/$USER/ultron
source .venv/bin/activate
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
echo "settings: OUT_DIR=${OUT_DIR:-ultron_kd} N_EVAL_PROBLEMS=${N_EVAL_PROBLEMS:-100} N_TRAIN_PROBLEMS=${N_TRAIN_PROBLEMS:-all} STOP_AFTER=${STOP_AFTER:-5}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python turing_kd.py
echo "=== done at $(date -u) ==="
