#!/bin/bash
#SBATCH --job-name=ultron-term
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Termination-aware track (Qwen3 thinking models). Model pair and settings come from --export, e.g.
#   sbatch --export=ALL,STUDENT=Qwen/Qwen3-4B,TEACHER=Qwen/Qwen3-8B,OUT_DIR=term_big run_term.sbatch
set -euo pipefail
cd /scratch/$USER/ultron
source .venv/bin/activate
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -u) ==="
echo "settings: STUDENT=${STUDENT:-Qwen/Qwen3-0.6B} TEACHER=${TEACHER:-Qwen/Qwen3-1.7B} OUT_DIR=${OUT_DIR:-term_small}"
echo "          PROTOCOL=${PROTOCOL:-default} EVAL_TASKS_FILE=${EVAL_TASKS_FILE:-none}"
echo "          STOP_AFTER=${STOP_AFTER:-5} STUDENT_4BIT=${STUDENT_4BIT:-0} (budgets and sample counts: see the 'protocol ...' line printed by Python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python turing_term.py
echo "=== done at $(date -u) ==="
