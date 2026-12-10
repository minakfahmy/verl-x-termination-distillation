#!/bin/bash
# B1: read-only SHA-256 / git-blob verification of the Qwen3.8-27B checkpoint.
# CPU only: no --gres, no GPU. Writes only under ~/scratch/ultron.
#SBATCH --job-name=ultron-hash-model
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/ultron/logs/hash_model-%j.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
U=${KD_SCRATCH:-/scratch/$USER}/ultron
MODEL=${KD_SCRATCH:-/scratch/$USER}/resume-ai/models/Qwen3.8-27B
OUT=$U/data/manifests/model-qwen3.8-27b.hashes-${SLURM_JOB_ID}.json
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
/usr/bin/python3 -I -B $U/code/tools/verify_model.py "$MODEL" \
  $U/code/data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT" --workers 2
echo "end=$(date -Is)"
