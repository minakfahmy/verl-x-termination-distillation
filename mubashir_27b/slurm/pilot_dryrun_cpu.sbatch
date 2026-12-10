#!/bin/bash
# B3: CPU-only dry run of slurm/pilot_gpu.sbatch's control flow. NO GPU: no --gres.
# Same script, same steps, real model-integrity gate (read-only hashing), real runner/evaluate/
# compare CLIs, but the fake backend instead of Qwen (the hf probe step is expected to refuse).
#SBATCH --job-name=ultron-pilot-dryrun
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/ultron/logs/pilot_dryrun_cpu-%j.out
set -uo pipefail
export PILOT_MODEL_CFG=configs/models/fake-oracle70.json
export CUDA_VISIBLE_DEVICES=dry-run-no-gpu
bash "${ULTRON_CODE:-${KD_SCRATCH:-/scratch/$USER}/ultron/code}/slurm/pilot_gpu.sbatch"
