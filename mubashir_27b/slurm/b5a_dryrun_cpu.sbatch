#!/bin/bash
# B5A: CPU-only dry run of slurm/b5a_gpu.sbatch's control flow on Turing. NO GPU: no --gres.
# Same script: real deploy guards, real model-integrity gate (read-only hashing), real runner /
# evaluate / repeat / acceptance CLIs, read-only use of the real B4 runs. The fake backend stands
# in for Qwen, so the probes fail validation and the memory gate takes its P=0 branch.
#SBATCH --job-name=ultron-b5a-dryrun
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/ultron/logs/b5a_dryrun_cpu-%j.out
set -uo pipefail
export B5A_MODEL_CFG=configs/models/fake-oracle70.json
export B5A_OUT=${KD_SCRATCH:-/scratch/$USER}/ultron/runs/b5a-dryrun-$SLURM_JOB_ID
export CUDA_VISIBLE_DEVICES=dry-run-no-gpu
bash "${ULTRON_CODE:-${KD_SCRATCH:-/scratch/$USER}/ultron/code}/slurm/b5a_gpu.sbatch"
