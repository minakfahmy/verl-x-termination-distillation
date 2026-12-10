#!/bin/bash
# B3: CPU-only integration check of the transformers backend (real tokenizer/template/library,
# tiny random-weight model of the same architecture). NO GPU: no --gres. Weight shards are never
# opened. The Resume AI venv's interpreter is used read-only (-B: no bytecode written into it);
# every cache is redirected into the ULTRON workspace.
#SBATCH --job-name=ultron-b3-cpu
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/ultron/logs/b3_cpu_integration-%j.out
set -euo pipefail
U=${KD_SCRATCH:-/scratch/$USER}/ultron
CODE=${ULTRON_CODE:-$U/code}
PY=${KD_SCRATCH:-/scratch/$USER}/resume-ai/.venv/bin/python
MODEL=${KD_SCRATCH:-/scratch/$USER}/resume-ai/models/Qwen3.8-27B
SUITE=$U/data/items/ultron-bench-1.0-b1
OUT=$U/runs/b3-cpu-integration-$SLURM_JOB_ID
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=${CUDA_VISIBLE_DEVICES:-none} code=$(cat $CODE/DEPLOYED_COMMIT) start=$(date -Is)"
cd "$CODE"
rc=0
"$PY" -B -s tools/b3_cpu_integration.py --model-dir "$MODEL" --suite "$SUITE" --out "$OUT" || rc=$?
echo "== unit tests under the locked venv (python 3.11, torch present)"
ULTRON_SUITE_DIR=$SUITE "$PY" -B -s -m unittest discover -s tests -t . 2>&1 | tail -4 || rc=$?
echo "end=$(date -Is) rc=$rc"
exit $rc
