#!/bin/bash
# ULTRON Stage 1 Phase D pilot: first real Qwen3.8-27B (NF4) inference. 1x A30, dev split only.
# PREPARED IN B3, NOT SUBMITTED. Submitting requires explicit approval.
#
# Steps (each bounded by its own time budget; a stopped run is resumable, nothing is lost):
#   0  preflight: GPU visible, full SHA-256 of all 32 model files vs the B1 manifest  (<=5 min)
#   1  probe: batch sizes 1/2/4/8 x 256 tokens -> peak memory, tok/s                    (<=10 min)
#   2  arm N, bs=1, 2 canonical items per task (8 items): reference run                (<=25 min)
#   3  arm N, bs=4, same 8 items: batch-invariance + batched throughput                (<=12 min)
#   4  arm T (thinking, sampling => bs=1), 1 canonical item per task (4 items)         (<=30 min)
#   5  evaluate all runs, compare 2 vs 3 (CPU work, seconds)
# Worst case (every budget plus its kill grace) = 6+11+30+17+32 = 96 min < 100 min walltime.
# Expected: ~35-50 min (load ~30-60 s per step; ~9 tok/s at bs=1, measured historically).
#SBATCH --job-name=ultron-pilot-d1
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:40:00
#SBATCH --output=/scratch/%u/ultron/logs/pilot_gpu-%j.out
set -uo pipefail
U=${KD_SCRATCH:-/scratch/$USER}/ultron
CODE=${ULTRON_CODE:-$U/code}
PY=${KD_SCRATCH:-/scratch/$USER}/resume-ai/.venv/bin/python
SUITE=$U/data/items/ultron-bench-1.0-b1
OUT=$U/runs/pilot-d1-$SLURM_JOB_ID
MODEL_CFG=${PILOT_MODEL_CFG:-configs/models/qwen3.8-27b-nf4.json}   # override only for the CPU dry run
export ULTRON_MODEL_ROOT=${KD_SCRATCH:-/scratch/$USER}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Fewer fragmentation OOMs (Resume AI's OOM reports recommended it); no effect on numerics.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$CODE" || exit 2
# Refuse stale or partial code before touching the GPU: the pilot needs a B3+ git-archive deploy.
for f in DEPLOYED_COMMIT ultron_eval/backends/hf.py ultron_eval/backends/hf_torch.py tools/hf_probe.py; do
  [ -f "$f" ] || { echo "refusing: $CODE/$f missing (deploy B3+ and pass ULTRON_CODE)"; exit 2; }
done
mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
log() { echo "[$(date -Is)] $*"; }
step() {  # step NAME BUDGET GRACE -- command...   (TERM at budget; runner finishes its batch)
  local name=$1 budget=$2 grace=$3; shift 4
  log "BEGIN $name (budget $budget, grace $grace)"
  timeout --signal=TERM --kill-after="$grace" "$budget" "$@"
  local rc=$?
  log "END $name rc=$rc"
  echo "$name $rc" >> "$OUT/steps.txt"
  return 0
}
RUN=("$PY" -B -s -m ultron_eval.runner --suite "$SUITE" --model "$MODEL_CFG" --split dev --no-variants)

log "host=$(hostname) job=$SLURM_JOB_ID code=$(cat DEPLOYED_COMMIT) gpus=${CUDA_VISIBLE_DEVICES:-none} model_cfg=$MODEL_CFG"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi.csv"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { log "no GPU allocated"; exit 2; }
# Device-level memory/utilisation every 10 s for the whole job. Torch's allocator counters (recorded
# per batch by the backend) exclude the CUDA context and non-torch allocations; this does not.
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv -l 10 > "$OUT/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# 0. integrity: full hash of every model file (read-only), must be 32/32 against upstream
step verify 5m 1m -- /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

# 1. memory / throughput probe
step probe 10m 1m -- "$PY" -B -s tools/hf_probe.py --model "$MODEL_CFG" --suite "$SUITE" \
  --out "$OUT/probe.json" --batch-sizes 1 2 4 8 --new-tokens 256

# 2-4. real benchmark runs (dev only; hash-sampled, level-unbiased items)
step n-bs1 25m 5m -- "${RUN[@]}" --gen configs/gen/N.json --limit-per-task 2 --batch-size 1 --out "$OUT/n-bs1"
step n-bs4 12m 5m -- "${RUN[@]}" --gen configs/gen/N.json --limit-per-task 2 --batch-size 4 --out "$OUT/n-bs4"
step t-bs1 30m 2m -- "${RUN[@]}" --gen configs/gen/T.json --limit-per-task 1 --batch-size 1 --out "$OUT/t-bs1"

# 5. scoring and comparison (pure CPU, stdlib)
for r in n-bs1 n-bs4 t-bs1; do
  [ -f "$OUT/$r/run.json" ] && /usr/bin/python3 -B -m ultron_eval.evaluate "$OUT/$r" --suite "$SUITE" > "$OUT/$r.evaluate.txt" 2>&1
done
/usr/bin/python3 -B -m ultron_eval.compare "$OUT/n-bs1" "$OUT/n-bs4" --allow-incomplete > "$OUT/compare-n-bs1-vs-bs4.txt" 2>&1
log "steps:"; cat "$OUT/steps.txt"
log "done"
