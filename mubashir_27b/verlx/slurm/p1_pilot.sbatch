#!/bin/bash
# VERL-X P1 pilot: ULTRON / Qwen3.8-27B (NF4) on the 8 P1 dev prompts, greedy, 2 repeats. 1x A30.
# PREPARED, NOT SUBMITTED. Submission requires explicit per-job owner approval (owner rule 2026-10-11).
#
# Reuses the B4-verified ULTRON-Core inference path (job <job-id>: token-identical to B4) from the
# read-only deploy code-2ea87a9: same venv, model config, env lock, integrity gate and HFBackend.
# Model files are only read. No model output is executed (code areas score blocked_isolation).
#
# Steps (each bounded; worst case = 6 + 140 + 6 = 152 min < 160 min walltime):
#   0  preflight: GPU visible; full SHA-256 of all 32 model files vs upstream tree      (<= 5+1 min)
#   1  generate: 8 prompts x 2 repeats, bs=1, greedy, thinking off, <= 4096 new tokens (<= 135+5 min)
#      worst case per item = min(900 s episode cap, 4096 tok / 8.57 tok/s = 478 s) -> 2 x 8 x 478 s = 128 min
#   2  score (CPU, stdlib): parse + answer_checks graders                               (<= 5+1 min)
# Expected: ~25-45 min (model load ~1-2 min; most answers far below 4096 tokens without thinking).
#
#SBATCH --job-name=verlx-p1-pilot
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:40:00
#SBATCH --output=verlx-p1-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}            # read-only git-archive deploy (B4-verified)
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy, e.g. $U/verlx/code-<commit>}
PY=$U/env/ultron-gpu-py311/bin/python
OUT=$U/verlx/runs/p1-$SLURM_JOB_ID
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX

for f in "$CORE/DEPLOYED_COMMIT" "$CORE/ultron_eval/backends/hf.py" "$CORE/tools/verify_model.py" \
         "$VX/DEPLOYED_COMMIT" "$VX/verlx_harness/backends/hf_local.py" "$VX/p1/prompts.jsonl" "$VX/p1/P1_MANIFEST.json"; do
  [ -f "$f" ] || { echo "refusing: $f missing"; exit 2; }
done
mkdir -p "$U/verlx/runs" && mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
log() { echo "[$(date -Is)] $*"; }
step() {  # step NAME BUDGET GRACE -- command...
  local name=$1 budget=$2 grace=$3; shift 4
  log "BEGIN $name (budget $budget, grace $grace)"
  timeout --signal=TERM --kill-after="$grace" "$budget" "$@"
  local rc=$?
  log "END $name rc=$rc"
  echo "$name $rc" >> "$OUT/steps.txt"
  return $rc
}

log "host=$(hostname) job=$SLURM_JOB_ID core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpus=${CUDA_VISIBLE_DEVICES:-none}"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { log "no GPU allocated"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi.csv"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv -l 10 > "$OUT/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# 0. integrity: full hash of every model file (read-only), must be 32/32 against upstream
cd "$CORE" || exit 2
step verify 5m 1m -- /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

# 1. generation (GPU). cwd = ULTRON-Core deploy so its relative manifest/env-lock paths resolve.
step generate 135m 5m -- "$PY" -B -s -m verlx_harness.backends.hf_local --ultron-core "$CORE" \
  --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p1/prompts.jsonl" \
  --manifest "$VX/p1/P1_MANIFEST.json" --out "$OUT/gen" --repeats 2 --verlx-commit "$(cat $VX/DEPLOYED_COMMIT)"
GEN_RC=$?

# 2. scoring (CPU, stdlib; never executes model output)
cd "$VX" || exit 2
[ -d "$OUT/gen" ] && step score 5m 1m -- /usr/bin/python3 -I -B -c \
  'import sys; sys.path.insert(0, sys.argv[1]); from verlx_harness.p1score import main; sys.exit(main(sys.argv[2:]))' \
  "$VX" "$OUT/gen" --fixtures "$VX/fixtures" --out "$OUT/scores.json"

# Model files must not have changed (read-only use).
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "steps:"; cat "$OUT/steps.txt"
log "done"
exit $GEN_RC
