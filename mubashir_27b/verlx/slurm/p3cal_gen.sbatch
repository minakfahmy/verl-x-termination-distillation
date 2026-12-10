#!/bin/bash
# VERL-X P3 dev calibration pilot, ULTRON generation (docs/P3_PILOT_PLAN.md). 1x A30.
# PREPARED, NOT SUBMITTED. Submission requires explicit per-job owner approval (owner rule 2026-10-11).
#
# GENERATION ONLY. Model output is saved as text and NEVER executed here; grading is a separate,
# owner-approved CPU job in the qualified sandbox (slurm/p3cal_grade_cpu.sbatch).
#
# Same verified inference path as P1/P2 (ULTRON-Core HFBackend, same venv, model config, env lock,
# 32-file hash gate). Two configs over the 20 pilot prompts (p3cal/prompts.jsonl):
#   1  primary: thinking on, reasoning_effort from P3CAL_MANIFEST.json, T 0.6 / top-p 0.95 / top-k 20,
#      <= 12288 new tokens, 5 repeats, per-repeat seeds, batch 1 (ULTRON-Core refuses sampled batches)
#   2  secondary: greedy, thinking off, <= 4096 new tokens, 1 repeat (P1/P2 continuity)
# Worst case (MEASURED 9.8 tok/s, P1 job <job-id>): primary 100 x min(1800 s, 12288/9.8 = 1254 s) = 34.8 h,
# secondary 20 x 418 s = 2.3 h, model load + hash gate ~0.3 h -> 37.5 h; step budgets 38 h + 2.5 h < 44 h walltime < 48 h QoS max.
# Expected at a 4-6k token mean: ~12-19 h.
#
# Checkpointing: hf_local fsyncs every response as it completes. If this job is interrupted, a NEW
# owner-approved job continues the same run directory and generates only the missing samples:
#   sbatch --export=ALL,VERLX_CODE=...,VERLX_RESUME_DIR=$U/verlx/runs/p3calgen-<first job id> slurm/p3cal_gen.sbatch
#
#SBATCH --job-name=verlx-p3cal-gen
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=44:00:00
#SBATCH --output=verlx-p3cal-gen-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}            # read-only git-archive deploy (B4-verified)
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy, e.g. $U/verlx/code-<commit>}
PY=$U/env/ultron-gpu-py311/bin/python
OUT=${VERLX_RESUME_DIR:-$U/verlx/runs/p3calgen-$SLURM_JOB_ID}
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX

for f in "$CORE/DEPLOYED_COMMIT" "$CORE/ultron_eval/backends/hf.py" "$CORE/tools/verify_model.py" \
         "$VX/DEPLOYED_COMMIT" "$VX/verlx_harness/backends/hf_local.py" "$VX/p3cal/prompts.jsonl" "$VX/p3cal/P3CAL_MANIFEST.json" "$VX/p3cal/P3CAL_GREEDY_MANIFEST.json"; do
  [ -f "$f" ] || { echo "refusing: $f missing"; exit 2; }
done
if [ -n "${VERLX_RESUME_DIR:-}" ]; then
  [ -f "$OUT/gen/run.json" ] || { echo "refusing: resume dir $OUT has no gen/run.json"; exit 2; }
  [ "$(cat "$OUT/verlx_commit.txt" 2>/dev/null)" = "$(cat "$VX/DEPLOYED_COMMIT")" ] || { echo "refusing: resume needs the same VERL-X deploy"; exit 2; }
  echo "resume of $OUT by job $SLURM_JOB_ID" >> "$OUT/steps.txt"
else
  mkdir -p "$U/verlx/runs" && mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
  cat "$VX/DEPLOYED_COMMIT" > "$OUT/verlx_commit.txt"
fi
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
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv -l 10 > "$OUT/gpu-usage-$SLURM_JOB_ID.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# 0. integrity: full hash of every model file (read-only), must be 32/32 against upstream
cd "$CORE" || exit 2
step verify 5m 1m -- /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes-$SLURM_JOB_ID.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes-$SLURM_JOB_ID.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

# 1. generation (GPU). cwd = ULTRON-Core deploy so its relative manifest/env-lock paths resolve.
step generate 38h 5m -- "$PY" -B -s -m verlx_harness.backends.hf_local --ultron-core "$CORE" \
  --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
  --manifest "$VX/p3cal/P3CAL_MANIFEST.json" --out "$OUT/gen" --repeats 5 --verlx-commit "$(cat $VX/DEPLOYED_COMMIT)" --resume
GEN_RC=$?
step greedy 150m 5m -- "$PY" -B -s -m verlx_harness.backends.hf_local --ultron-core "$CORE" \
  --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
  --manifest "$VX/p3cal/P3CAL_GREEDY_MANIFEST.json" --out "$OUT/gen-greedy" --repeats 1 --verlx-commit "$(cat $VX/DEPLOYED_COMMIT)" --resume
GREEDY_RC=$?
[ $GEN_RC -ne 0 ] || GEN_RC=$GREEDY_RC   # primary failure wins; previously greedy overwrote it

# no scoring here: grading runs in the qualified sandbox in a separate, owner-approved CPU job.

# Model files must not have changed (read-only use).
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi-$SLURM_JOB_ID.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "steps:"; cat "$OUT/steps.txt"
log "done"
exit $GEN_RC
