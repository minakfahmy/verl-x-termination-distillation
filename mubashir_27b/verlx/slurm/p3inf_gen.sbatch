#!/bin/bash
# VERL-X P3 inference experiment, ULTRON generation (docs/P3_INFERENCE_EXPERIMENT.md). 1x A30.
# PREPARED, NOT SUBMITTED. Submission requires explicit per-job owner approval (owner rule 2026-10-11).
#
# GENERATION ONLY on the 20 dev calibration prompts. Model output is saved as text and NEVER executed
# here; grading is the existing owner-approved CPU job in the qualified sandbox (slurm/p3cal_grade_cpu.sbatch).
#
# Same verified inference path as P1/P2/P3CAL (ULTRON-Core HFBackend, same venv, env lock, 32-file hash gate).
#   VERLX_P3INF_STAGE=1  condition A (hf_local: sampled, thinking off, 12,288 cap, 5 repeats) and
#                        condition C (hf_continue: B's saved tokens, think 10,240 + forced close + answer 2,048)
#   VERLX_P3INF_STAGE=2  condition D (hf_continue: think 28,672 + forced close + answer 2,048, repeats 1-2,
#                        harness-owned model config copy with max_context_tokens 32,768)
# Condition B is the calibration run <job-id> (read here, never modified or regenerated).
# Estimates (p3inf/PLAN.json): stage 1 ~6.4 GPU-h expected / 41 h worst; stage 2 ~15.4 / 21.8 h.
# Resume after an interruption: a NEW owner-approved job with VERLX_RESUME_DIR=<first run dir>.
#
#SBATCH --job-name=verlx-p3inf-gen
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=44:00:00
#SBATCH --output=verlx-p3inf-gen-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}            # read-only git-archive deploy (B4-verified)
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy, e.g. $U/verlx/code-<commit>}
STAGE=${VERLX_P3INF_STAGE:?set VERLX_P3INF_STAGE to 1 or 2}
SRC=${VERLX_P3INF_SOURCE:-$U/verlx/runs/p3calgen-<job-id>/gen}   # condition B, read only
PY=$U/env/ultron-gpu-py311/bin/python
OUT=${VERLX_RESUME_DIR:-$U/verlx/runs/p3inf$STAGE-$SLURM_JOB_ID}
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX

case "$STAGE" in 1|2) ;; *) echo "refusing: VERLX_P3INF_STAGE must be 1 or 2"; exit 2;; esac
for f in "$CORE/DEPLOYED_COMMIT" "$CORE/ultron_eval/backends/hf.py" "$CORE/tools/verify_model.py" \
         "$VX/DEPLOYED_COMMIT" "$VX/verlx_harness/backends/hf_local.py" "$VX/verlx_harness/backends/hf_continue.py" \
         "$VX/p3cal/prompts.jsonl" "$VX/p3inf/P3INF_A_MANIFEST.json" "$VX/p3inf/P3INF_C_MANIFEST.json" \
         "$VX/p3inf/P3INF_D_MANIFEST.json" "$VX/p3inf/qwen3.8-27b-nf4-ctx32k.json" "$SRC/run.json"; do
  [ -f "$f" ] || { echo "refusing: $f missing"; exit 2; }
done
if [ -n "${VERLX_RESUME_DIR:-}" ]; then
  [ "$(cat "$OUT/verlx_commit.txt" 2>/dev/null)" = "$(cat "$VX/DEPLOYED_COMMIT")" ] || { echo "refusing: resume needs the same VERL-X deploy"; exit 2; }
  [ "$(cat "$OUT/stage.txt" 2>/dev/null)" = "$STAGE" ] || { echo "refusing: resume needs the same stage"; exit 2; }
  echo "resume of $OUT by job $SLURM_JOB_ID" >> "$OUT/steps.txt"
else
  mkdir -p "$U/verlx/runs" && mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
  cat "$VX/DEPLOYED_COMMIT" > "$OUT/verlx_commit.txt"
  echo "$STAGE" > "$OUT/stage.txt"
fi
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) > "$OUT/source-sha256-$SLURM_JOB_ID.txt"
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

log "host=$(hostname) job=$SLURM_JOB_ID stage=$STAGE core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpus=${CUDA_VISIBLE_DEVICES:-none}"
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

RC=0
COMMIT=$(cat $VX/DEPLOYED_COMMIT)
if [ "$STAGE" = 1 ]; then
  # C first: short (forced answers only) and it measures peak memory for ~12k-token prefixes.
  step condC 6h 5m -- "$PY" -B -s -m verlx_harness.backends.hf_continue --ultron-core "$CORE" \
    --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
    --manifest "$VX/p3inf/P3INF_C_MANIFEST.json" --source "$SRC" --out "$OUT/gen-C" --verlx-commit "$COMMIT" --resume
  rc=$?; [ $rc -eq 0 ] || RC=$rc
  step condA 35h 5m -- "$PY" -B -s -m verlx_harness.backends.hf_local --ultron-core "$CORE" \
    --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
    --manifest "$VX/p3inf/P3INF_A_MANIFEST.json" --out "$OUT/gen-A" --repeats 5 --verlx-commit "$COMMIT" --resume
  rc=$?; [ $RC -ne 0 ] || RC=$rc
else
  step condD 42h 5m -- "$PY" -B -s -m verlx_harness.backends.hf_continue --ultron-core "$CORE" \
    --model-cfg "$VX/p3inf/qwen3.8-27b-nf4-ctx32k.json" --prompts "$VX/p3cal/prompts.jsonl" \
    --manifest "$VX/p3inf/P3INF_D_MANIFEST.json" --source "$SRC" --out "$OUT/gen-D" --verlx-commit "$COMMIT" --resume
  RC=$?
fi

# no scoring here: grading runs in the qualified sandbox in a separate, owner-approved CPU job.
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) | diff -q - "$OUT/source-sha256-$SLURM_JOB_ID.txt" >/dev/null \
  || log "WARNING: source run files changed during the job"
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi-$SLURM_JOB_ID.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "steps:"; cat "$OUT/steps.txt"
log "done"
exit $RC
