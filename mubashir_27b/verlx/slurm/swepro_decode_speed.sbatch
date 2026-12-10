#!/bin/bash
# SWE-bench Pro phase 5 C: ONE short decode-speed measurement of the frozen C4096 configuration
# (docs/SWEPRO_QUALIFICATION.md §12.C). Owner standing authority for <= 2 A30 planned evaluation; coordinator
# decision (AUTHORIZATION_LOG 3f0d4ec). 1 A30, <= 45 min. Synthetic prompts only; no benchmark content; nothing
# generated is executed. Same model files as P3 (integrity-checked 32/32 before load), no weight change.
#
#SBATCH --job-name=verlx-swepro-decode
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=verlx-swepro-decode-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
PY=$U/env/ultron-gpu-py311/bin/python
OUT=$U/verlx/runs/swepro-decode-$SLURM_JOB_ID
FROZEN_SHA=REDACTED-IN-PORTFOLIO-EXPORT
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX
log() { echo "[$(date -Is)] $*"; }
[ "$(sha256sum "$VX/p3conf/FROZEN_CONFIG_C4096.json" | cut -d' ' -f1)" = "$FROZEN_SHA" ] || { log "refusing: frozen config hash"; exit 2; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
[ "${#GPUS[@]}" -eq 1 ] || { log "refusing: exactly one GPU expected (${CUDA_VISIBLE_DEVICES:-none})"; exit 2; }
mkdir -p "$U/verlx/runs" && mkdir "$OUT.meta" || exit 2
log "host=$(hostname) job=$SLURM_JOB_ID core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "$OUT.meta/nvidia-smi.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 5 > "$OUT.meta/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
cd "$CORE" || exit 2
timeout 8m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT.meta/model-hashes.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT.meta/model-hashes.json" || { log "MODEL INTEGRITY FAILED: no inference"; exit 3; }
log "integrity 32/32 ok"
timeout --signal=TERM --kill-after=2m 32m "$PY" -B -s "$VX/tools/swepro_decode_speed.py" --ultron-core "$CORE" --out "$OUT" --repeats 2
RC=$?
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT.meta/nvidia-smi.csv" -type f | head -5 > "$OUT.meta/model-files-newer.txt"
[ -s "$OUT.meta/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "done rc=$RC"
exit $RC
