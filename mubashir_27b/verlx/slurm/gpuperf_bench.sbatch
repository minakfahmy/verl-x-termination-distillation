#!/bin/bash
# GPU-perf study (docs/GPU_PERF.md): batched inference throughput of the 27B student, ONE A30, <= 60 min.
# INFERENCE ONLY (no training, no backward pass, no optimizer state, no weight change). Synthetic prompts only;
# nothing generated is executed. Model integrity 32/32 is checked before load; model files are checked unchanged after.
#   GPUPERF_ENV=frozen  frozen P3 venv ultron-gpu-py311 + frozen model config (reference linear-attention paths)
#   GPUPERF_ENV=kern    separate venv $G/env/kern-py311 (fla 0.5.2 + causal-conv1d 1.7.0); NOT the frozen configuration
#
#SBATCH --job-name=gpuperf-bench
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:55:00
#SBATCH --output=gpuperf-bench-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
G=$U/gpuperf
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
ENVK=${GPUPERF_ENV:?set GPUPERF_ENV to frozen or kern}
OUT=$G/runs/gpuperf-$ENVK-$SLURM_JOB_ID
FROZEN_SHA=REDACTED-IN-PORTFOLIO-EXPORT
case "$ENVK" in
  frozen) PY=$U/env/ultron-gpu-py311/bin/python; EXTRA="" ;;
  kern)   PY=$G/env/kern-py311/bin/python; EXTRA="--kern-lock $G/kern-env.lock.json"
          [ -f "$G/env/kern-py311/.complete" ] || { echo "refusing: kernel venv build not complete"; exit 2; }
          # the kernel venv's own lock: ULTRON-Core's env_snapshot (dist-info metadata only, nothing imported)
          [ -f "$G/kern-env.lock.json" ] || "$PY" -I -B "$CORE/tools/env_snapshot.py" "$G/kern-env.lock.json" >/dev/null \
            || { echo "refusing: kernel venv snapshot failed"; exit 2; } ;;
  *) echo "refusing: GPUPERF_ENV"; exit 2 ;;
esac
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$G/cache-$ENVK TRITON_CACHE_DIR=$G/cache-$ENVK/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX
log() { echo "[$(date -Is)] $*"; }
[ "$(sha256sum "$VX/p3conf/FROZEN_CONFIG_C4096.json" | cut -d' ' -f1)" = "$FROZEN_SHA" ] || { log "refusing: frozen config hash"; exit 2; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
[ "${#GPUS[@]}" -eq 1 ] || { log "refusing: exactly one GPU expected (${CUDA_VISIBLE_DEVICES:-none})"; exit 2; }
mkdir -p "$G/runs" && mkdir "$OUT.meta" || exit 2
log "host=$(hostname) job=$SLURM_JOB_ID env=$ENVK py=$PY core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpu=$CUDA_VISIBLE_DEVICES"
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
timeout --signal=TERM --kill-after=2m 42m "$PY" -B -s "$VX/tools/gpuperf_bench.py" --ultron-core "$CORE" --out "$OUT" \
  --env "$ENVK" $EXTRA --correctness ${GPUPERF_ARGS:-}
RC=$?
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT.meta/nvidia-smi.csv" -type f | head -5 > "$OUT.meta/model-files-newer.txt"
[ -s "$OUT.meta/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "done rc=$RC"
exit $RC
