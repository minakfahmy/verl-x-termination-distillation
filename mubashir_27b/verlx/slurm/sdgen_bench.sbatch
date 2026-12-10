#!/bin/bash
# SD-gen throughput benchmark (docs/SDGEN_BENCH_PLAN.md): batched, per-row-seeded generation of the 27B student.
# PREPARED, NOT SUBMITTED. Every submission needs its own owner approval (cs541 research-use confirmation, Q7).
# INFERENCE ONLY (no training, no backward pass, no optimizer state, no weight change). Kernel venv by default:
# NOT the frozen C4096 configuration; never used for P3. Model integrity 32/32 is checked before load and model
# files are checked unchanged after. Nothing generated is executed here (e2e outputs are graded by a separate,
# sandboxed CPU job with tools/p2_grade.py).
#   SDGEN_ENV=kern|frozen   (default kern)
#   SDGEN_ARGS=...          passed to tools/sdgen_bench.py (mode, placement, cells, batch, ceiling, offload)
# One GPU:  sbatch --export=ALL,VERLX_CODE=...,SDGEN_ARGS="--mode micro ..." slurm/sdgen_bench.sbatch
# Two GPUs: sbatch --gres=gpu:2 --cpus-per-task=16 --mem=160G --export=ALL,...,SDGEN_ARGS="--placement split2 ..."
#
#SBATCH --job-name=sdgen-bench
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=sdgen-bench-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
G=$U/gpuperf
S=$U/sdgen
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
ENVK=${SDGEN_ENV:-kern}
ARGS=${SDGEN_ARGS:?set SDGEN_ARGS (at least --mode)}
OUT=$S/runs/sdgen-$ENVK-$SLURM_JOB_ID
FROZEN_SHA=REDACTED-IN-PORTFOLIO-EXPORT
case "$ENVK" in
  frozen) PY=$U/env/ultron-gpu-py311/bin/python; EXTRA="" ;;
  kern)   PY=$G/env/kern-py311/bin/python; EXTRA="--kern-lock $G/kern-env.lock.json"
          [ -f "$G/env/kern-py311/.complete" ] || { echo "refusing: kernel venv build not complete"; exit 2; }
          [ -f "$G/kern-env.lock.json" ] || { echo "refusing: kernel venv snapshot missing"; exit 2; } ;;
  *) echo "refusing: SDGEN_ENV"; exit 2 ;;
esac
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$G/cache-$ENVK TRITON_CACHE_DIR=$G/cache-$ENVK/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX
log() { echo "[$(date -Is)] $*"; }
[ "$(cat "$VX/DEPLOYED_COMMIT" 2>/dev/null)" != "" ] || { log "refusing: VERLX_CODE has no DEPLOYED_COMMIT"; exit 2; }
[ ! -w "$VX/tools/sdgen_bench.py" ] || { log "refusing: deploy is writable (must be read-only)"; exit 2; }
[ "$(sha256sum "$VX/p3conf/FROZEN_CONFIG_C4096.json" | cut -d' ' -f1)" = "$FROZEN_SHA" ] || { log "refusing: frozen config hash"; exit 2; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
case "$ARGS" in
  *split2*) [ "${#GPUS[@]}" -eq 2 ] || { log "refusing: split2 needs exactly 2 GPUs (${CUDA_VISIBLE_DEVICES:-none})"; exit 2; } ;;
  *)        [ "${#GPUS[@]}" -eq 1 ] || { log "refusing: exactly one GPU expected (${CUDA_VISIBLE_DEVICES:-none})"; exit 2; } ;;
esac
mkdir -p "$S/runs" && mkdir "$OUT.meta" || exit 2
log "host=$(hostname) job=$SLURM_JOB_ID env=$ENVK py=$PY core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpu=$CUDA_VISIBLE_DEVICES"
log "args: $ARGS"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "$OUT.meta/nvidia-smi.csv"
nvidia-smi topo -m > "$OUT.meta/nvidia-topo.txt" 2>&1
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,utilization.memory,power.draw --format=csv -l 2 \
  > "$OUT.meta/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
cd "$CORE" || exit 2
timeout 8m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT.meta/model-hashes.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT.meta/model-hashes.json" || { log "MODEL INTEGRITY FAILED: no inference"; exit 3; }
log "integrity 32/32 ok"
# leave 5 min of the allocation for the after-checks
LIMIT=$(( $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF==4) s=$1*86400+$2*3600+$3*60+$4; else if (NF==3) s=$1*3600+$2*60+$3; else s=$1*60+$2; print s }') - 300 ))
[ "$LIMIT" -gt 600 ] || { log "refusing: less than 15 min left"; exit 2; }
timeout --signal=TERM --kill-after=2m "${LIMIT}s" "$PY" -B -s "$VX/tools/sdgen_bench.py" --ultron-core "$CORE" \
  --out "$OUT" --env "$ENVK" $EXTRA --wall-budget-s $(( LIMIT - 1200 )) $ARGS
RC=$?
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT.meta/nvidia-smi.csv" -type f | head -5 > "$OUT.meta/model-files-newer.txt"
[ -s "$OUT.meta/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
[ -f "$OUT/generations-r1.jsonl" ] && sha256sum "$OUT/generations-r1.jsonl" > "$OUT.meta/generations.sha256"
log "done rc=$RC"
exit $RC
