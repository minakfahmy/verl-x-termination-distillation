#!/bin/bash
# SWE-bench Pro 3-instance agent pilot, ONE instance per job (docs/SWEPRO_QUALIFICATION.md §14). Coordinator
# approval under the owner's standing <=2 A30 planned-evaluation authority (AUTHORIZATION_LOG 03b3fd3).
# 1 A30, 3 h. Order: container smoke check on THIS GPU node (abort before the model loads if it fails) ->
# model integrity 32/32 -> one agent episode (frozen C4096 generator; model commands only inside the networkless
# container) -> model files unchanged check. No grading here: grading is a later CPU job on a fresh copy.
# DEVELOPMENT EVIDENCE ONLY.   SWEPRO_IDX=<1|2|3 in inputs-p6/instances.tsv>
#
#SBATCH --job-name=verlx-swepro-pilot
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=verlx-swepro-pilot-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
Q=$U/verlx/swepro-qual
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
IDX=${SWEPRO_IDX:?set SWEPRO_IDX}
PY=$U/env/ultron-gpu-py311/bin/python
OUT=$Q/pilot-$SLURM_JOB_ID
FROZEN_SHA=REDACTED-IN-PORTFOLIO-EXPORT
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX
log() { echo "[$(date -Is)] $*"; }
case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
[ "$(sha256sum "$VX/p3conf/FROZEN_CONFIG_C4096.json" | cut -d' ' -f1)" = "$FROZEN_SHA" ] || { log "refusing: frozen config hash"; exit 2; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
[ "${#GPUS[@]}" -eq 1 ] || { log "refusing: exactly one GPU expected (${CUDA_VISIBLE_DEVICES:-none})"; exit 2; }
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
mkdir "$OUT" || exit 2
log "host=$(hostname) job=$SLURM_JOB_ID idx=$IDX core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpu=$CUDA_VISIBLE_DEVICES $($APT --version)"
cleanup_copies() { for d in "$OUT"/*/rt/app "$OUT"/*/rt/tmp "$OUT"/*/rt/home; do [ -d "$d" ] && [ ! -L "$d" ] && { chmod -R u+w "$d" 2>/dev/null; rm -rf "$d"; log "cleanup removed $d"; }; done; rm -f "$OUT"/*/rt/agent-overlay.img; }
trap 'kill $SAMPLER 2>/dev/null; cleanup_copies' EXIT
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "$OUT/nvidia-smi.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 10 > "$OUT/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!

cd "$VX" || exit 2
timeout 20m "$PY" -B -s tools/swepro_pilot.py smoke --idx "$IDX" --inputs "$Q/inputs-p6" --sif-src "$Q/sif-p6" \
  --out "$OUT/smoke" --apptainer "$APT"
RC=$?
[ $RC -eq 0 ] || { log "SMOKE CHECK FAILED (rc=$RC): aborting before the model is loaded"; exit 5; }
log "smoke check ok"

cd "$CORE" || exit 2
timeout 8m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes.json" --workers 4 > "$OUT/verify_model.log" 2>&1
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes.json" || { log "MODEL INTEGRITY FAILED: no inference"; exit 3; }
log "integrity 32/32 ok"

cd "$VX" || exit 2
timeout --signal=TERM --kill-after=3m 165m "$PY" -B -s tools/swepro_pilot.py episode --idx "$IDX" --inputs "$Q/inputs-p6" \
  --sif-src "$Q/sif-p6" --out "$OUT/episode" --apptainer "$APT" --ultron-core "$CORE"
RC=$?
log "episode rc=$RC"
if [ -s "$OUT/episode/patch.diff" ]; then mkdir -p "$Q/pilot-patches" && cp "$OUT/episode/patch.diff" "$Q/pilot-patches/$IDX.diff" && log "patch -> pilot-patches/$IDX.diff"; fi
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "done rc=$RC"
exit $RC
