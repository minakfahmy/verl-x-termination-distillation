#!/bin/bash
# VERL-X P0 inference probe (tools/p3inf_probe.py): KV-cache / chunked-prefill correctness, memory and
# speed on the real ULTRON model, 1x A30. Bounded: ~30-45 min, nothing is generated as an answer,
# nothing is graded, no model output is executed. Owner-authorised 2026-10-16 (docs/AUTHORIZATION_LOG.md).
#
#SBATCH --job-name=verlx-p3inf-probe
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=verlx-p3inf-probe-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}            # read-only git-archive deploy (B4-verified)
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
SRC=${VERLX_P3INF_SOURCE:-$U/verlx/runs/p3inf1-<job-id>/gen-C}   # stage-1 condition C, read only
PY=$U/env/ultron-gpu-py311/bin/python
OUT=$U/verlx/runs/p3infprobe-$SLURM_JOB_ID
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX

for f in "$CORE/DEPLOYED_COMMIT" "$CORE/tools/verify_model.py" "$VX/DEPLOYED_COMMIT" "$VX/tools/p3inf_probe.py" \
         "$VX/verlx_harness/backends/hf_prefill.py" "$VX/p3inf/stage1b/P3INF_C4096_MANIFEST.json" "$SRC/run.json"; do
  [ -f "$f" ] || { echo "refusing: $f missing"; exit 2; }
done
mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
log() { echo "[$(date -Is)] $*"; }
log "host=$(hostname) job=$SLURM_JOB_ID core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpus=${CUDA_VISIBLE_DEVICES:-none}"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { log "no GPU allocated"; exit 2; }
nvidia-smi -L | tee "$OUT/nvidia-smi-L.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv -lms 500 > "$OUT/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) > "$OUT/source-sha256.txt"

cd "$CORE" || exit 2
timeout 5m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

log "BEGIN probe"
timeout --signal=TERM --kill-after=2m 75m "$PY" -B -s "$VX/tools/p3inf_probe.py" --ultron-core "$CORE" \
  --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
  --manifest "$VX/p3inf/stage1b/P3INF_C4096_MANIFEST.json" --source "$SRC" --out "$OUT/probe.json"
RC=$?
log "END probe rc=$RC"
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) | diff -q - "$OUT/source-sha256.txt" >/dev/null \
  || log "WARNING: source run files changed during the job"
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "done"
exit $RC
