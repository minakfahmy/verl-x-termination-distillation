#!/bin/bash
# VERL-X P3 inference stage 1b, condition C4096 (owner label D): think 10,240 + forced close + answer
# 4,096, continued from stage-1 condition C (job <job-id>). Design: docs/P3INF_STAGE1B.md.
# GENERATION ONLY on the 20 dev calibration prompts; output is text, never executed here. Grading is
# the existing qualified CPU sandbox job (slurm/p3cal_grade_cpu.sbatch) on the merged directory.
#
# Two independent data-parallel workers, one per A30 (QOS max 2 GPUs/user). Each worker is a full,
# separate model instance pinned to one GPU by CUDA_VISIBLE_DEVICES and runs hf_continue --shard i/2
# (disjoint attempts; seeds never depend on the shard). No VRAM is shared between the GPUs.
# With one visible GPU the job runs a single unsharded worker instead.
# P0 inference path from the manifest's "inference" block: chunked prefill 4,096, KV carry, 22.5 GiB
# per-process ceiling. An OOM or guard trip stops that worker (exit 4) without writing the attempt;
# resume with a NEW owner-approved job and VERLX_RESUME_DIR=<this run dir>.
# Estimate (p3inf/stage1b/PLAN_1B.json): 16 work attempts, ~1.5 GPU-h expected, wall < 1 h + load.
#
#SBATCH --job-name=verlx-p3inf1b-gen
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=verlx-p3inf1b-gen-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
SRC=${VERLX_P3INF_SOURCE:-$U/verlx/runs/p3inf1-<job-id>/gen-C}   # stage-1 condition C, read only
PY=$U/env/ultron-gpu-py311/bin/python
OUT=${VERLX_RESUME_DIR:-$U/verlx/runs/p3inf1b-$SLURM_JOB_ID}
MAN=$VX/p3inf/stage1b/P3INF_C4096_MANIFEST.json
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VX

for f in "$CORE/DEPLOYED_COMMIT" "$CORE/tools/verify_model.py" "$VX/DEPLOYED_COMMIT" \
         "$VX/verlx_harness/backends/hf_continue.py" "$VX/verlx_harness/backends/hf_prefill.py" \
         "$VX/tools/p3inf_merge_shards.py" "$VX/p3cal/prompts.jsonl" "$MAN" "$SRC/run.json"; do
  [ -f "$f" ] || { echo "refusing: $f missing"; exit 2; }
done
if [ -n "${VERLX_RESUME_DIR:-}" ]; then
  [ "$(cat "$OUT/verlx_commit.txt" 2>/dev/null)" = "$(cat "$VX/DEPLOYED_COMMIT")" ] || { echo "refusing: resume needs the same VERL-X deploy"; exit 2; }
  [ ! -e "$OUT/gen-C4096" ] || { echo "refusing: $OUT/gen-C4096 already merged"; exit 2; }
  echo "resume of $OUT by job $SLURM_JOB_ID" >> "$OUT/steps.txt"
else
  mkdir -p "$U/verlx/runs" && mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
  cat "$VX/DEPLOYED_COMMIT" > "$OUT/verlx_commit.txt"
fi
log() { echo "[$(date -Is)] $*"; }
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
N=${#GPUS[@]}
log "host=$(hostname) job=$SLURM_JOB_ID core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpus=${CUDA_VISIBLE_DEVICES:-none} n=$N"
[ "$N" -ge 1 ] || { log "no GPU allocated"; exit 2; }
[ "$N" -le 2 ] || { log "refusing: more than 2 GPUs visible"; exit 2; }
if [ -n "${VERLX_RESUME_DIR:-}" ] && [ -f "$OUT/workers.txt" ] && [ "$(cat "$OUT/workers.txt")" != "$N" ]; then
  log "refusing: resume needs the same number of workers ($(cat "$OUT/workers.txt"))"; exit 2
fi
echo "$N" > "$OUT/workers.txt"
nvidia-smi -L | tee "$OUT/nvidia-smi-L-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu,power.draw \
  --format=csv -l 5 > "$OUT/gpu-usage-$SLURM_JOB_ID.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) > "$OUT/source-sha256-$SLURM_JOB_ID.txt"

cd "$CORE" || exit 2
timeout 5m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes-$SLURM_JOB_ID.json" --workers 4
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes-$SLURM_JOB_ID.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

COMMIT=$(cat $VX/DEPLOYED_COMMIT)
PIDS=()
for i in $(seq 0 $((N - 1))); do
  if [ "$N" -eq 1 ]; then W="$OUT/gen-C4096-single"; SH=(); else W="$OUT/gen-C4096-s$i"; SH=(--shard "$i/$N"); fi
  log "BEGIN worker $i on GPU ${GPUS[$i]} -> $W"
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / N)) \
    timeout --signal=TERM --kill-after=5m 210m "$PY" -B -s -m verlx_harness.backends.hf_continue \
      --ultron-core "$CORE" --model-cfg configs/models/qwen3.8-27b-nf4.json --prompts "$VX/p3cal/prompts.jsonl" \
      --manifest "$MAN" --source "$SRC" --out "$W" --verlx-commit "$COMMIT" --resume "${SH[@]}" \
      > "$OUT/worker-$i-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
done
RC=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}"; rc=$?
  log "END worker $i rc=$rc"
  echo "worker$i $rc" >> "$OUT/steps.txt"
  [ $rc -eq 0 ] || RC=$rc
done

if [ $RC -eq 0 ]; then
  if [ "$N" -eq 1 ]; then SHARDS=("$OUT/gen-C4096-single"); else SHARDS=("$OUT"/gen-C4096-s*); fi
  "$PY" -I -B "$VX/tools/p3inf_merge_shards.py" --prompts "$VX/p3cal/prompts.jsonl" --out "$OUT/gen-C4096" "${SHARDS[@]}"
  RC=$?
  log "merge rc=$RC"
fi
# no scoring here: grading runs in the qualified sandbox in a separate, owner-approved CPU job.
( cd "$SRC" && sha256sum run.json generations-r*.jsonl ) | diff -q - "$OUT/source-sha256-$SLURM_JOB_ID.txt" >/dev/null \
  || log "WARNING: source run files changed during the job"
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$OUT/nvidia-smi-$SLURM_JOB_ID.csv" -type f | head -5 > "$OUT/model-files-newer.txt"
[ -s "$OUT/model-files-newer.txt" ] && log "WARNING: model files modified during the job"
log "steps:"; cat "$OUT/steps.txt"
log "done rc=$RC"
exit $RC
