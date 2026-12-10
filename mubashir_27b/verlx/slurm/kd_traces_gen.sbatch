#!/bin/bash
# Phase 5.4 (O-15 Option B) SG-1: real student traces. 1x A30, INFERENCE ONLY (no backward pass, no weight change).
# Base student Qwen3.8-27B NF4 under the FROZEN C4096 policy (think 10,240 -> frozen cue -> answer 4,096) through
# tools/kd_drive.py rollout (drivers.generate: one fsynced row per attempt, resumable). Model output is saved as text
# and NEVER executed here; verification is slurm/kd_traces_grade.sbatch (qualified sandbox, CPU).
#   KD_TRACE_WORK=<inputs dir>  KD_TRACE_SLICE=<i>  [KD_TRACE_SEED=20261029]  [KD_RESUME_DIR=<run dir>]
#SBATCH --job-name=kd-traces-gen
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=kd-traces-gen-%j.out
# Fable R1 L8 / Phase 5.4 T9: sources kd_common.sh (approval, duplicate-job check, per-name flock, whole-deploy
# read-only check, exact GPU count + A30, pinned kern env, job record). Submit one job per slice with
# -J kd-traces-gen-<slice> (the per-name lock serialises equal names only). Generation itself still runs in the
# FROZEN C4096 inference env (GEN_PY), as SG-1 did; the kern env's pins are checked only as part of the preflight.
export KD_GPUS=1
source "${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}/slurm/kd_common.sh"
W=${KD_TRACE_WORK:?}; SL=${KD_TRACE_SLICE:?}; SEED=${KD_TRACE_SEED:-20261029}
[ "$SLURM_JOB_NAME" = "kd-traces-gen-$SL" ] || refuse "submit slice $SL with -J kd-traces-gen-$SL"
kd_preflight 10
GEN_PY=$U/env/ultron-gpu-py311/bin/python                   # the frozen C4096 inference env
FROZEN_SHA=REDACTED-IN-PORTFOLIO-EXPORT
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
unset CUBLAS_WORKSPACE_CONFIG                               # training-only setting; inference stays as SG-1 ran it
[ "$(sha256sum "$VX/p3conf/FROZEN_CONFIG_C4096.json" | cut -d' ' -f1)" = "$FROZEN_SHA" ] || refuse "frozen config hash"
[ ! -w "$W/prompts-$SL.jsonl" ] && [ -f "$W/isolation.json" ] || refuse "trace inputs missing or writable"
TOUT=${KD_RESUME_DIR:-$KD/traces/gen-$SL-$SLURM_JOB_ID}
if [ -n "${KD_RESUME_DIR:-}" ]; then
  [ "$(cat "$TOUT/verlx_commit.txt")" = "$(cat "$VX/DEPLOYED_COMMIT")" ] || refuse "resume needs the same deploy"
else
  mkdir -p "$KD/traces" && mkdir "$TOUT" || refuse "$TOUT exists"
  cat "$VX/DEPLOYED_COMMIT" > "$TOUT/verlx_commit.txt"
fi
kd_lock_resource "$TOUT"
echo "$SLURM_JOB_ID $(hostname) $(date -Is) slice=$SL seed=$SEED approved_by=$KD_APPROVED_BY" >> "$TOUT/jobs.txt"
log "host=$(hostname) job=$SLURM_JOB_ID core=$(cat $CORE/DEPLOYED_COMMIT) verlx=$(cat $VX/DEPLOYED_COMMIT) gpu=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv | tee "$TOUT/nvidia-smi-$SLURM_JOB_ID.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 10 \
  > "$TOUT/gpu-usage-$SLURM_JOB_ID.csv" 2>/dev/null &
SAMPLER2=$!; trap 'kill $SAMPLER2 2>/dev/null; kd_release' EXIT
touch "$TOUT/.start-$SLURM_JOB_ID"
( cd "$CORE" && timeout 8m /usr/bin/python3 -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
    data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$TOUT/model-hashes-$SLURM_JOB_ID.json" --workers 4 )
/usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$TOUT/model-hashes-$SLURM_JOB_ID.json" || { log "MODEL INTEGRITY FAILED: no inference"; exit 3; }
LIMIT=$(( $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF==4) s=$1*86400+$2*3600+$3*60+$4; else if (NF==3) s=$1*3600+$2*60+$3; else s=$1*60+$2; print s }') - 240 ))
[ "$LIMIT" -gt 600 ] || refuse "less than 14 min left"
cd "$VX" || exit 2
timeout --signal=TERM --kill-after=2m "${LIMIT}s" "$GEN_PY" -B -s tools/kd_drive.py rollout --ultron-core "$CORE" \
  --prompts "$W/prompts-$SL.jsonl" --out "$TOUT" --repeats 1 --seed "$SEED" \
  --isolation "$W/isolation.json" --heldout-sha256 "$(cat "$W/EXCLUSION_SUPERSET_MANIFEST.sha256")"
RC=$?
find "$ULTRON_MODEL_ROOT/Qwen3.8-27B" -newer "$TOUT/.start-$SLURM_JOB_ID" -type f | head -3 > "$TOUT/model-files-newer-$SLURM_JOB_ID.txt"
( cd "$TOUT" && sha256sum run.json generations-r1.jsonl 2>/dev/null > "SHA256SUMS-$SLURM_JOB_ID" )
log "done rc=$RC (124 = wall limit: rows so far are complete and fsynced; resume with KD_RESUME_DIR=$TOUT)"
exit $RC
