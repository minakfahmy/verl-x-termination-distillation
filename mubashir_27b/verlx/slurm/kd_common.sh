# Shared preflight for the CS541 KD qualification jobs (slurm/kd_*.sbatch). Sourced, never run directly.
# PREPARED, NOT SUBMITTED: every job needs its own owner approval (cs541 research-use confirmation Q7 first).
#
# kd_preflight NEED_FREE_GIB   refuses unless: an owner approval is recorded in KD_APPROVED_BY (an operator
#                              declaration, not authentication), no other job of this name is queued or running,
#                              the per-name flock is free (kernel-held; released when the job ends; never
#                              reclaimed by hand), the deploy is read-only with a DEPLOYED_COMMIT,
#                              exactly KD_GPUS A30s (0 = CPU job) are allocated, and scratch has the free space.
# kd_lock_resource PATH        per-path lock (score stores, pilot work dirs) so no two jobs write the same files.
set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
KD=$U/kd
STUDENT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models/Qwen3.8-27B          # read-only; never written
TEACHER=${KD_TEACHER:-$KD/teacher/Qwen3.8-Flash-Next-FP8@236dfdf285}   # created only by the approved download
PY=$U/gpuperf/env/kern-py311/bin/python                                  # transformers 5.17, peft, bnb, fla
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy (code-kd-<sha>)}
CORE=${ULTRON_CODE:-$U/code-2ea87a9}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/gpuperf/cache-kern TRITON_CACHE_DIR=$U/gpuperf/cache-kern/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$VX
export CUBLAS_WORKSPACE_CONFIG=:4096:8    # deterministic cuBLAS; required by kd/trainer.enforce_determinism (H4 <job-id>)
log() { echo "[$(date -Is)] $*"; }
refuse() { log "REFUSING: $*"; exit 2; }

kd_lock() {                # kd_lock NAME: kernel flock on a lock file that is never deleted (review 9e1c3a35 N5).
  # The kernel releases it when this job's processes end, so there is no stale-lock reclamation and no race on it.
  local f=$KD/locks/$1.lock fd
  mkdir -p "$KD/locks" || refuse "cannot create $KD/locks"
  exec {fd}>>"$f" || refuse "cannot open $f"
  flock -n "$fd" || refuse "lock $f is held by another job ($(cat "$f.holder" 2>/dev/null || echo unknown))"
  echo "$SLURM_JOB_ID $(hostname) $(date -Is)" > "$f.holder"
  LOCKFDS+=("$fd")
}

kd_lock_resource() {       # per-path lock: no two jobs write the same store or work dir
  kd_lock "res-$(printf '%s' "$(readlink -m "$1")" | sha256sum | cut -c1-16)"
}

kd_release() {             # the kernel drops flocks at exit; also stop the GPU sampler
  [ -n "${SAMPLER:-}" ] && kill "$SAMPLER" 2>/dev/null
  return 0
}

kd_preflight() {
  local need_gib=${1:-50} name=${SLURM_JOB_NAME:?not inside a Slurm job} me=${SLURM_JOB_ID}
  LOCKFDS=()
  [ -n "${KD_APPROVED_BY:-}" ] || refuse "no owner approval recorded (export KD_APPROVED_BY='<name> <date> <approval ref>')"
  local others
  others=$(squeue -h -u "$USER" -n "$name" -t PENDING,RUNNING,CONFIGURING -o %i 2>/dev/null) \
    || refuse "squeue failed: cannot check for duplicate jobs"
  others=$(printf '%s\n' "$others" | grep -vx "$me" | grep . || true)
  [ -z "$others" ] || refuse "another $name job is queued or running: $others"
  trap kd_release EXIT
  kd_lock "$name"
  [ -s "$VX/DEPLOYED_COMMIT" ] || refuse "VERLX_CODE has no DEPLOYED_COMMIT"
  # bound into every real training run's identity by kd_train.py train, so a resume on another deploy is refused
  export KD_COMMIT; KD_COMMIT=$(cat "$VX/DEPLOYED_COMMIT")
  # Fable R1 L8: the whole deploy must be read-only (was: one file)
  local wfile; wfile=$(find "$VX" -writable -type f -print -quit 2>/dev/null)
  [ -z "$wfile" ] || refuse "deploy is writable (must be read-only): $wfile"
  local free; free=$(df --output=avail -BG "$KD" | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$need_gib" ] || refuse "scratch has ${free} GiB free, need ${need_gib}"
  local want=${KD_GPUS:-1}
  IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
  if [ "$want" -gt 0 ]; then
    [ "${#GPUS[@]}" -eq "$want" ] || refuse "expected $want GPU(s), got '${CUDA_VISIBLE_DEVICES:-none}'"
    nvidia-smi --query-gpu=name --format=csv,noheader | grep -qv "A30" && [ -z "${KD_ALLOW_ANY_GPU:-}" ] \
      && refuse "qualification evidence must come from A30s (set KD_ALLOW_ANY_GPU=1 to override knowingly)"
  else
    [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || [ "${#GPUS[@]}" -eq 0 ] || refuse "CPU job was given GPUs"
  fi
  OUT=$KD/runs/$name-$me
  mkdir -p "$OUT" || refuse "cannot create $OUT"
  # exact package versions are enforced, not just printed (review 5ea60e18 M1)
  "$PY" -B -s "$VX/slurm/kd_pins.py" "$VX/slurm/kd_pins.json" > "$OUT/pins.txt" 2>&1 \
    || refuse "pinned environment mismatch: $(grep 'PIN MISMATCH' "$OUT/pins.txt" || tail -3 "$OUT/pins.txt")"
  { echo "job=$me name=$name host=$(hostname) approved_by=$KD_APPROVED_BY";
    [ -n "${KD_ALLOW_ANY_GPU:-}" ] && echo "OVERRIDE KD_ALLOW_ANY_GPU=$KD_ALLOW_ANY_GPU (non-A30 evidence allowed)";
    echo "verlx=$(cat "$VX/DEPLOYED_COMMIT") core=$(cat "$CORE/DEPLOYED_COMMIT" 2>/dev/null)";
    echo "gpus=${CUDA_VISIBLE_DEVICES:-} limit=$(squeue -h -j "$me" -o %l)"; } | tee "$OUT/job.txt"
  if [ "$want" -gt 0 ]; then
    nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv > "$OUT/nvidia-smi.csv"
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv -l 5 \
      > "$OUT/gpu-usage.csv" 2>/dev/null &
    SAMPLER=$!
  fi
  touch "$OUT/.start"
}

# seconds left in the allocation minus a margin, for `timeout`
kd_time_left() {
  local margin=${1:-300}
  squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' -v m="$margin" \
    '{ if (NF==4) s=$1*86400+$2*3600+$3*60+$4; else if (NF==3) s=$1*3600+$2*60+$3; else s=$1*60+$2; print s-m }'
}

kd_student_integrity() {
  ( cd "$CORE" && timeout 8m /usr/bin/python3 -I -B tools/verify_model.py "$STUDENT" \
      data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/student-hashes.json" --workers 4 ) || return 1
  /usr/bin/python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
    "$OUT/student-hashes.json"
}

kd_teacher_integrity() {
  [ -f "$TEACHER/REVISION" ] || return 1
  # requires the one-time full-hash attestation (written after the approved download with
  # `kd_teacher.py verify --full-hash --write-attestation`), the pinned revision, unchanged shard sizes and mtimes,
  # a tokenizer byte-identical to the student's, and </think> == 248069
  "$PY" -B -s "$VX/tools/kd_teacher.py" verify --root "$TEACHER" --student-root "$STUDENT" --require-attestation \
    > "$OUT/teacher-verify.json"
}

kd_after() {        # model files must be unchanged by the job
  find "$STUDENT" -newer "$OUT/.start" -type f | head -5 > "$OUT/student-files-newer.txt"
  [ -d "$TEACHER" ] && find "$TEACHER" -newer "$OUT/.start" -type f | head -5 > "$OUT/teacher-files-newer.txt"
  [ -s "$OUT/student-files-newer.txt" ] && log "WARNING: student model files modified during the job"
  [ -s "$OUT/teacher-files-newer.txt" ] 2>/dev/null && log "WARNING: teacher files modified during the job"
  ( cd "$OUT" && find . -type f \( -name '*.json' -o -name '*.pt' \) -newer .start -print0 | xargs -0 sha256sum > SHA256SUMS )
}
