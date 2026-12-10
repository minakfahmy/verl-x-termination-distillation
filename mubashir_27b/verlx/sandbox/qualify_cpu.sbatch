#!/bin/bash
# VERL-X sandbox qualification on a CPU compute node.
# Site settings: export SBATCH_ACCOUNT and SBATCH_PARTITION (read by sbatch), add --exclude=<gpu nodes> on the
# command line if needed, and set KD_SCRATCH to the project scratch root.
# PREPARED, NEVER SUBMITTED by agents: submission needs explicit per-job owner approval
# (owner rule 2026-10-11). Trusted probe code only (sandbox/qualify.py); no model output runs.
# Every probe goes through ApptainerBackend.run, i.e. the exact grading path.
#
# Pass A (default for grading): no cgroup flags (they abort inside Slurm jobs, MEASURED in
#   an earlier probe job), in-container rlimits + one Slurm job step per run (-c1, --mem=1G).
#   /work under /dev/shm (charged to the step memory) and the deny-list seccomp profile.
# Pass B (control): rlimits only, no step, /work on the default tmp dir. Expected to FAIL
#   cpu_time (4 procs on 4 cpus), work_fill (host disk, per-file FSIZE only) and tmpfs_fill
#   (container /dev/shm is a 32G tmpfs that nothing bounds without the step; independent review).
# Pass C (attribution, independent review): pass A with RLIMIT_AS 512 MiB, so the memory check
#   is stopped by the rlimit (MemoryError) rather than the 1G step cgroup.
# Fill probes cap themselves at 1280 MiB and delete what they wrote.
# The record is unusable until the owner adds owner_approval by hand
# (docs/SANDBOX_QUALIFICATION.md). Expected wall: under 5 min.
# Diagnostics (after an earlier job where /dev/shm/verlx-sbx vanished mid pass A): each pass
# writes diag-pass*.jsonl (work_root metadata before/after every run, never contents) and a
# background sampler logs every change of the directory's lstat to shm-watch.log.
#
#SBATCH --job-name=verlx-sbx-qual3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/verlx-sbx-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to the project scratch root}
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
IMG=${VERLX_SIF:-$U/verlx/sandbox/images/python312.sif}
SECCOMP=$VX/sandbox/seccomp/verlx-deny.json
OUT=$U/verlx/sandbox/qual-$SLURM_JOB_ID
mkdir -p "$OUT" || exit 2
log() { echo "[$(date -Is)] $*"; }

module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) image=$IMG sha256=$(sha256sum "$IMG" | cut -c1-64)"
log "seccomp=$SECCOMP sha256=$(sha256sum "$SECCOMP" | cut -c1-64)"
# Fixed path: work_root is pinned in limit_layer, so grading jobs must use the same one.
# /dev/shm is world-writable, so refuse a directory someone else created. Per-run dirs inside
# it are removed by the backend; the parent stays (grade one run at a time per node).
SHM=/dev/shm/verlx-sbx
mkdir -p "$SHM" && [ -O "$SHM" ] && [ ! -L "$SHM" ] && chmod 700 "$SHM" || { log "unsafe $SHM"; exit 2; }
cat /proc/self/cgroup > "$OUT/host-cgroup.txt" 2>/dev/null
ls -ld /dev/shm "$SHM" > "$OUT/shm-start.txt" 2>&1
( prev=""; while :; do
    cur=$(stat -c '%i %U %a %F' "$SHM" 2>&1)
    [ "$cur" != "$prev" ] && echo "$(date +%s.%N | cut -c1-14) $cur" && prev=$cur
    sleep 0.2
  done ) > "$OUT/shm-watch.log" 2>&1 &
WATCH=$!

STEP="srun --overlap -n1 -c1 --mem=1G --quiet"
timeout --signal=KILL 8m /usr/bin/python3 -I "$VX/sandbox/qualify.py" run --apptainer "$APT" \
  --image "$IMG" --out "$OUT/record-step.json" --step-prefix "$STEP" \
  --seccomp-profile "$SECCOMP" --work-root "$SHM" --diag-log "$OUT/diag-passA.jsonl" > "$OUT/passA.log" 2>&1
log "passA rc=$?"
timeout --signal=KILL 8m /usr/bin/python3 -I "$VX/sandbox/qualify.py" run --apptainer "$APT" \
  --image "$IMG" --out "$OUT/record-rlimit.json" --seccomp-profile "$SECCOMP" > "$OUT/passB.log" 2>&1
log "passB rc=$?"
timeout --signal=KILL 8m /usr/bin/python3 -I "$VX/sandbox/qualify.py" run --apptainer "$APT" \
  --image "$IMG" --out "$OUT/record-as512.json" --step-prefix "$STEP" --address-space 536870912 \
  --seccomp-profile "$SECCOMP" --work-root "$SHM" --diag-log "$OUT/diag-passC.jsonl" > "$OUT/passC.log" 2>&1
log "passC rc=$?"
kill "$WATCH" 2>/dev/null
ps -u "$USER" -o pid,ppid,etime,args > "$OUT/ps-after.txt" 2>&1
squeue -h -s -j "$SLURM_JOB_ID" -o "%i %j" > "$OUT/steps-after.txt" 2>&1
sacct -j "$SLURM_JOB_ID" -o JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS -P > "$OUT/sacct-steps.txt" 2>/dev/null
log "records in $OUT; owner review and approval required before use"
