#!/bin/bash
# VERL-X P3 dev calibration pilot: executable grading of every arm's saved generations with code_exec_v3.
# PREPARED, NOT SUBMITTED. Inputs: $VERLX_GEN holds ULTRON's gen/ and gen-greedy/ plus the frontier
# arms' generations-<arm>-r<rep>.jsonl copied from the subscription runner (hash-listed in GEN_MANIFEST).
# CPU only. Runs model-generated code ONLY inside the qualified Apptainer sandbox:
# tools/p2_grade.py refuses (exit 3) unless the record passes qualification_failure(),
# which needs the owner's approval in the record. Submission needs explicit owner approval.
#
# /dev/shm settle (MEASURED job <job-id>): about 8 s after job start the node removes every
# /dev/shm entry the user owns, with no step running (not the Slurm prolog/epilog/healthcheck,
# not OOM). A canary waits for that cleanup before the work root is created; a later vanish
# is still caught per run (WorkDirLost -> infra_error, one retry).
#
#SBATCH --job-name=verlx-p3cal-grade
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=verlx-p3cal-grade-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
RECORD=${VERLX_RECORD:?set VERLX_RECORD to the owner-approved qualification record}
IMG=${VERLX_SIF:-$U/verlx/sandbox/images/python312.sif}
GEN=${VERLX_GEN:?set VERLX_GEN to the directory of generation files to grade}
SECCOMP=$VX/sandbox/seccomp/verlx-deny.json
OUT=$U/verlx/p3calgrade-$SLURM_JOB_ID
mkdir -p "$OUT" || exit 2
log() { echo "[$(date -Is)] $*"; }

module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) code=$(cat "$VX/DEPLOYED_COMMIT" 2>/dev/null)"
log "image sha256=$(sha256sum "$IMG" | cut -c1-64) record sha256=$(sha256sum "$RECORD" | cut -c1-64)"
( cd "$GEN" && find . -name "generations-*.jsonl" -type f | sort | xargs sha256sum ) > "$OUT/GEN_MANIFEST.sha256"
log "generation files: $(wc -l < "$OUT/GEN_MANIFEST.sha256")"

CANARY=/dev/shm/verlx-settle-$SLURM_JOB_ID
( umask 077; : > "$CANARY" )
for i in $(seq 1 300); do [ -e "$CANARY" ] || break; sleep 0.1; done
if [ -e "$CANARY" ]; then log "shm settle: no cleanup seen in 30 s"; rm -f "$CANARY"; else log "shm settle: cleanup seen after ~$((i / 10)) s"; fi

SHM=/dev/shm/verlx-sbx
mkdir -p "$SHM" && [ -O "$SHM" ] && [ ! -L "$SHM" ] && chmod 700 "$SHM" || { log "unsafe $SHM"; exit 2; }
STEP="srun --overlap -n1 -c1 --mem=1G --quiet"
cd "$VX" || exit 2
RC=0
while read -r _ rel; do
  f=${rel#./}; d=$(dirname "$f"); name=$(basename "$f" .jsonl)
  tag=$(echo "$d-$name" | tr '/.' '__')
  timeout --signal=KILL 20m /usr/bin/python3 -I tools/p2_grade.py --gen "$GEN/$d" --gen-file "$(basename "$f")" \
    --out "$OUT/$tag" --apptainer "$APT" --image "$IMG" --record "$RECORD" --seccomp-profile "$SECCOMP" \
    --work-root "$SHM" --step-prefix "$STEP" --diag-log "$OUT/$tag/diag.jsonl" > "$OUT/$tag.log" 2>&1
  rc=$?; log "graded $f rc=$rc"; [ $rc -eq 0 ] || RC=$rc
done < "$OUT/GEN_MANIFEST.sha256"
log "grade rc=$RC"
sacct -j "$SLURM_JOB_ID" -o JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS -P > "$OUT/sacct-steps.txt" 2>/dev/null
log "results in $OUT"
