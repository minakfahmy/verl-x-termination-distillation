#!/bin/bash
# VERL-X P2 DIAGNOSTIC re-grade (NOT an official score) of the saved Qwen generations (job <job-id>):
# lenient parse of the malformed responses, dev-dl-006 with restored shared-node assets, and a strict
# replay of all 32 responses with the per-run execution log. No generation, no GPU.
# Runs model-generated code ONLY inside the qualified Apptainer sandbox: tools/p2_diag_regrade.py
# refuses (exit 3) unless the record passes qualification_failure(). The official run directory
# (VERLX_OFFICIAL) is only read; its hashes are checked before and after (exit 4 on change).
# Submission needs explicit owner approval.
#
# /dev/shm settle (MEASURED job <job-id>): about 8 s after job start the node removes every
# /dev/shm entry the user owns, with no step running (not the Slurm prolog/epilog/healthcheck,
# not OOM). A canary waits for that cleanup before the work root is created; a later vanish
# is still caught per run (WorkDirLost -> infra_error, one retry).
#
#SBATCH --job-name=verlx-p2-diag
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=verlx-p2-diag-%j.out

set -uo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
RECORD=${VERLX_RECORD:?set VERLX_RECORD to the owner-approved qualification record}
IMG=${VERLX_SIF:-$U/verlx/sandbox/images/python312.sif}
GEN=${VERLX_GEN:-$VX/p2/runs/p2gen-<job-id>/gen}
OFFICIAL=${VERLX_OFFICIAL:-$VX/p2/runs/p2grade-<job-id>}
SECCOMP=$VX/sandbox/seccomp/verlx-deny.json
OUT=$U/verlx/p2diag-$SLURM_JOB_ID
mkdir -p "$OUT" || exit 2
log() { echo "[$(date -Is)] $*"; }

module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) code=$(cat "$VX/DEPLOYED_COMMIT" 2>/dev/null)"
log "image sha256=$(sha256sum "$IMG" | cut -c1-64) record sha256=$(sha256sum "$RECORD" | cut -c1-64)"
log "generations sha256=$(sha256sum "$GEN/generations-r1.jsonl" | cut -c1-64)"
log "official results sha256=$(sha256sum "$OFFICIAL/results.jsonl" | cut -c1-64)"

CANARY=/dev/shm/verlx-settle-$SLURM_JOB_ID
( umask 077; : > "$CANARY" )
for i in $(seq 1 300); do [ -e "$CANARY" ] || break; sleep 0.1; done
if [ -e "$CANARY" ]; then log "shm settle: no cleanup seen in 30 s"; rm -f "$CANARY"; else log "shm settle: cleanup seen after ~$((i / 10)) s"; fi

SHM=/dev/shm/verlx-sbx
mkdir -p "$SHM" && [ -O "$SHM" ] && [ ! -L "$SHM" ] && chmod 700 "$SHM" || { log "unsafe $SHM"; exit 2; }
STEP="srun --overlap -n1 -c1 --mem=1G --quiet"
cd "$VX" || exit 2
timeout --signal=KILL 15m /usr/bin/python3 -I tools/p2_diag_regrade.py --gen "$GEN" --official "$OFFICIAL" \
  --out "$OUT" --coverage-items dev-dl-006 --replay-all \
  --apptainer "$APT" --image "$IMG" --record "$RECORD" --seccomp-profile "$SECCOMP" \
  --work-root "$SHM" --step-prefix "$STEP" --diag-log "$OUT/diag.jsonl" > "$OUT/grade.log" 2>&1
log "diag rc=$?"
sacct -j "$SLURM_JOB_ID" -o JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS -P > "$OUT/sacct-steps.txt" 2>/dev/null
log "results in $OUT"
