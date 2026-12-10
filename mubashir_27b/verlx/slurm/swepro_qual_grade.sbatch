#!/bin/bash
# SWE-bench Pro CPU qualification, job 2: gold / empty patch under OUR grade path, plus exec latency.
# Owner standing authorisation 2026-10-18 (docs/AUTHORIZATION_LOG.md 17:50 EDT, VERLX-Harness-p3).
# CPU only, no GPU, no model. Image code runs only inside `apptainer exec` with common.BASE_FLAGS,
# --network none and a fresh per-run ext3 overlay (tools/swepro_qual.py). Uses the SIFs from job <job-id>.
#   SWEPRO_KINDS=gold|empty|gold,empty   SWEPRO_LATENCY=1 to measure start-up latency first.
#   Phase 2: SWEPRO_INPUTS (default inputs), SWEPRO_SIF (default sif), SWEPRO_ONLY (idx subset), SWEPRO_TIMEOUT (s).
#
#SBATCH --job-name=verlx-swepro-grade
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=swepro-grade-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
KINDS=${SWEPRO_KINDS:-gold,empty}
IN=$Q/${SWEPRO_INPUTS:-inputs}
SIFD=$Q/${SWEPRO_SIF:-sif}
ONLY=${SWEPRO_ONLY:-}
TMO=${SWEPRO_TIMEOUT:-1800}
EXTRA=${SWEPRO_EXTRA:-}; EXTRA=${EXTRA//,/ }
[ -n "${SWEPRO_PATCH_DIR:-}" ] && EXTRA="$EXTRA --patch-dir $Q/$SWEPRO_PATCH_DIR"   # pilot grading (kind agent)   # phase 4: "--repo-bind[,--delete-sif-after]" (comma-separated)
OUT=$Q/grade-$SLURM_JOB_ID
log() { echo "[$(date -Is)] $*"; }
case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) code=$(cat "$VX/DEPLOYED_COMMIT") kinds=$KINDS"
log "inputs=$IN sif=$SIFD only=${ONLY:-all} timeout=$TMO extra=${EXTRA:-none}"
sha256sum "$SIFD"/swepro-*.sif
cd "$VX" || exit 2
if [ "${SWEPRO_LATENCY:-0}" = 1 ]; then
  timeout --signal=KILL 15m /usr/bin/python3 -I -B tools/swepro_qual.py latency --inputs "$IN" \
    --sif-src "$SIFD" --out "$OUT-latency" --apptainer "$APT" --n 20
  log "latency rc=$?"
fi
timeout --signal=KILL 115m /usr/bin/python3 -I -B tools/swepro_qual.py grade --inputs "$IN" \
  --sif-src "$SIFD" --tasks "$IN/v2tasks" --out "$OUT" --apptainer "$APT" --kinds "$KINDS" --timeout "$TMO" \
  ${ONLY:+--only "$ONLY"} $EXTRA
log "grade rc=$?"
# Phase 4: never leave an extracted /app copy or /tmp scratch behind, even if the driver was killed.
for d in "$OUT"/*/app "$OUT"/*/tmp "$OUT"/*/home; do [ -d "$d" ] && [ ! -L "$d" ] && { chmod -R u+w "$d" 2>/dev/null; rm -rf "$d"; log "cleanup removed $d"; }; done
rm -f "$OUT"/*/overlay.img
sacct -j "$SLURM_JOB_ID" -o JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS -P > "$OUT/sacct.txt" 2>/dev/null
log "done; results in $OUT"
