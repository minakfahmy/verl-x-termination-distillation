#!/bin/bash
# SWE-bench Pro phase 3: ONE scripted, non-model agent episode through ApptainerExecutor on a qualified instance
# (docs/SWEPRO_QUALIFICATION.md §8). The gold patch is applied through the agent's own tool calls, the harness
# extracts the diff, and grade_v2 grades it in a fresh container. CPU only, no model, no GPU, network none.
#   SWEPRO_IDX=<idx in inputs-p3/instances.tsv>
#
#SBATCH --job-name=verlx-swepro-episode
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=swepro-episode-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
VX=${VERLX_CODE:?set VERLX_CODE to the read-only VERL-X deploy}
IDX=${SWEPRO_IDX:?set SWEPRO_IDX}
IN=$Q/${SWEPRO_INPUTS:-inputs-p3}
SIFD=$Q/${SWEPRO_SIF:-sif-p3}
EXTRA=${SWEPRO_EXTRA:-}   # phase 4: "--repo-bind"
log() { echo "[$(date -Is)] $*"; }
case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) code=$(cat "$VX/DEPLOYED_COMMIT") idx=$IDX"
cd "$VX" || exit 2
timeout --signal=KILL 85m /usr/bin/python3 -I -B tools/swepro_qual.py episode --idx "$IDX" --inputs "$IN" \
  --sif-src "$SIFD" --tasks "$IN/v2tasks" --out "$Q/episode-$SLURM_JOB_ID" --apptainer "$APT" --timeout 3000 $EXTRA
log "episode rc=$?"
