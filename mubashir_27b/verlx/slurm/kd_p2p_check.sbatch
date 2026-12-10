#!/bin/bash
# J-S2a diagnostic: two-A30 copy integrity for --placement split2 (tools/kd_p2p_check.py). No model, no data.
# About 1-2 min on 2 A30s (<= 0.17 GPU-h at the 5-min limit). Owner approval in KD_APPROVED_BY (J-S2a budget).
#SBATCH --job-name=kd-p2p-check
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --output=kd-p2p-check-%j.out
export KD_GPUS=2
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 1
"$PY" -B -s "$VX/tools/kd_p2p_check.py" --out "$OUT/p2p.json"
RC=$?
log "done rc=$RC (0 = direct cuda:0 <-> cuda:1 copies exact)"
(cd "$OUT" && sha256sum ./* > SHA256SUMS)
exit $RC
