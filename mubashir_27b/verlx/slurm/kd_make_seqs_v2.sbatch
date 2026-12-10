#!/bin/bash
# J-T1 v2 sequences (owner-signed criterion 2026-10-30, docs/kd_phase5_5_20261030/JT1_V2_CRITERION_PROPOSED.md, section 1).
# CPU only, 0 GPU-h: tokenises this deploy's own tools/ source into 4 x 12288, 2 x 8192, 2 x 4096 sequences, skipping
# any candidate that shares a 64-token window with an earlier qualification file, and prints the sha256 that goes into
# the signed document before its digest is frozen. No model is loaded and nothing is scored.
#
# export VERLX_CODE=$U/verlx/code-kd-<sha> KD_APPROVED_BY="..."; sbatch --export=ALL slurm/kd_make_seqs_v2.sbatch
#SBATCH --job-name=kd-make-seqs-v2
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=kd-make-seqs-v2-%j.out
export KD_GPUS=0
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 1
export CUDA_VISIBLE_DEVICES=""
EXCL=()
for f in "$KD"/runs/kd-teacher-qual-*/qual_seqs.jsonl; do [ -f "$f" ] && EXCL+=(--exclude "$f"); done
[ "${#EXCL[@]}" -eq 4 ] || refuse "expected the two earlier J-T1 sequence files, found $(( ${#EXCL[@]} / 2 ))"
"$PY" -B -s "$VX/tools/kd_make_seqs.py" --tokenizer "$TEACHER" --src "$VX/tools" --counts 12288:4,8192:2,4096:2 \
  --id-prefix v2 "${EXCL[@]}" --fresh-window 64 --out "$OUT/v2_seqs.jsonl" || refuse "sequence build failed"
chmod a-w "$OUT/v2_seqs.jsonl"
log "v2_seqs sha256 $(sha256sum "$OUT/v2_seqs.jsonl" | cut -d' ' -f1)"
