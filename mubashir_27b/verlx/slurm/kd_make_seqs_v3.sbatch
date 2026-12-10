#!/bin/bash
# J-T1 v3 sequences (Phase 5.6 proposal, docs/kd_phase5_6_20261030/ULTRON_JT1_V3_QUALIFICATION_PROPOSAL.md, section 6).
# CPU only, 0 GPU-h, no model loaded, nothing scored. Builds 16 fresh own-code sequences from this read-only deploy:
#   v3a: verlx_harness/kd/*.py          -> 4 x 12288, 4 x 8192
#   v3b: tests/test_kd_*.py             -> 4 x 12288, 4 x 4096
# Every candidate sharing a 64-token scored window with J-T1 (<job-id>, <job-id>), J-T1 v2 (<job-id>) or an earlier v3a
# row is skipped (corpus order, never wrapped). Prints the sha256 that is written into the proposal BEFORE its digest
# is frozen and before any teacher output on these sequences exists.
#
# export VERLX_CODE=$U/verlx/code-kd-<sha> KD_APPROVED_BY="..."; sbatch --export=ALL slurm/kd_make_seqs_v3.sbatch
#SBATCH --job-name=kd-make-seqs-v3
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=kd-make-seqs-v3-%j.out
export KD_GPUS=0
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 1
export CUDA_VISIBLE_DEVICES=""
EXCL=()
for f in "$KD"/runs/kd-teacher-qual-<job-id>/qual_seqs.jsonl "$KD"/runs/kd-teacher-qual-<job-id>/qual_seqs.jsonl \
         "$KD"/runs/kd-make-seqs-v2-<job-id>/v2_seqs.jsonl; do
  [ -f "$f" ] || refuse "missing earlier qualification file $f"
  EXCL+=(--exclude "$f")
done
"$PY" -B -s "$VX/tools/kd_make_seqs.py" --tokenizer "$TEACHER" --src "$VX/verlx_harness/kd" \
  --counts 12288:4,8192:4 --id-prefix v3a "${EXCL[@]}" --fresh-window 64 --out "$OUT/v3a.jsonl" || refuse "v3a build failed"
"$PY" -B -s "$VX/tools/kd_make_seqs.py" --tokenizer "$TEACHER" --src "$VX/tests" --glob 'test_kd_*.py' \
  --counts 12288:4,4096:4 --id-prefix v3b "${EXCL[@]}" --exclude "$OUT/v3a.jsonl" --fresh-window 64 \
  --out "$OUT/v3b.jsonl" || refuse "v3b build failed"
cat "$OUT/v3a.jsonl" "$OUT/v3b.jsonl" > "$OUT/v3_seqs.jsonl"
chmod a-w "$OUT/v3a.jsonl" "$OUT/v3b.jsonl" "$OUT/v3_seqs.jsonl"
for f in "${EXCL[@]}"; do [ "$f" = "--exclude" ] || log "excluded $(sha256sum "$f")"; done
log "v3_seqs sha256 $(sha256sum "$OUT/v3_seqs.jsonl" | cut -d' ' -f1) rows $(wc -l < "$OUT/v3_seqs.jsonl")"
