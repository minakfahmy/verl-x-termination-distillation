#!/bin/bash
# Sealed-test evaluation of ONE arm under the frozen C4096 path (tools/kd_drive.py eval; verlx_harness/kd/drivers.py).
# PREPARED, NOT SUBMITTED. Needs: the custodian's sealed test (public items file + write-once evaluation manifest) and
# its PUBLISHED digest (pre-registration freeze commit), J-C0 on this exact deploy, and for A2/A3/A4 the exported
# adapter of an accepted training run; each job needs its own owner approval (KD_APPROVED_BY).
# Confirmatory only: this wrapper never passes --development. kd_drive.py eval refuses BEFORE any model load unless
# --eval-manifest verifies against --expected-sha256 (unchanged, read-only, exactly these items), the arm / adapter
# pairing is consistent (T0 without adapter; A2/A3/A4 with an adapter whose KD_IDENTITY.json names that arm).
# One arm per job; adapters are applied UNMERGED to the same NF4 base for every arm; T0's rows also give T0-F.
# Cost: frozen per-row path, ~10 tok/s decode (P3 rate). Per sample at most 10,240 think + cue + 4,096 answer tokens
#   -> <= ~1,440 s; 100 items x 2 repeats = 200 samples -> <= ~80 h worst case per arm on 1 A30 (typical rows end
#   earlier: unmeasured). generate() resumes a run dir with the same identity, so this job is resubmitted with the
#   SAME KD_EVAL_OUT until every row exists: 24 h x 1 A30 = 24 GPU-h hard cap per submission.
#SBATCH --job-name=kd-drive-eval
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=kd-drive-eval-%j.out
export KD_GPUS=1
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 20
# the frozen C4096 path runs in the frozen inference env, exactly as the SG-1 rollouts did (kd_traces_gen.sbatch);
# the training-only deterministic cuBLAS setting is not part of that configuration
GEN_PY=$U/env/ultron-gpu-py311/bin/python
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
unset CUBLAS_WORKSPACE_CONFIG
ARM=${KD_EVAL_ARM:?set KD_EVAL_ARM to T0, A2 (S), A3 (D1) or A4 (D2)}
ITEMS=${KD_EVAL_ITEMS:?set KD_EVAL_ITEMS to the sealed test public items JSONL}
MAN=${KD_EVAL_MANIFEST:?set KD_EVAL_MANIFEST to the write-once evaluation manifest}
SHA=${KD_EVAL_SHA256:?set KD_EVAL_SHA256 to the PUBLISHED manifest digest (pre-registration freeze commit)}
TPL=${KD_EVAL_TEMPLATE:?set KD_EVAL_TEMPLATE to the frozen prompt template}
EOUT=${KD_EVAL_OUT:?set KD_EVAL_OUT to the persistent run dir of this arm (resubmissions continue it)}
ADAPTER=()
if [ "$ARM" != "T0" ]; then
  [ -n "${KD_EVAL_ADAPTER:-}" ] || refuse "arm $ARM needs KD_EVAL_ADAPTER (the exported adapter dir)"
  [ ! -w "$KD_EVAL_ADAPTER" ] || refuse "adapter dir must be read-only"
  ADAPTER=(--adapter "$KD_EVAL_ADAPTER")
fi
[ ! -w "$MAN" ] || refuse "evaluation manifest must be read-only"
kd_lock_resource "$EOUT"                             # one job per run dir
kd_student_integrity || refuse "student integrity 32/32 failed: no generation"
LEFT=$(kd_time_left 300)
timeout --signal=TERM --kill-after=2m "${LEFT}s" "$GEN_PY" -B -s "$VX/tools/kd_drive.py" eval \
  --ultron-core "$CORE" --items "$ITEMS" --template "$TPL" --eval-manifest "$MAN" --expected-sha256 "$SHA" \
  --arm "$ARM" ${ADAPTER[@]+"${ADAPTER[@]}"} --repeats 1,2 --out "$EOUT"
RC=$?
kd_after
log "done rc=$RC (0 = every row written; 4 = memory stop; 1 = row errors; 124 = time limit: resubmit to resume; run: $EOUT)"
exit $RC
