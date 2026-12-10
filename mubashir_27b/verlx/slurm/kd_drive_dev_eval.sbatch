#!/bin/bash
# DEVELOPMENT evaluation of ONE arm (T0, S or D1) under the frozen C4096 path: tools/kd_drive.py eval
# --development (Phase 5.8, readiness defect D4; stage 5 of the first pilot). PREPARED, NEVER SUBMITTED: each job
# needs its own owner approval (KD_APPROVED_BY). Results are DEVELOPMENT / ENGINEERING ONLY: never confirmatory, never
# a study result (the confirmatory launcher is slurm/kd_drive_eval.sbatch, which never passes --development).
# D2 (A4 (D2)) is WITHHELD (verlx_harness/kd/withhold.py) and refused here before anything loads.
# kd_drive.py eval --development refuses, BEFORE any model load, any dev item overlapping the training side
# (KD_DEV_EXCLUDE: the C1 clearance / selected rows / attestation, by id, statement and content digest) or the
# held-out set (KD_DEV_HELDOUT_MANIFEST by id and content digest, KD_DEV_FAMILIES by contest family; the manifest is
# verified against the custodian's SEALED digest KD_DEV_HELDOUT_SHA256 when set, else against the PROVISIONAL superset
# <redacted>, recorded as provisional), and an adapter whose KD_IDENTITY.json does not name the arm.
# Cost (readiness section 1 stage 5): frozen per-row path, ~10 tok/s decode; <= ~1,440 s per sample worst case,
#   ~693 s realistic. This launcher allows at most 4 samples (items x repeats) per job: 2 items x 1 repeat ~ 0.4 GPU-h
#   realistic, ~0.8 worst case + load; hard cap --time 1:30:00 = 1.5 GPU-h on 1 A30. T0, S and D1 = 3 jobs.
#
# export VERLX_CODE=$U/verlx/code-kd-<sha> KD_EXPECT_COMMIT=<sha> KD_EVAL_ARM=T0|S|D1 [KD_EVAL_ADAPTER=<read-only dir>]
#        KD_DEV_ITEMS=<dev items JSONL> KD_DEV_TEMPLATE=<frozen template> KD_DEV_EXCLUDE=<file>[,<file>...]
#        KD_DEV_HELDOUT_MANIFEST=<manifest> [KD_DEV_HELDOUT_SHA256=<sealed digest>] KD_DEV_FAMILIES=<families.json>
#        KD_DEV_OUT=$KD/eval/dev-<name> [KD_DEV_REPEATS=1] KD_APPROVED_BY="..."
#        sbatch --export=ALL slurm/kd_drive_dev_eval.sbatch
#SBATCH --job-name=kd-drive-dev-eval
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=kd-drive-dev-eval-%j.out
export KD_GPUS=1
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 20
# the deploy must be the commit the approval names (kd_preflight checks it is read-only and has a DEPLOYED_COMMIT)
WANT=${KD_EXPECT_COMMIT:?set KD_EXPECT_COMMIT to the deployed commit named in the approval}
[ "$(cat "$VX/DEPLOYED_COMMIT")" = "$WANT" ] || refuse "deploy is $(cat "$VX/DEPLOYED_COMMIT"), approval names $WANT"
# the frozen C4096 path runs in the frozen inference env (as kd_drive_eval.sbatch / kd_traces_gen.sbatch)
GEN_PY=$U/env/ultron-gpu-py311/bin/python
export ULTRON_MODEL_ROOT=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/resume-ai/models
unset CUBLAS_WORKSPACE_CONFIG
REQ=${KD_EVAL_ARM:?set KD_EVAL_ARM to T0, S or D1 (study labels accepted; verlx_harness/kd/arm_names.py)}
ARM=$("$GEN_PY" -B -s -c 'import sys; from verlx_harness.kd.arm_names import internal; print(internal(sys.argv[1]))' \
  "$REQ") || refuse "arm $REQ: unknown arm"
case "$ARM" in
  T0|S|D1) ;;
  D2)
    "$GEN_PY" -B -s -c 'import sys; from verlx_harness.kd.withhold import refuse_real_d2; refuse_real_d2(sys.argv[1])' \
      "kd_drive_dev_eval.sbatch" || refuse "arm $REQ: D2 is withheld (verlx_harness/kd/withhold.py)"
    refuse "arm $REQ: this launcher is limited to T0, S and D1" ;;
  *) refuse "arm $REQ: this launcher is limited to T0, S and D1" ;;
esac
ITEMS=${KD_DEV_ITEMS:?set KD_DEV_ITEMS to the development items JSONL (public fields only)}
TPL=${KD_DEV_TEMPLATE:?set KD_DEV_TEMPLATE to the frozen prompt template}
EXCL=${KD_DEV_EXCLUDE:?set KD_DEV_EXCLUDE to the training side (comma-separated: clearance, selected rows, attestation)}
HELD=${KD_DEV_HELDOUT_MANIFEST:?set KD_DEV_HELDOUT_MANIFEST (sealed manifest, or the provisional superset manifest)}
EOUT=${KD_DEV_OUT:?set KD_DEV_OUT to the development run dir of this arm (basename dev-*)}
REPS=${KD_DEV_REPEATS:-1}
case "$(basename "$EOUT")" in dev-*) ;; *) refuse "KD_DEV_OUT basename must start with dev- (development label)" ;; esac
[[ "$REPS" =~ ^[1-9](,[1-9])*$ ]] || refuse "KD_DEV_REPEATS must be a comma list of repeat numbers, e.g. 1 or 1,2"
N_ITEMS=$(grep -c . "$ITEMS") || refuse "cannot read $ITEMS"
N_REPS=$(awk -F, '{print NF}' <<< "$REPS")
[ $((N_ITEMS * N_REPS)) -le 4 ] || refuse "$N_ITEMS items x $N_REPS repeats > 4 samples: over this launcher's time cap"
ISO=()
IFS=',' read -r -a XS <<< "$EXCL"
for x in "${XS[@]}"; do
  [ -f "$x" ] && [ ! -w "$x" ] || refuse "training-side exclusion $x must exist and be read-only"
  ISO+=(--dev-exclude "$x")
done
[ ! -w "$HELD" ] || refuse "held-out manifest must be read-only"
if [ -n "${KD_DEV_HELDOUT_SHA256:-}" ]; then
  ISO+=(--heldout-sha256 "$KD_DEV_HELDOUT_SHA256"); HSTAT="sealed digest $KD_DEV_HELDOUT_SHA256"
else
  HSTAT="PROVISIONAL superset <redacted> (not the custodian's seal)"
fi
# families are REQUIRED here: held-out manifests carry ids + digests only, so a held-out problem under a new id is
# caught only by its contest family (verlx_harness/kd/isolation.py check_dev_items)
FAM=${KD_DEV_FAMILIES:?set KD_DEV_FAMILIES to a families JSON covering the dev items and the held-out manifest ids}
[ -f "$FAM" ] && [ ! -w "$FAM" ] || refuse "families file $FAM must exist and be read-only"
ISO+=(--families "$FAM")
ADAPTER=()
if [ "$ARM" != "T0" ]; then
  AD=${KD_EVAL_ADAPTER:-}
  [ -n "$AD" ] || refuse "arm $ARM needs KD_EVAL_ADAPTER (the exported adapter dir)"
  [ ! -w "$AD" ] || refuse "adapter dir must be read-only"
  [ -f "$AD/KD_IDENTITY.json" ] || refuse "adapter $AD has no KD_IDENTITY.json (which training run made it?)"
  "$GEN_PY" -B -s -c '
import json, sys
from verlx_harness.kd.arm_names import internal
k = json.load(open(sys.argv[1]))
sys.exit(0 if k.get("arm") == internal(sys.argv[2]) else 1)' "$AD/KD_IDENTITY.json" "$ARM" \
    || refuse "adapter $AD KD_IDENTITY.json does not name arm $ARM"
  ADAPTER=(--adapter "$AD" --require-adapter-identity)
fi
kd_lock_resource "$EOUT"                             # one job per run dir
mkdir -p "$EOUT" || refuse "cannot create $EOUT"
printf 'DEVELOPMENT / ENGINEERING ONLY: not confirmatory, never a study result\njob=%s arm=%s held-out=%s\n' \
  "$SLURM_JOB_ID" "$ARM" "$HSTAT" > "$EOUT/LABEL.txt"
log "development eval arm=$ARM held-out=$HSTAT (engineering label)"
kd_student_integrity || refuse "student integrity 32/32 failed: no generation"
LEFT=$(kd_time_left 300)
timeout --signal=TERM --kill-after=2m "${LEFT}s" "$GEN_PY" -B -s "$VX/tools/kd_drive.py" eval --development \
  --ultron-core "$CORE" --items "$ITEMS" --template "$TPL" --heldout-manifest "$HELD" "${ISO[@]}" \
  --arm "$ARM" ${ADAPTER[@]+"${ADAPTER[@]}"} --repeats "$REPS" --out "$EOUT"
RC=$?
kd_after
log "done rc=$RC (DEVELOPMENT / ENGINEERING ONLY; 0 = every row written; 4 = memory stop; 1 = row errors; 124 = time limit; run: $EOUT)"
exit $RC
