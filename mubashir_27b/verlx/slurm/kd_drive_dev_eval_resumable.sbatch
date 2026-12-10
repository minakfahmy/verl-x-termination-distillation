#!/bin/bash
# PROPOSED (Phase 5.9, not approved, not frozen). RESUMABLE one-item-per-job DEVELOPMENT evaluation of ONE arm
# (T0, S or D1) under the frozen C4096 path: tools/kd_drive.py eval --development, unchanged, on ONE item per job in
# its own run dir (tools/kd_dev_resume.py; docs/kd_phase5_9_20261102/DEV_EVAL_RESUMABLE.md). PREPARED, NEVER
# SUBMITTED: each job needs its own owner approval (KD_APPROVED_BY). Results are DEVELOPMENT / ENGINEERING ONLY:
# never confirmatory, never a study result (the confirmatory launcher is slurm/kd_drive_eval.sbatch).
# Every check of slurm/kd_drive_dev_eval.sbatch is kept, in the same order: approval + lock + read-only deploy
# (kd_preflight), KD_EXPECT_COMMIT = DEPLOYED_COMMIT, arm through arm_names.internal with D2 refused by
# withhold.refuse_real_d2, read-only exclusion / held-out / families inputs, families required, adapter dir
# read-only with a KD_IDENTITY.json naming the arm (and --require-adapter-identity again inside kd_drive), dev-
# basename, per-run-dir lock, student integrity 32/32, kd_after. The eval flags passed to kd_drive.py are the
# same as today; only --items (the one-line per-item file) and --out (the per-item subdir) differ.
# What is new: before the model loads, `kd_dev_resume.py plan` verifies every existing row and run.json under
# KD_DEV_OUT against this job's inputs (refuses on any mismatch), `next` picks the next item with missing repeats
# (an item that timed out twice is held unless KD_DEV_ALLOW_HELD=1), the driver runs for that item under
# timeout min(KD_DEV_ITEM_BUDGET_S [default 1700 s x missing repeats; FABLE_GPU_PLAN.md section 4], kd_time_left 300),
# and `record` appends the outcome (rc 124 = timeout) to KD_DEV_OUT/attempts.jsonl. Resubmit the same job until
# `next` reports nothing left (rc 0, "nothing left"); the driver's own resume skips repeats already on disk.
# Cost per job (FABLE_GPU_PLAN.md section 4): 1 item x 1 repeat worst case 2,150 s, realistic 1,257 s; --time 1:10:00
# covers 2 repeats worst case (3,850 s). At most 4 samples (1 item x repeats) per job, as the existing launcher.
#
# export VERLX_CODE=$U/verlx/code-kd-<sha> KD_EXPECT_COMMIT=<sha> KD_EVAL_ARM=T0|S|D1 [KD_EVAL_ADAPTER=<read-only dir>]
#        KD_DEV_ITEMS=<dev items JSONL> KD_DEV_TEMPLATE=<frozen template> KD_DEV_EXCLUDE=<file>[,<file>...]
#        KD_DEV_HELDOUT_MANIFEST=<manifest> [KD_DEV_HELDOUT_SHA256=<sealed digest>] KD_DEV_FAMILIES=<families.json>
#        KD_DEV_OUT=$KD/eval/dev-<name> [KD_DEV_REPEATS=1] [KD_DEV_ITEM_BUDGET_S=<s>] [KD_DEV_ALLOW_HELD=1]
#        KD_APPROVED_BY="..."  sbatch --export=ALL slurm/kd_drive_dev_eval_resumable.sbatch
#SBATCH --job-name=kd-drive-dev-eval-res
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:10:00
#SBATCH --output=kd-drive-dev-eval-res-%j.out
export KD_GPUS=1
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 20
# the deploy must be the commit the approval names (kd_preflight checks it is read-only and has a DEPLOYED_COMMIT)
WANT=${KD_EXPECT_COMMIT:?set KD_EXPECT_COMMIT to the deployed commit named in the approval}
[ "$(cat "$VX/DEPLOYED_COMMIT")" = "$WANT" ] || refuse "deploy is $(cat "$VX/DEPLOYED_COMMIT"), approval names $WANT"
# the frozen C4096 path runs in the frozen inference env (as kd_drive_eval.sbatch / kd_drive_dev_eval.sbatch)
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
      "kd_drive_dev_eval_resumable.sbatch" || refuse "arm $REQ: D2 is withheld (verlx_harness/kd/withhold.py)"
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
# one item per job here: the existing launcher's 4-samples-per-job cap applies to 1 item x N_REPS
[ $((1 * N_REPS)) -le 4 ] || refuse "1 item x $N_REPS repeats > 4 samples: over this launcher's time cap"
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
RADAPTER=()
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
  RADAPTER=(--adapter "$AD")
fi
kd_lock_resource "$EOUT"                             # one job per run dir (sequential resumable jobs)
mkdir -p "$EOUT" || refuse "cannot create $EOUT"
printf 'DEVELOPMENT / ENGINEERING ONLY: not confirmatory, never a study result\njob=%s arm=%s held-out=%s\n' \
  "$SLURM_JOB_ID" "$ARM" "$HSTAT" > "$EOUT/LABEL.txt"
log "development eval (resumable, one item per job) arm=$ARM items=$N_ITEMS repeats=$REPS held-out=$HSTAT (engineering label)"
# ---- resume bookkeeping (CPU, before any model load): verify what is on disk, pick the next item ------------------
RESUME=$VX/tools/kd_dev_resume.py
RARGS=(--items "$ITEMS" --template "$TPL" --repeats "$REPS" --arm "$ARM" --out "$EOUT" ${RADAPTER[@]+"${RADAPTER[@]}"})
"$GEN_PY" -B -s "$RESUME" plan "${RARGS[@]}" \
  || refuse "plan: rows or run identities under $EOUT do not match this job's inputs (arm, adapter, template, items, repeats)"
ALLOWH=()
[ -n "${KD_DEV_ALLOW_HELD:-}" ] && ALLOWH=(--allow-held) && log "OVERRIDE KD_DEV_ALLOW_HELD: items held after two timeouts may run"
"$GEN_PY" -B -s "$RESUME" next "${RARGS[@]}" ${ALLOWH[@]+"${ALLOWH[@]}"}
NRC=$?
case "$NRC" in
  0) ;;
  3) log "nothing left: every (item, repeat) pair under $EOUT is written (DEVELOPMENT / ENGINEERING ONLY)"; kd_after; exit 0 ;;
  5) refuse "only held items remain (two timeouts each; see $EOUT/attempts.jsonl): set KD_DEV_ALLOW_HELD=1 knowingly" ;;
  *) refuse "kd_dev_resume.py next failed rc=$NRC" ;;
esac
nx() { "$GEN_PY" -B -s -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$EOUT/next.json" "$1"; }
SUB=$(nx subdir) || refuse "cannot read $EOUT/next.json"
ITEM=$(nx item_id) || refuse "cannot read $EOUT/next.json"
NMISS=$(nx n_missing) || refuse "cannot read $EOUT/next.json"
[ -s "$EOUT/$SUB/items.jsonl" ] || refuse "next wrote no items file for $ITEM"
kd_student_integrity || refuse "student integrity 32/32 failed: no generation"
# per-item time budget: min(KD_DEV_ITEM_BUDGET_S [default 1700 s per missing repeat], seconds left minus 300)
BUDGET=${KD_DEV_ITEM_BUDGET_S:-$((1700 * NMISS))}
LEFT=$(kd_time_left 300)
[ "$LEFT" -gt 0 ] 2>/dev/null || refuse "no time left in the allocation (kd_time_left 300 = $LEFT)"
T=$(( BUDGET < LEFT ? BUDGET : LEFT ))
log "item=$ITEM subdir=$SUB missing_repeats=$NMISS timeout=${T}s (budget ${BUDGET}s, left ${LEFT}s)"
timeout --signal=TERM --kill-after=2m "${T}s" "$GEN_PY" -B -s "$VX/tools/kd_drive.py" eval --development \
  --ultron-core "$CORE" --items "$EOUT/$SUB/items.jsonl" --template "$TPL" --heldout-manifest "$HELD" "${ISO[@]}" \
  --arm "$ARM" ${ADAPTER[@]+"${ADAPTER[@]}"} --repeats "$REPS" --out "$EOUT/$SUB"
RC=$?
"$GEN_PY" -B -s "$RESUME" record --out "$EOUT" --item "$ITEM" --subdir "$SUB" --rc "$RC" --job "${SLURM_JOB_ID:-}" \
  || log "WARNING: could not record rc=$RC for $ITEM in $EOUT/attempts.jsonl"
kd_after
log "done rc=$RC item=$ITEM (DEVELOPMENT / ENGINEERING ONLY; 0 = every repeat of this item written; 4 = memory stop; 1 = row errors; 124 = time limit, recorded; resubmit for the next item; run: $EOUT/$SUB)"
exit $RC
