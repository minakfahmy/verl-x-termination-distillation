# Full Qwen dataset handoff

This is the supplemental Qwen2.5-Coder-7B-to-1.5B LoRA experiment. The team's primary registered VERL-X / ULTRON H1 is D2 versus D1, as identified in the local [Stage 3 handoff](../baseline/stage3/README.md). This packet supplies no evidence for that comparison. The earlier 8/4 training smoke and paired 20-task inference stay complete and separate.

## Current dataset evidence

| Item | Train | Validation |
| --- | ---: | ---: |
| Historical provisional rows | 88 | 16 |
| Excluded from the confirmed GPLv2 source file | 6 | 0 |
| Retained provisional rows | 82 | 16 |
| Historical proposals awaiting human review | 56 | 13 |
| Preferred additional candidates | 118 | 24 |
| Extra candidates clearing the same automated source screen | 1 | 1 |
| Approved in this full-dataset packet | 0 | 0 |

The full [review packet](full-dataset-review/review-packet.json) reconciles the historical CSV with the original packet by task ID, split, source and prompt bytes. Its SHA-256 is `e42fd6e1a614aa403897e0f00d3381e684c26f9b9ff1e67dd87a940c1ab88714`. The six exclusions retain their IDs and point to the [GPLv2 file header](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/stats.py#L1-L6). The [decision sheet](full-dataset-review/decision-sheet.md) puts 63 contract clarifications first, five dependency checks second and one possible MBPP+ overlap third. It preserves all 69 pending decisions without adding them to the preferred counts.

The refill scanned the verified local CodeSearchNet v2 archive. It kept upstream splits and repositories separate, excluded reviewed IDs and known license conflicts, screened the archived functions for external dependencies and thin prompt contracts, and checked IDs, normalized names, source ASTs, near-duplicate descriptions, pinned commits, URL-derived IDs, and all 20 frozen MBPP+ prompts. This screen cannot determine semantic equivalence or whether every prompt is adequately specified.

The [live source evidence](full-dataset-review/source-evidence.json) records the actual commit-pinned file hashes, root notice hashes and header signals. Of 142 train and 28 validation leads, 119 train and 25 validation had matching root evidence, readable files and no conflicting signal in the first 100 lines. The other 22 train and three validation rows have a possible conflict, with one additional train source unavailable. Use `preferred_queues.review_first` in each split, which promotes 17 train and two validation reserves over less certain leads. This supplies 118/24 leads, not a licensed or approved final selection. The existing 82/16 also remain provisional. Review file-level coverage, nested and vendored notices and attribution for retained and new rows. Review prompt behavior against the pilot and between splits. If a candidate fails, use a same-split reserve or a separately checked human-decision row. Any edited prompt needs new evidence and automated checks before export.

## Freeze and export only after sign-off

The exporter accepts only unchanged rows from the retained and refill/reserve lists in this packet. A reviewed change or a candidate from the human-decision sheet needs to be incorporated into a new checked packet first. Record the reviewer, approval reference, exact review-packet SHA-256 and a `rows` array containing exactly 200 train and 40 validation decisions. Each decision requires `task_id`, `split`, `prompt_sha256`, `decision` equal to `APPROVED`, plus substantiated `file_license_evidence`, `prompt_quality_evidence`, and `semantic_overlap_evidence` strings. Use the approval record and the notices as evidence. The exporter rechecks the packet and prompt hashes, approved counts, deduplication and partition integrity. No approved record or manifests were created.

**Windows PowerShell**, only if regenerating the review files in a fresh directory:

```powershell
py -3.12 -B -W ignore::SyntaxWarning .\distillation\refill_full_dataset.py --archive "$env:USERPROFILE/Downloads/python.zip" --out-dir .\distillation\full-dataset-review-rerun
```

**Windows PowerShell**, to recheck pinned upstream files for a new packet:

```powershell
py -3.12 -B .\distillation\check_refill_sources.py --review-packet .\distillation\full-dataset-review-rerun\review-packet.json --out .\distillation\full-dataset-review-rerun\source-evidence.json
```

## Exact Turing execution sequence after authorization

Transfer the checked packet, actual approval record and `refill_full_dataset.py` plus its existing dependencies `audit_licenses.py`, `build_review_packet.py`, and `prepare_manifests.py` if absent on Turing. Transfer the notices and per-file evidence authorized for this run. Keep all smoke outputs in place. `KD_TEACHER_PYTHON` and `KD_TRAIN_PYTHON` are the verified absolute interpreter paths. Use the time limits in the new full-run authorization. The teacher and student time/resource approvals for this run are separate from the smoke.

**Turing Bash**, after recorded dataset sign-off:

```bash
set -euo pipefail
cd /scratch/smaheshwari/sandhia-qwen
: "${KD_TEACHER_PYTHON:?Set the verified teacher interpreter}"
review=distillation/full-dataset-review/review-packet.json
manifests=distillation/manifests/full-200-40
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
"$KD_TEACHER_PYTHON" -B distillation/refill_full_dataset.py \
  --review-packet "$review" --approved-selection "$APPROVED_FULL_SELECTION" --out-dir "$manifests"
sha256sum "$manifests/train.jsonl" "$manifests/validation.jsonl"
```

**Turing Bash**, only after separate full teacher GPU authorization:

```bash
: "${FULL_TEACHER_TIME:?Set the approved full teacher time limit}"
export KD_TEACHER_DIR
KD_TEACHER_DIR=$(cat distillation/runs/teacher-2599771/teacher-path.txt)
test -d "$KD_TEACHER_DIR"
export KD_PYTHON="$KD_TEACHER_PYTHON" QWEN_DISTILLATION_APPROVED=YES
train_job=$(KD_MANIFEST="$PWD/$manifests/train.jsonl" sbatch --parsable --gres=gpu:1,gpumem:24G --time="$FULL_TEACHER_TIME" distillation/teacher_generate.sbatch)
validation_job=$(KD_MANIFEST="$PWD/$manifests/validation.jsonl" sbatch --parsable --gres=gpu:1,gpumem:24G --time="$FULL_TEACHER_TIME" distillation/teacher_generate.sbatch)
train_id=${train_job%%;*}
validation_id=${validation_job%%;*}
sacct -X -j "$train_id,$validation_id" -o JobID,State,ExitCode
```

**Turing Bash**, after both full teacher jobs report `COMPLETED/0:0`:

```bash
train_run="distillation/runs/teacher-$train_id"
validation_run="distillation/runs/teacher-$validation_id"
cmp "$manifests/train.jsonl" "$train_run/manifest.jsonl"
cmp "$manifests/validation.jsonl" "$validation_run/manifest.jsonl"
export KD_DATA_DIR="$PWD/distillation/data/full-200-40-$train_id-$validation_id"
"$KD_TEACHER_PYTHON" -B distillation/prepare_data.py \
  --train-manifest "$train_run/manifest.jsonl" --train-raw "$train_run/raw_outputs.jsonl" \
  --validation-manifest "$validation_run/manifest.jsonl" --validation-raw "$validation_run/raw_outputs.jsonl" \
  --evaluation-manifest "$pilot" --out-dir "$KD_DATA_DIR"
cat "$KD_DATA_DIR/provenance.json"
```

Check hashes, successful generation counts and filtering. The 200/40 figures refer to prompts before filtering. Verify context fit with the local student tokenizer and `train.encode_row` before scheduling the student job. Record filtered and overlength counts. Review the actual accepted set before the full student job.

**Turing Bash**, only after separate full student GPU authorization:

```bash
: "${FULL_STUDENT_TIME:?Set the approved full student time limit}"
: "${KD_TRAIN_PYTHON:?Set the verified isolated student interpreter}"
export KD_PYTHON="$KD_TRAIN_PYTHON" KD_STUDENT_DIR="$PWD/models/Qwen2.5-Coder-1.5B-Instruct"
export KD_CONFIG="$PWD/distillation/config.json" QWEN_DISTILLATION_APPROVED=YES
student_job=$(sbatch --parsable --gres=gpu:1,gpumem:16G --time="$FULL_STUDENT_TIME" distillation/train.sbatch)
sacct -X -j "${student_job%%;*}" -o JobID,State,ExitCode
```

## Separate smoke correctness handoff

The [scoring workflow](smoke-v4-scoring.md) already pins the 20 frozen MBPP+ tasks and EvalPlus 0.2.0, validates paired samples and supports the direct Slurm inference job. The [research report](final-smoke-report.md) keeps correctness unmeasured. Scoring can next proceed through an authorized inert Apptainer probe with a vetted SIF, followed by separately authorized isolated correctness scoring and an evidence-bound report. No teacher, training or inference jobs need to be repeated for that smoke comparison.
