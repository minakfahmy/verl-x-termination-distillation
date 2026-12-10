#!/bin/bash
# Run from the Turing project root after separate inference GPU authorization.
set -euo pipefail
[[ ${QWEN_EVAL_APPROVED:-} == YES ]] || { echo "Evaluation GPU approval required" >&2; exit 2; }
[[ $# == 1 && $1 =~ ^[1-9][0-9]*$ ]] || { echo "Usage: $0 STUDENT_TRAINING_JOB_ID" >&2; exit 2; }
: "${BASE_PYTHON:?Set the verified inference interpreter}" "${KD_STUDENT_DIR:?Set the original checkpoint}"
student_job=$1
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
baseline_raw=${KD_BASELINE_RAW:-baseline/runs/eval-2528353/raw_outputs.jsonl}
evaluator=${KD_BASELINE_EVALUATOR:-baseline/evaluate_baseline.py}
comparison=${KD_COMPARISON_SCRIPT:-distillation/compare_smoke.py}
batch_script=${KD_INFER_SBATCH:-distillation/infer_distilled.sbatch}
merged="$PWD/distillation/runs/student-$student_job/merged"
run="$PWD/distillation/runs/mbppplus-student-$student_job"

receipt() {
  if [[ -s "$run/submitted-job" ]]; then
    cat "$run/submitted-job"
  elif [[ -s "$run/execution-job-id" ]]; then
    cat "$run/execution-job-id"
  else
    echo "Submission reservation exists at $run; reconcile Slurm before any retry." >&2
    return 1
  fi
}
if [[ -e "$run" ]]; then
  receipt
  exit
fi
[[ $BASE_PYTHON == /* && -x $BASE_PYTHON ]] || { echo "BASE_PYTHON must be an absolute executable path" >&2; exit 2; }
[[ -s "$evaluator" ]] || { echo "Missing verified baseline evaluator" >&2; exit 1; }
"$BASE_PYTHON" -B -c 'import sys, torch; assert sys.version_info[:3] == (3,12,3) and torch.__version__ == "2.6.0+cu124"'
cap=$("$BASE_PYTHON" -B "$comparison" preflight --manifest "$pilot" \
  --baseline-raw "$baseline_raw" --original "$KD_STUDENT_DIR" --merged "$merged")
if ! mkdir "$run"; then
  receipt
  exit
fi
# Keep the reservation on failure or interruption. An ambiguous sbatch reply
# must never result in an automatic duplicate submission.
cp -- "$pilot" "$run/manifest.jsonl"
cp -- "$evaluator" "$run/evaluate_baseline.py"
sha256sum "$run/manifest.jsonl" "$run/evaluate_baseline.py" "$baseline_raw" > "$run/input-sha256.txt"
job=$(sbatch --parsable --job-name="qkd-mbpp-$student_job" --output="$run/slurm-%j.out" \
  "$batch_script" "$BASE_PYTHON" "$merged" "$run" "$cap")
printf '%s\n' "${job%%;*}" > "$run/submitted-job"
cat "$run/submitted-job"
