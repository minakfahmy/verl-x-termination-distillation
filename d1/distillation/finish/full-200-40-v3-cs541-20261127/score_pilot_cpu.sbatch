#!/bin/bash -l
#SBATCH --job-name=qwen-mbpp-pilot
#SBATCH --account=cs541
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=distillation/audit-v4/score-pilot-%j.out

set -euo pipefail
: "${SLURM_JOB_ID:?Run in an authorized CPU allocation}"
: "${SLURM_SUBMIT_DIR:?Submit from the Turing project root}"
: "${EVAL_SIF:?Set the approved local SIF path}"
: "${EVAL_SIF_SHA256:?Set the independently approved SIF SHA-256}"
: "${SCORING_OUTPUT:?Set a fresh directory under approved bounded storage}"
[[ $# == 1 && ( $1 == probe || $1 == score ) ]] || { echo "Usage: $0 probe|score" >&2; exit 2; }
cd "$SLURM_SUBMIT_DIR"
module load apptainer
apptainer version
runner=${QWEN_SCORING_RUNNER:-distillation/audit-v4/score_pilot_apptainer.py}
python="$PWD/.venv-kd-smoke/bin/python"
args=("$1" --image "$EVAL_SIF" --image-sha256 "$EVAL_SIF_SHA256" --output "$SCORING_OUTPUT")
if [[ $1 == score ]]; then
    : "${QWEN_SCORING_APPROVAL:?Record separate scoring approval after the inert probe}"
    : "${QWEN_PROBE_EVIDENCE:?Set the accepted inert probe execution.json path}"
    paired=distillation/audit-v4/paired-2599850
    pair_evidence=distillation/audit-v4/paired-2599850-evidence.json
    if [[ -n ${FULL_DISTILLED_JOB:-} ]]; then
        : "${FULL_PAIRED:?}" "${FULL_PAIR_EVIDENCE:?}" "${FULL_PAIR_EVIDENCE_SHA256:?}"
        paired=$FULL_PAIRED
        pair_evidence=$FULL_PAIR_EVIDENCE
        args+=(--full-distilled-job "$FULL_DISTILLED_JOB" --pair-evidence-sha256 "$FULL_PAIR_EVIDENCE_SHA256")
    fi
    args+=(--benchmark distillation/audit-v4/mbppplus-pilot-20.jsonl
           --paired "$paired"
           --pair-evidence "$pair_evidence"
           --probe-evidence "$QWEN_PROBE_EVIDENCE"
           --approval-reference "$QWEN_SCORING_APPROVAL")
fi
exec "$python" -B "$runner" "${args[@]}"
