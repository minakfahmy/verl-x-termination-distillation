#!/bin/bash
# ULTRON Stage 1 B5A: inference repeatability + long-generation GPU memory check. 1x A30, dev only.
# PREPARED IN B5A, NOT SUBMITTED. Submitting requires explicit approval.
# Design, hypotheses and acceptance criteria: docs/stage1/B5A_REPEATABILITY.md.
#
# Steps run in priority order. A step whose budget no longer fits in the remaining walltime is
# SKIPPED (never started and then killed), so the decision-critical measurements finish first.
#   0  verify  full SHA-256 of the 32 model files vs upstream                          (5m+1m)
#   1  probe8  memory gate: bs=8, 8 longest dev prompts left-padded to 768, 4096 forced  (16m+1m)
#              new tokens. PASS -> production bs P=8. FAIL -> probe4 (same shape)    (13m+1m)
#              -> P=4. FAIL -> P=0 (no batched runs).
#   2  nP-a    arm N v2 (greedy, 4096), bs=P, 8 dev items (the B4 sample)            (15m+3m)
#   3  nP-b    identical rerun of 2 in a fresh process: within-job repeatability     (15m+3m)
#   4  t-r     arm T v1, 4 dev items: spec identical to B4 t-bs1 (cross-job, seeded)  (13m+2m)
#   5  n1      arm N v2, bs=1, same 8 items: cross-job vs B4 n-bs1; bs=1 vs bs=P     (22m+3m)
#   6  CPU     evaluate, repeatability analyses, acceptance summary (seconds)
# Expected ~55-60 min (load ~30 s per step; bs1 ~9.7 tok/s, bs8 ~6 decode steps/s measured in B4).
# --max-attempts 1: an OOM or error is a finding to report, never retried at the same shape.
#SBATCH --job-name=ultron-b5a
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/ultron/logs/b5a_gpu-%j.out
set -uo pipefail
U=${KD_SCRATCH:-/scratch/$USER}/ultron
CODE=${ULTRON_CODE:-$U/code}
PY=${B5A_PY:-${KD_SCRATCH:-/scratch/$USER}/resume-ai/.venv/bin/python}
SPY=${B5A_SPY:-/usr/bin/python3}                 # stdlib-only analysis
SUITE=${B5A_SUITE:-$U/data/items/ultron-bench-1.0-b1}
B4=${B5A_B4:-$U/runs/pilot-d1-<job-id>}   # placeholder: set B5A_B4 to your B4 run folder
OUT=${B5A_OUT:-$U/runs/b5a-${SLURM_JOB_ID:-nojob}}
MODEL_CFG=${B5A_MODEL_CFG:-configs/models/qwen3.8-27b-nf4.json}   # override only for CPU dry runs
WALL_S=${B5A_WALL_S:-5400}                     # must equal --time (pass both when overriding)
RESERVE_S=180                                  # kept free for the CPU analysis at the end
SKIP=${B5A_SKIP:-}                             # optional: step names to leave out (e.g. "n1")
export ULTRON_MODEL_ROOT=${ULTRON_MODEL_ROOT:-${KD_SCRATCH:-/scratch/$USER}/resume-ai/models}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# Same allocator setting as B4 (no numerical effect; fewer fragmentation OOMs).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B4_GEN_CODE=41b804c7b145a741298bfb5abb9a9ed5fa5477be3b5da69739dc05a0bbb286a7
START=$(date +%s)

cd "$CODE" || exit 2
for f in DEPLOYED_COMMIT ultron_eval/repeat.py ultron_eval/memgate.py tools/b5a_report.py \
         tools/hf_probe.py configs/gen/N-v2.json; do
  [ -f "$f" ] || { echo "refusing: $CODE/$f missing (deploy B5A+ and pass ULTRON_CODE)"; exit 2; }
done
# Cross-job comparisons with B4 are only clean if the generation code is byte-identical.
GEN_CODE=$("$SPY" -I -B -c 'import sys; sys.path.insert(0, "."); from ultron_eval.provenance import GENERATION_CODE, code_sha256; print(code_sha256(GENERATION_CODE))')
[ "$GEN_CODE" = "$B4_GEN_CODE" ] || { echo "refusing: generation code $GEN_CODE != B4 $B4_GEN_CODE"; exit 2; }
for r in n-bs1 n-bs4 t-bs1; do
  [ -f "$B4/$r/run.json" ] || { echo "refusing: B4 reference $B4/$r missing"; exit 2; }
done
mkdir "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
log() { echo "[$(date -Is)] $*"; }
skipped() { local s; for s in $SKIP; do [ "$s" = "$1" ] && return 0; done; return 1; }
to_s() { case $1 in *m) echo $(( ${1%m} * 60 ));; *s) echo "${1%s}";; *) echo "$1";; esac; }
step() {  # step NAME BUDGET GRACE -- command...   (TERM at budget; the runner finishes its batch)
  local name=$1 budget=$2 grace=$3; shift 4
  local need=$(( $(to_s "$budget") + $(to_s "$grace") )) left=$(( START + WALL_S - RESERVE_S - $(date +%s) ))
  if skipped "$name"; then log "SKIP $name (B5A_SKIP)"; echo "$name SKIPPED-by-request" >> "$OUT/steps.txt"; return 1; fi
  if [ "$need" -gt "$left" ]; then
    log "SKIP $name: needs ${need}s, ${left}s left"; echo "$name SKIPPED-walltime" >> "$OUT/steps.txt"; return 1
  fi
  log "BEGIN $name (budget $budget, grace $grace)"
  timeout --signal=TERM --kill-after="$grace" "$budget" "$@"
  local rc=$?
  log "END $name rc=$rc"
  echo "$name $rc" >> "$OUT/steps.txt"
  return $rc
}
RUN=("$PY" -B -s -m ultron_eval.runner --suite "$SUITE" --model "$MODEL_CFG" --split dev --no-variants --max-attempts 1)

log "host=$(hostname) job=${SLURM_JOB_ID:-none} code=$(cat DEPLOYED_COMMIT) gen_code=$GEN_CODE gpus=${CUDA_VISIBLE_DEVICES:-none} model_cfg=$MODEL_CFG"
"$SPY" -B tools/b5a_report.py init "$OUT" --sbatch slurm/b5a_gpu.sbatch --config "$MODEL_CFG" \
  --config configs/gen/N-v2.json --config configs/gen/T.json --config configs/env.lock.json \
  --ref n-bs1="$B4/n-bs1" --ref n-bs4="$B4/n-bs4" --ref t-bs1="$B4/t-bs1" || { log "manifest failed"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv | tee "$OUT/nvidia-smi.csv"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { log "no GPU allocated"; exit 2; }
# Device-level memory every 2 s (includes the CUDA context, which torch's counters do not).
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm \
  --format=csv -l 2 > "$OUT/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# 0. integrity
step verify 5m 1m -- "$SPY" -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" \
  data/upstream/qwen3.8-27b-tree-1d4bf0f.json "$OUT/model-hashes.json" --workers 4
"$SPY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$OUT/model-hashes.json" || { log "MODEL INTEGRITY FAILED: stopping before any inference"; exit 3; }

# 1. memory gate (forced worst case). Gate parameters are frozen in tools/b5a_report.py GATE.
GATE_ARGS=(--new-tokens 4096 --min-padded-len 768 --margin-gib 1.0 --nontorch-gib 0.5)
probe_and_gate() {  # probe_and_gate BS BUDGET
  step "probe$1" "$2" 1m -- "$PY" -B -s tools/hf_probe.py --model "$MODEL_CFG" --gen configs/gen/N-v2.json \
    --suite "$SUITE" --out "$OUT/probe-bs$1.json" --batch-sizes "$1" --new-tokens 4096 --pad-to 768
  "$SPY" -B -m ultron_eval.memgate "$OUT/probe-bs$1.json" --batch-size "$1" "${GATE_ARGS[@]}" \
    --out "$OUT/gate-bs$1.json" > /dev/null 2> "$OUT/gate-bs$1.err"
}
P=0
if probe_and_gate 8 16m; then P=8
elif probe_and_gate 4 13m; then P=4
fi
printf '{"production_batch_size": %s, "decided": "%s"}\n' "$P" "$(date -Is)" > "$OUT/production.json"
log "production batch size: $P"

# 2-5. benchmark runs (dev only; the B4 hash-sampled items)
if [ "$P" -gt 0 ]; then
  step "n$P-a" 15m 3m -- "${RUN[@]}" --gen configs/gen/N-v2.json --limit-per-task 2 --batch-size "$P" --out "$OUT/n$P-a"
  step "n$P-b" 15m 3m -- "${RUN[@]}" --gen configs/gen/N-v2.json --limit-per-task 2 --batch-size "$P" --out "$OUT/n$P-b"
fi
step t-r 13m 2m -- "${RUN[@]}" --gen configs/gen/T.json --limit-per-task 1 --batch-size 1 --out "$OUT/t-r"
step n1 22m 3m -- "${RUN[@]}" --gen configs/gen/N-v2.json --limit-per-task 2 --batch-size 1 --out "$OUT/n1"

# 6. CPU analysis (stdlib). Missing runs simply produce no report; finish marks them NOT_RUN.
for r in "n$P-a" "n$P-b" t-r n1; do
  [ -f "$OUT/$r/run.json" ] && "$SPY" -B -m ultron_eval.evaluate "$OUT/$r" --suite "$SUITE" > "$OUT/$r.evaluate.txt" 2>&1
done
rep() {  # rep NAME RUN_A RUN_B
  [ -f "$2/run.json" ] && [ -f "$3/run.json" ] || return 0
  "$SPY" -B -m ultron_eval.repeat "$2" "$3" --out "$OUT/repeat-$1.json" > "$OUT/repeat-$1.txt" 2>&1
}
rep within "$OUT/n$P-a" "$OUT/n$P-b"
rep cross-bs1 "$B4/n-bs1" "$OUT/n1"
rep cross-T "$B4/t-bs1" "$OUT/t-r"
rep bs1-vs-prod "$OUT/n1" "$OUT/n$P-a"
[ "$P" = 4 ] && rep cross-bs4 "$B4/n-bs4" "$OUT/n4-a"
[ -f "$OUT/n1/run.json" ] && [ -f "$OUT/n$P-a/run.json" ] && \
  "$SPY" -B -m ultron_eval.compare "$OUT/n1" "$OUT/n$P-a" --allow-incomplete > "$OUT/compare-n1-vs-n$P.txt" 2>&1
"$SPY" -B tools/b5a_report.py finish "$OUT" | tee "$OUT/acceptance.txt"
log "steps:"; cat "$OUT/steps.txt"
log "done"
