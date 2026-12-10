#!/bin/bash
# ULTRON Stage 1 B5B/B5C: one shard of one frozen baseline run (protocol JSON; default B5B). 1x A30.
#   sbatch --time=<protocol runs.RUN.time_limit> --job-name=ultron-b5b-RUN-sSHARD \
#          --export=ALL,ULTRON_CODE=$PWD,B5B_RUN=RUN,B5B_SHARD=SHARD slurm/b5b_shard.sbatch
# The same command resumes a shard: the runner skips items that already have a terminal record and
# re-sends only never-finished ones (max-attempts 1: an errored item is never retried).
# Steps: guards -> model SHA-256 (32 files) -> GPU check -> runner under a time budget that leaves
# room for the batch in flight to finish (SIGTERM = finish batch, then stop) -> sidecar result.
# A device-memory watchdog stops the shard the same graceful way if memory.used exceeds the
# protocol threshold (fragmentation drift is unmeasured; an OOM is never retried at the same shape).
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
# placeholder: set the node (or remove the next line) before submitting
#SBATCH --nodelist=<gpu-node>
#SBATCH --output=/scratch/%u/ultron/logs/b5b-%x-%j.out
set -uo pipefail
U=${KD_SCRATCH:-/scratch/$USER}/ultron
CODE=${ULTRON_CODE:-$U/code}
PY=${B5B_PY:-${KD_SCRATCH:-/scratch/$USER}/resume-ai/.venv/bin/python}
SPY=${B5B_SPY:-/usr/bin/python3}                 # stdlib-only helpers
RUN=${B5B_RUN:?set B5B_RUN}
SHARD=${B5B_SHARD:?set B5B_SHARD}
DRY=${B5B_DRYRUN:-0}                             # 1 = CPU dry run: fake model on dev, no time-limit check
export ULTRON_MODEL_ROOT=${ULTRON_MODEL_ROOT:-${KD_SCRATCH:-/scratch/$USER}/resume-ai/models}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache TRITON_CACHE_DIR=$U/cache/triton
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True      # identical to B4/B5A
export PATH=$PATH:/cm/shared/apps/slurm/current/bin
START=$(date +%s)
log() { echo "[$(date -Is)] $*"; }

cd "$CODE" || exit 2
for f in DEPLOYED_COMMIT tools/b5b.py configs/b5b/protocol.json configs/gen/N-v2.json configs/gen/T-v2.json; do
  [ -f "$f" ] || { echo "refusing: $CODE/$f missing (deploy B5B and pass ULTRON_CODE)"; exit 2; }
done
# ULTRON_PROTOCOL selects the protocol (default configs/b5b/protocol.json; B5C: configs/b5c/protocol.json).
PROTO=${ULTRON_PROTOCOL:-configs/b5b/protocol.json}
[ -f "$PROTO" ] || { echo "refusing: protocol $PROTO missing"; exit 2; }
export ULTRON_PROTOCOL=$PROTO
P() { "$SPY" -I -B tools/b5b.py get "$1"; }
SUITE=${B5B_SUITE:-$U/data/items/$(P suite.name)}
ROOT=${B5B_RUNS_ROOT:-$U/runs/$(P runs_dir 2>/dev/null || echo b5b)}
FROZEN_GEN=$(P generation_code_sha256) || exit 2
GEN_CODE=$("$SPY" -I -B -c 'import sys; sys.path.insert(0, "."); from ultron_eval.provenance import GENERATION_CODE, code_sha256; print(code_sha256(GENERATION_CODE))')
[ "$GEN_CODE" = "$FROZEN_GEN" ] || { echo "refusing: generation code $GEN_CODE != frozen $FROZEN_GEN"; exit 2; }
LIMIT=$(P "runs.$RUN.time_limit") || { echo "refusing: unknown run $RUN"; exit 2; }
BUDGET=$(P "runs.$RUN.runner_budget_s"); GRACE=$(P "runs.$RUN.grace_s")
WATCH_MIB=$(P execution.memory_watchdog_device_mib)
lim_s() { local t=$1 d=0; case $t in *-*) d=${t%%-*}; t=${t#*-};; esac
          IFS=: read -r h m s <<< "$t"; echo $(( d*86400 + 10#$h*3600 + 10#$m*60 + 10#$s )); }
DRYARGS=()
if [ "$DRY" = 1 ]; then
  DRYARGS=(--dry-model "${B5B_MODEL_CFG:?dry run needs B5B_MODEL_CFG}" --dry-split dev)
  LIMIT_S=${B5B_WALL_S:-$(lim_s "$LIMIT")}
else
  [ -z "${B5B_MODEL_CFG:-}" ] || { echo "refusing: B5B_MODEL_CFG is a dry-run-only override"; exit 2; }
  JOB_LIMIT=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | grep -o 'TimeLimit=[^ ]*' | cut -d= -f2)
  [ "$JOB_LIMIT" = "$LIMIT" ] || { echo "refusing: job time limit '$JOB_LIMIT' != protocol $LIMIT for run $RUN"; exit 2; }
  LIMIT_S=$(lim_s "$LIMIT")
fi
ARGTXT=$("$SPY" -I -B tools/b5b.py runargs "$RUN" "$SHARD" --suite "$SUITE" --runs-root "$ROOT" ${DRYARGS[@]+"${DRYARGS[@]}"}) \
  || { echo "refusing: no runner arguments for $RUN/$SHARD"; exit 2; }
ARGS=()
while IFS= read -r a; do ARGS+=("$a"); done <<< "$ARGTXT"
SIDE="$ROOT/jobs/${SLURM_JOB_ID:-nojob}-$RUN-s$SHARD${B5B_TAG:+-$B5B_TAG}"
mkdir -p "$ROOT/jobs" && mkdir "$SIDE" || { echo "refusing: $SIDE exists"; exit 2; }
log "protocol=$PROTO suite=$SUITE root=$ROOT"
log "host=$(hostname) job=${SLURM_JOB_ID:-none} run=$RUN shard=$SHARD code=$(cat DEPLOYED_COMMIT) gen_code=$GEN_CODE limit=$LIMIT dry=$DRY gpus=${CUDA_VISIBLE_DEVICES:-none}"
"$SPY" -I -c 'import hashlib, sys
for p in sys.argv[1:]: print(hashlib.sha256(open(p, "rb").read()).hexdigest(), p)' "$PROTO" \
  slurm/b5b_shard.sbatch tools/b5b.py "${B5B_MODEL_CFG:-$(P model_config)}" "$(P "runs.$RUN.gen")" > "$SIDE/inputs.sha256"
printf '%s\n' "${ARGS[@]}" > "$SIDE/runner-args.txt"

# 1. model identity (read-only full hash of the 32 upstream files)
"$SPY" -I -B tools/verify_model.py "$ULTRON_MODEL_ROOT/Qwen3.8-27B" data/upstream/qwen3.8-27b-tree-1d4bf0f.json \
  "$SIDE/model-hashes.json" --workers 4 > "$SIDE/verify.log" 2>&1
"$SPY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["verified"] and d["n_match"]==32 else 1)' \
  "$SIDE/model-hashes.json" || { log "MODEL INTEGRITY FAILED: no inference"; echo '{"rc": 3, "stage": "verify"}' > "$SIDE/result.json"; exit 3; }
log "model verified 32/32"

# 2. GPU
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { log "no GPU allocated"; echo '{"rc": 2, "stage": "gpu"}' > "$SIDE/result.json"; exit 2; }
nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,driver_version --format=csv > "$SIDE/nvidia-smi.csv" 2>&1
cat "$SIDE/nvidia-smi.csv"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm \
  --format=csv,noheader,nounits -l 10 > "$SIDE/gpu-usage.csv" 2>/dev/null &
SAMPLER=$!

# 3. runner. Budget = min(protocol budget, time left - grace - 60 s) so the job never hits the wall.
LEFT=$(( START + LIMIT_S - $(date +%s) - GRACE - 60 ))
RB=$(( BUDGET < LEFT ? BUDGET : LEFT ))
[ "$RB" -gt 60 ] || { log "no time left for the runner ($RB s)"; kill $SAMPLER; echo '{"rc": 2, "stage": "budget"}' > "$SIDE/result.json"; exit 2; }
log "runner budget ${RB}s, grace ${GRACE}s, watchdog ${WATCH_MIB} MiB"
timeout --signal=TERM --kill-after="${GRACE}s" "${RB}s" "$PY" -B -s -m ultron_eval.runner "${ARGS[@]}" \
  > "$SIDE/runner.out" 2> "$SIDE/runner.err" &
RPID=$!
( while kill -0 $RPID 2>/dev/null; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    if [ -n "$used" ] && [ "$used" -gt "$WATCH_MIB" ]; then
      echo "$(date -Is) memory.used ${used} MiB > ${WATCH_MIB} MiB: SIGTERM to runner" >> "$SIDE/watchdog.txt"
      kill -TERM $RPID; break
    fi
    sleep 5
  done ) &
WATCHDOG=$!
wait $RPID; RC=$?
kill $WATCHDOG $SAMPLER 2>/dev/null; wait $WATCHDOG $SAMPLER 2>/dev/null
cat "$SIDE/runner.out"; tail -20 "$SIDE/runner.err"
END=$(date +%s)
"$SPY" -I -c '
import json, sys
side, rc, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
try:
    txt = open(side + "/runner.out").read()
    summary = json.loads(txt[txt.index("{"):])
except (OSError, ValueError):
    summary = None
import os
res = {"rc": rc, "stage": "runner", "wall_s": end - start, "runner_summary": summary,
       "watchdog_fired": os.path.exists(side + "/watchdog.txt"),
       "meaning": {0: "shard complete", 75: "shard incomplete (stopped or errors): resume with the same command",
                   124: "time budget reached: batch in flight finished or was killed; resume", 2: "configuration refusal",
                   3: "backend init failed"}.get(rc, "see runner.err")}
json.dump(res, open(side + "/result.json", "w"), indent=2)
print(json.dumps({k: res[k] for k in ("rc", "meaning", "wall_s", "watchdog_fired")}))
' "$SIDE" "$RC" "$START" "$END"
log "done rc=$RC"
exit $RC
