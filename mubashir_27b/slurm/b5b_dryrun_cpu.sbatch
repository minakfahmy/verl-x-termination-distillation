#!/bin/bash
# B5B: CPU-only validation on Turing before any GPU job. NO GPU: no --gres, no model weights loaded
# (tokenizer + chat template only). Never reads test gold (the fake model runs on dev).
#   1. unit tests under the system python (stdlib harness)
#   2. tools/b5b.py plan on the real suite (integrity + budget, no gold content)
#   3. tokenizer pre-flight: prompt tokens of every planned test prompt, per run (venv python)
#   4. the real slurm/b5b_shard.sbatch in dry-run mode (fake model, dev): n shard 0 crashes mid-run
#      and is resumed with the same command, then every other n and t shard; evaluate + compare
#   5. the time-limit parser against this job's own TimeLimit
#SBATCH --job-name=ultron-b5b-dryrun
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/ultron/logs/b5b_dryrun_cpu-%j.out
set -uo pipefail
U=${KD_SCRATCH:-/scratch/$USER}/ultron
CODE=${ULTRON_CODE:?pass ULTRON_CODE}
SPY=/usr/bin/python3
VPY=${KD_SCRATCH:-/scratch/$USER}/resume-ai/.venv/bin/python
SUITE=$U/data/items/ultron-bench-1.0-b1
OUT=$U/runs/b5b-dryrun-$SLURM_JOB_ID
export ULTRON_MODEL_ROOT=${KD_SCRATCH:-/scratch/$USER}/resume-ai/models
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$U/cache/hf XDG_CACHE_HOME=$U/cache
export PATH=$PATH:/cm/shared/apps/slurm/current/bin
log() { echo "[$(date -Is)] $*"; }
cd "$CODE" || exit 2
mkdir "$OUT" || exit 2
FAIL=0
log "host=$(hostname) job=$SLURM_JOB_ID code=$(cat DEPLOYED_COMMIT)"

log "1. unit tests"
ULTRON_SUITE_DIR=$SUITE "$SPY" -B -m unittest discover -s tests -t . > "$OUT/tests.txt" 2>&1 || FAIL=1
tail -3 "$OUT/tests.txt"

log "2. plan"
"$SPY" -B tools/b5b.py plan --suite "$SUITE" --out "$OUT/plan.json" > /dev/null || { log "PLAN FAILED"; FAIL=1; }
"$SPY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("plan ok:", d["ok"], d["problems"], {k: v["config_hash"][:12] for k, v in d["runs"].items()})' "$OUT/plan.json"

log "3. tokenizer pre-flight"
"$VPY" -B -s tools/b5b.py preflight --suite "$SUITE" --out "$OUT/preflight.json" > /dev/null 2> "$OUT/preflight.err" || { log "PREFLIGHT FAILED"; tail -5 "$OUT/preflight.err"; FAIL=1; }
cat "$OUT/preflight.json"

log "4. shard script dry run (fake model, dev)"
export B5B_DRYRUN=1 B5B_MODEL_CFG=configs/models/fake-oracle70.json B5B_RUNS_ROOT=$OUT/runs ULTRON_CODE=$CODE
export CUDA_VISIBLE_DEVICES=dry-run-no-gpu
CRASH=$("$SPY" -c 'import sys; sys.path.insert(0, "."); from ultron_eval.suite import Suite; print(Suite(sys.argv[1]).items("dev", variants=False)[2]["item_id"])' "$SUITE")
B5B_RUN=n B5B_SHARD=0 B5B_TAG=crash ULTRON_FAKE_CRASH_AT=$CRASH bash slurm/b5b_shard.sbatch > "$OUT/n0-crash.log" 2>&1
echo "n0 with injected crash rc=$? (expected non-zero)"
B5B_RUN=n B5B_SHARD=0 B5B_TAG=resume bash slurm/b5b_shard.sbatch > "$OUT/n0-resume.log" 2>&1 || FAIL=1
for s in 1; do B5B_RUN=n B5B_SHARD=$s bash slurm/b5b_shard.sbatch > "$OUT/n$s.log" 2>&1 || FAIL=1; done
for s in 0 1 2 3; do B5B_RUN=t B5B_SHARD=$s bash slurm/b5b_shard.sbatch > "$OUT/t$s.log" 2>&1 || FAIL=1; done
grep -h '"rc"' "$OUT"/runs/jobs/*/result.json | tr -d ' ' | sort | uniq -c
for r in n t; do "$SPY" -B -m ultron_eval.evaluate "$OUT/runs/$r" --suite "$SUITE" > "$OUT/eval-$r.txt" 2>&1 || FAIL=1; done
"$SPY" -B -m ultron_eval.compare "$OUT/runs/n" "$OUT/runs/t" > "$OUT/compare.txt" 2>&1 || FAIL=1
"$SPY" -c '
import json, os, sys
root = sys.argv[1]
for r in ("n", "t"):
    ids = []
    g = os.path.join(root, r, "generations")
    for f in sorted(os.listdir(g)):
        ids += [json.loads(l)["item_id"] for l in open(os.path.join(g, f)) if l.strip()]
    q = json.load(open(os.path.join(root, r, "eval", "quality.json")))
    print(r, "records", len(ids), "unique", len(set(ids)), "status", q["status"], q["completeness"])
' "$OUT/runs"

log "5. time-limit parser"
echo "own TimeLimit: '$(scontrol show job "$SLURM_JOB_ID" -o | grep -o 'TimeLimit=[^ ]*' | cut -d= -f2)' (expected 00:30:00)"
log "done FAIL=$FAIL"
exit $FAIL
