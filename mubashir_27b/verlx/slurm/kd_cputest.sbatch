#!/bin/bash
# J-C0  KD CPU test suite in Turing's exact kernel venv (transformers 5.17, torch 2.14, peft 0.21) on a CPU node.
# PREPARED, NOT SUBMITTED; needs owner approval (a CPU-only Slurm job). Tiny random models only: no Qwen weights, no
# GPU, no generated-code execution. This is the "complete pinned-environment CPU run" review c2ec4a3d asked for
# before J-T1. Projected 0 GPU-h, ~5 CPU-min. Includes the end-to-end CPU smoke (tests.test_kd_drivers:
# rollout -> pool -> S/D1/D2 (A2/A3/A4) steps -> evaluation, tiny random models, nothing executed).
#
#SBATCH --job-name=kd-cputest
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=kd-cputest-%j.out
export KD_GPUS=0
source "${VERLX_CODE:?}/slurm/kd_common.sh"
kd_preflight 1
export CUDA_VISIBLE_DEVICES=""
# CUDA-only kernel packages in the kern venv (causal_conv1d, fla) are selected at import time and fail on a CPU
# (job <job-id>); hide them so the CPU suite takes the torch reference path. J-S1 never sets this.
export PYTHONPATH="$VX/slurm/cpu_shim:$PYTHONPATH"
TMPD=$(mktemp -d /tmp/kd-cputest-XXXX) && trap 'rm -rf "$TMPD"; kd_release' EXIT
# docs + slurm: the arm-naming consistency test reads them; p3inf: the frozen C4096 model config (drivers policy)
# DEPLOYED_COMMIT: the copy has no git, so calpilot.git_commit() reads it; without it the mock pilot's identity
# had code_commit None while its stages bound the exported KD_COMMIT (J-C0 <job-id>, 2 calpilot failures)
cd "$TMPD" && cp -r "$VX/verlx_harness" "$VX/tests" "$VX/tools" "$VX/p3conf" "$VX/p3inf" "$VX/docs" "$VX/slurm" \
  "$VX/DEPLOYED_COMMIT" . && chmod -R u+w .
# every tests/test_kd_*.py module (new KD test files are never left out), plus the shared kernels they rely on
MODS=$(cd tests && ls test_kd_*.py | sed 's/\.py$//; s/^/tests./' | tr '\n' ' ')
echo "modules: $MODS tests.test_kdloss tests.test_sdgen tests.test_hf_prefill" | tee "$OUT/modules.txt"
"$PY" -B -c "import sys,torch,transformers,peft,safetensors; print('python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'peft',peft.__version__,'safetensors',safetensors.__version__)" | tee "$OUT/env.txt"
# shellcheck disable=SC2086
timeout 25m "$PY" -B -m unittest -v $MODS tests.test_kdloss tests.test_sdgen tests.test_hf_prefill \
  > "$OUT/cputest.log" 2>&1
RC=$?
tail -3 "$OUT/cputest.log"
SKIPS=$(grep -cE "\.\.\. skipped" "$OUT/cputest.log")
log "skipped tests: $SKIPS"
[ "$RC" -eq 0 ] && [ "$SKIPS" -gt 0 ] && { log "FAIL: the pinned environment must run every test (no skips)"; RC=6; }
sha256sum "$OUT/cputest.log" > "$OUT/SHA256SUMS"
log "done rc=$RC (log $OUT/cputest.log)"
exit $RC
