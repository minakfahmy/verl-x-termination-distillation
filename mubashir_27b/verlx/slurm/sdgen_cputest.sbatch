#!/bin/bash
# CPU-only unit tests of the SD-gen primitives (tests/test_sdgen.py) and the modules they build on, in the frozen
# venv. Tiny random model only; no 27B weights are read, no GPU is allocated. The kernel venv cannot run them on
# a CPU: its causal_conv1d hub kernel is CUDA-only (job <job-id>: "Expected x.is_cuda()"). The GPU job's padding
# and offload identity checks cover that venv on the real model.
#SBATCH --job-name=sdgen-cputest
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=sdgen-cputest-%j.out
set -u
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
VX=${VERLX_CODE:?set VERLX_CODE to the read-only deploy}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
cd "$VX" || exit 2
echo "host=$(hostname) job=${SLURM_JOB_ID:-} code=$(cat DEPLOYED_COMMIT)"
RC=0
PY=$U/env/ultron-gpu-py311/bin/python
$PY -B -m unittest -v tests.test_sdgen tests.test_kdloss tests.test_gpuperf_batched tests.test_hf_prefill 2>&1 | tail -40
[ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
# syntax only (the deploy is read-only, so no __pycache__); both venvs must parse the tools
for P in $PY $U/gpuperf/env/kern-py311/bin/python; do
  $P -B -c 'import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]' \
    tools/sdgen_bench.py tools/sdgen_compute_model.py tools/sdgen_scope_model.py verlx_harness/bench/sdgen.py verlx_harness/bench/kdloss.py || RC=1
done
echo "rc=$RC"
exit $RC
