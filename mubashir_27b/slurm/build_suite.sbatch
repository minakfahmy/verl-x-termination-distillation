#!/bin/bash
# B1: build the frozen benchmark suite and run all CPU tests against it. CPU only, no GPU.
#SBATCH --job-name=ultron-build-suite
# account: set SBATCH_ACCOUNT in the environment
# partition: set SBATCH_PARTITION in the environment
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/ultron/logs/build_suite-%j.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
U=${KD_SCRATCH:-/scratch/$USER}/ultron
SUITE=$U/data/items/ultron-bench-1.0-b1
echo "host=$(hostname) job=$SLURM_JOB_ID gpus=${CUDA_VISIBLE_DEVICES:-none} commit=$(cat $U/code/DEPLOYED_COMMIT) start=$(date -Is)"
cd $U/code
/usr/bin/python3 -B -m ultron_eval.build configs/suite/b1.json "$SUITE"
ULTRON_SUITE_DIR=$SUITE /usr/bin/python3 -B -m unittest discover -s tests -t . -v 2>&1
chmod a-w "$SUITE"/dev "$SUITE"/test "$SUITE"
echo "end=$(date -Is)"
