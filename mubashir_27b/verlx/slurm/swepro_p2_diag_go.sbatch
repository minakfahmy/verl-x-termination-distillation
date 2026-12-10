#!/bin/bash
# SWE-bench Pro phase 2 diagnostic: the Go verifiers fail with "runtime/cgo: gcc: fork/exec /usr/bin/gcc: operation
# not permitted" (jobs <job-id>/<job-id>). Checks whether this is the FUSE 0700-chdir restriction (go runs gcc with
# cwd inside its 0700 $WORK dir). Trusted probe only: a 3-line cgo program in /tmp, built inside the vuls SIF with
# network none and a fresh overlay; plus a CGO_ENABLED=0 control. Diagnosis only; the grader is not changed.
# Rev 2 (after job <job-id> showed WORK=/tmp/go-build* mode 700 but cut the error lines): print the build rc.
#
#SBATCH --job-name=verlx-swepro-diaggo
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=swepro-diaggo-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/diaggo-$SLURM_JOB_ID; mkdir -p "$OUT" || exit 2
case "$(hostname)" in login*|turing|turing.*|head*) echo "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || exit 2
APT=$(which apptainer)
echo "host=$(hostname) job=$SLURM_JOB_ID"
MKE2FS_CONFIG=/etc/mke2fs.conf "$APT" overlay create --size 2048 "$OUT/ov.img" >/dev/null 2>&1 || exit 2
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)
PROBE='
export HOME=/root
mkdir -p /tmp/cg && cd /tmp/cg
printf "package main\n// int two() { return 2; }\nimport \"C\"\nfunc main() { println(C.two()) }\n" > main.go
printf "module cg\ngo 1.20\n" > go.mod
echo "## go version: $(go version)"
echo "## cgo build"; go build -o cg . > /tmp/b.log 2>&1; echo "rc=$?"; grep -E "operation not permitted|gcc" /tmp/b.log | head -3
echo "## cgo build run: $(./cg 2>&1)"
w=$(go build -work -o cg2 . 2>&1 | sed -n "s/^WORK=//p" | head -1); [ -n "$w" ] && stat -c "WORK dir mode %a owner %u" "$w" 2>&1
echo "## CGO_ENABLED=0 control"; CGO_ENABLED=0 go build -o cg3 . 2>&1 | tail -2; echo "rc=$?"
echo "## gcc direct, cwd 0755"; mkdir -p /tmp/d755 && cd /tmp/d755 && gcc --version | head -1
'
timeout 10m "$APT" exec "${FLAGS[@]}" --overlay "$OUT/ov.img" "$Q/sif-p2/swepro-9.sif" /bin/bash --noprofile --norc -c "$PROBE" 2>&1
rm -f "$OUT/ov.img"
