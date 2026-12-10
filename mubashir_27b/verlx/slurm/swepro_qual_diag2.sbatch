#!/bin/bash
# SWE-bench Pro qualification, diagnostic job 4: why the container root is a FUSE mount (where chdir into a
# user-owned 0700/0750 directory fails with EPERM, MEASURED jobs <job-id>/<job-id>). Runs apptainer --debug on
# the ansible SIF from /scratch (cephfs) and from a node-local /tmp copy, overlay and plain, and records which
# mount path (kernel squashfs/overlay vs squashfuse/fuse-overlayfs) Apptainer chose, plus the chdir check.
# Trusted probe commands only; network none. CPU only.
#
#SBATCH --job-name=verlx-swepro-diag2
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=swepro-diag2-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/diag2-$SLURM_JOB_ID
mkdir -p "$OUT" || exit 2
case "$(hostname)" in login*|turing|turing.*|head*) echo "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || exit 2
APT=$(which apptainer)
echo "host=$(hostname) job=$SLURM_JOB_ID $($APT --version)"
grep -nE '^[[:space:]]*#?[[:space:]]*(allow kernel squashfs|allow kernel extfs|enable overlay|sessiondir max size|mount slave)' \
  "$($APT buildcfg SYSCONFDIR)/apptainer/apptainer.conf"
LOC=/tmp/verlx-diag2-$SLURM_JOB_ID; mkdir -p "$LOC" && chmod 700 "$LOC"; trap 'rm -rf "$LOC"' EXIT
cp "$Q/sif/swepro-2.sif" "$LOC/a.sif"
MKE2FS_CONFIG=/etc/mke2fs.conf "$APT" overlay create --size 1024 "$LOC/ov.img" >/dev/null 2>&1
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)
CHK='grep -E " / " /proc/self/mountinfo | cut -c1-160; python3 -c "
import os,tempfile
d=tempfile.mkdtemp(); 
try:
    os.chdir(d); print(\"chdir 0700 OK\")
except OSError as e: print(\"chdir 0700 FAIL\", e)"'
for sif in "$Q/sif/swepro-2.sif" "$LOC/a.sif"; do
  for ov in none overlay; do
    X=(); [ $ov = overlay ] && X=(--overlay "$LOC/ov.img")
    echo "=== sif=$sif overlay=$ov"
    timeout 3m "$APT" --debug exec "${FLAGS[@]}" "${X[@]}" "$sif" /bin/bash --noprofile --norc -c "$CHK" > "$OUT/dbg.txt" 2>&1
    grep -iE "squashfuse|fuse-overlayfs|fuse2fs|kernel squashfs|Mounting .*(overlay|squashfs)|overlay.*(kernel|fuse)|fallback|falling back|chdir 0700| / " "$OUT/dbg.txt" | cut -c1-230 | head -25
  done
done
