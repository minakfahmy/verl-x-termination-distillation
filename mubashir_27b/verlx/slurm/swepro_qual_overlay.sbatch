#!/bin/bash
# SWE-bench Pro CPU qualification, job 1b: writable ext3 overlay under setuid Apptainer.
# Job <job-id> MEASURED that `apptainer overlay create` fails on <cpu-node> ("mkfs.ext3 seems too old as it
# doesn't support -d"). This probe builds the same ext3 overlay file without -d: a sparse file formatted by
# the host mkfs.ext3 with `-E root_owner=<uid>:<gid>`, so the invoking user owns the overlay root. No
# privilege is added: the image is mounted by Apptainer's own setuid starter, exactly as an
# `apptainer overlay create` image would be. CPU only; uses the SIF converted by job <job-id>.
# Job <job-id> MEASURED the real cause: the mkfs.ext3 on PATH (spack e2fsprogs 1.47.3, which has -d) fails with
# "Couldn't init profile successfully (error: 22)" because its mke2fs.conf is missing. So MKE2FS_CONFIG is
# pointed at /etc/mke2fs.conf (or an empty file: built-in defaults) and the standard
# `apptainer overlay create` is tried first; the manual root_owner image is the fallback.
#
#SBATCH --job-name=verlx-swepro-ovl
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=swepro-ovl-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/ovl-$SLURM_JOB_ID
SIF=${SWEPRO_SIF:-$Q/sif/swepro-1.sif}
mkdir -p "$OUT" || exit 2
log() { echo "[$(date -Is)] $*"; }
case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) sif=$SIF"
MKFS=$(command -v mkfs.ext3 || echo /sbin/mkfs.ext3)
log "mkfs=$MKFS $($MKFS -V 2>&1 | head -1)"
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)

ls -l /etc/mke2fs.conf /sbin/mkfs.ext3 /usr/sbin/mkfs.ext3 2>&1
if [ -r /etc/mke2fs.conf ]; then export MKE2FS_CONFIG=/etc/mke2fs.conf; else : > "$OUT/mke2fs.conf"; export MKE2FS_CONFIG=$OUT/mke2fs.conf; fi
log "MKE2FS_CONFIG=$MKE2FS_CONFIG; $($MKFS -V 2>&1 | head -1)"
OV=$OUT/overlay.img
t0=$(date +%s.%N)
"$APT" overlay create --size 4096 "$OV" > "$OUT/overlay-create.txt" 2>&1; rc=$?
log "apptainer overlay create rc=$rc wall_s=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.3f", b-a}') $(cat "$OUT/overlay-create.txt")"
if [ $rc -ne 0 ]; then
  rm -f "$OV"; truncate -s 4G "$OV" && "$MKFS" -q -F -E root_owner="$(id -u):$(id -g)" "$OV" > "$OUT/mkfs.txt" 2>&1
  log "fallback mkfs rc=$? $(cat "$OUT/mkfs.txt")"
fi
log "overlay allocated=$(du -h "$OV" | cut -f1) apparent=$(du -h --apparent-size "$OV" | cut -f1)"

PROBE='
id -u
for p in /app/.verlx_probe /app/.git/verlx_probe /tmp/verlx_probe /root/verlx_probe /usr/local/verlx_probe; do
  (echo x > "$p") 2>/dev/null && echo "WRITE_OK $p" || echo "WRITE_DENIED $p"
done
f=$(git -C /app ls-files | head -1)
(echo "# verlx" >> "/app/$f") && echo "MODIFY_OK /app/$f" || echo "MODIFY_DENIED /app/$f"
git -C /app status --short | head -3
git -C /app reset --hard HEAD >/dev/null 2>&1 && echo GIT_RESET_OK || echo GIT_RESET_FAILED
git -C /app status --short | wc -l
dd if=/dev/zero of=/tmp/verlx_fill bs=1M count=1024 status=none && echo FILL_1G_OK || echo FILL_1G_FAILED
rm -f /tmp/verlx_fill
'
timeout 5m "$APT" exec "${FLAGS[@]}" --overlay "$OV" "$SIF" /bin/bash --noprofile --norc -c "$PROBE" > "$OUT/probe.txt" 2>&1
echo "rc=$?" >> "$OUT/probe.txt"; cat "$OUT/probe.txt"
timeout 2m "$APT" exec "${FLAGS[@]}" --overlay "$OV" "$SIF" /bin/bash --noprofile --norc -c \
  'for p in /tmp/verlx_probe /app/.verlx_probe /root/verlx_probe; do [ -e "$p" ] && echo "PERSISTED $p" || echo "ABSENT $p"; done' \
  > "$OUT/persist.txt" 2>&1
echo "rc=$?" >> "$OUT/persist.txt"; cat "$OUT/persist.txt"
# The SIF itself must be unchanged by overlay writes (fresh container without overlay).
timeout 2m "$APT" exec "${FLAGS[@]}" "$SIF" /bin/bash --noprofile --norc -c \
  '[ -e /app/.verlx_probe ] && echo "LEAKED_INTO_SIF" || echo "SIF_CLEAN"; git -C /app status --short | wc -l' > "$OUT/sif-clean.txt" 2>&1
cat "$OUT/sif-clean.txt"
log "done"
