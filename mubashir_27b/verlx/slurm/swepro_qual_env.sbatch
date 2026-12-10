#!/bin/bash
# SWE-bench Pro CPU qualification, job 1 of 2: image conversion, overlay, network-off and start-up latency.
# Owner standing authorisation 2026-10-18 (docs/AUTHORIZATION_LOG.md, 17:50 EDT entry in VERLX-Harness-p3).
# CPU only, no GPU, no model. Runs only on an academic compute node. Image code runs only inside
# `apptainer exec` with the benchmark flag set (common.BASE_FLAGS) plus --network none.
#
# Inputs: $Q/inputs/instances.tsv  (idx <TAB> instance_id <TAB> digest-pinned ref), written by the operator.
# Outputs: $Q/env-$SLURM_JOB_ID/   (build logs, SIF hashes, probe outputs, latency.tsv)
#
#SBATCH --job-name=verlx-swepro-env
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=swepro-env-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/env-$SLURM_JOB_ID
mkdir -p "$OUT" "$Q/sif" "$Q/cache" || exit 2
log() { echo "[$(date -Is)] $*"; }
now() { date +%s.%N; }
dt() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", b - a}'; }

case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version) kernel=$(uname -r)"
export APPTAINER_CACHEDIR=$Q/cache
export APPTAINER_TMPDIR=/tmp/verlx-swepro-$SLURM_JOB_ID
mkdir -p "$APPTAINER_TMPDIR" && chmod 700 "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT

CONF=$($APT buildcfg SYSCONFDIR 2>/dev/null)/apptainer/apptainer.conf
grep -E '^[[:space:]]*(allow setuid|enable overlay|enable underlay|max loop devices|allow kernel squashfs|allow kernel extfs|enable fusemount|allow net networks|allow net users)' \
  "$CONF" > "$OUT/apptainer-conf.txt" 2>&1
ls -l "$($APT buildcfg LIBEXECDIR)/apptainer/bin/starter-suid" >> "$OUT/apptainer-conf.txt" 2>&1
unshare -U true >> "$OUT/apptainer-conf.txt" 2>&1; echo "unshare -U rc=$?" >> "$OUT/apptainer-conf.txt"
cat "$OUT/apptainer-conf.txt"

FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)

# Host-side egress control (host curl, not image code): shows the node itself has egress, so a failure
# inside the container is caused by --network none.
curl -sS -o /dev/null -w 'host ghcr.io/v2/ http=%{http_code} t=%{time_total}\n' -m 15 https://ghcr.io/v2/ \
  > "$OUT/host-egress.txt" 2>&1
cat "$OUT/host-egress.txt"

NETPROBE='
echo "## interfaces"; ls /sys/class/net 2>&1; cat /proc/net/dev 2>&1 | tail -n +3 | cut -d: -f1
echo "## python tcp"; python3 - <<"EOF" 2>&1
import socket, time
for host, port in (("140.82.112.3", 443), ("1.1.1.1", 53), ("8.8.8.8", 53)):
    t = time.time()
    try:
        s = socket.create_connection((host, port), timeout=5); s.close(); print("CONNECTED", host, port)
    except OSError as e:
        print("FAILED", host, port, type(e).__name__, e, "%.3fs" % (time.time() - t))
for name in ("ghcr.io", "pypi.org"):
    try:
        print("RESOLVED", name, socket.getaddrinfo(name, 443)[0][4])
    except OSError as e:
        print("DNS_FAILED", name, type(e).__name__, e)
EOF
echo "## bash /dev/tcp"; (timeout 5 bash -c "exec 3<>/dev/tcp/140.82.112.3/443" && echo CONNECTED) 2>&1 || echo "FAILED rc=$?"
if command -v curl >/dev/null; then echo "## curl"; curl -sS -m 5 -o /dev/null https://ghcr.io/v2/ 2>&1; echo "curl rc=$?"; fi
'

PERMPROBE='
echo "## id"; id; echo "HOME=$HOME USER=${USER:-} PWD=$PWD"
echo "## ownership"; ls -ld / /app /app/.git /tmp /root /home 2>&1; stat -c "%U:%G %a %n" /app/* 2>/dev/null | head -5
echo "## tools"; git --version; python3 --version 2>&1; command -v node npm npx redis-server 2>&1
echo "## git (as is)"; git -C /app rev-parse HEAD 2>&1 | tail -2
echo "## git (safe.directory env)"; GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*" git -C /app rev-parse HEAD 2>&1 | tail -2
echo "## size"; du -sh /app 2>/dev/null
'

OVPROBE='
echo "## writes"
for p in /app/.verlx_probe /app/.git/verlx_probe /tmp/verlx_probe /root/verlx_probe; do
  (echo x > "$p") 2>/dev/null && echo "WRITE_OK $p" || echo "WRITE_DENIED $p"
done
f=$(git -C /app ls-files 2>/dev/null | head -1)
[ -z "$f" ] && f=$(GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*" git -C /app ls-files | head -1)
(echo "# verlx" >> "/app/$f") 2>/dev/null && echo "MODIFY_OK /app/$f" || echo "MODIFY_DENIED /app/$f"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
cd /app && git reset --hard HEAD >/dev/null 2>&1 && echo "GIT_RESET_OK" || echo "GIT_RESET_FAILED: $(git reset --hard HEAD 2>&1 | tail -1)"
dd if=/dev/zero of=/tmp/verlx_fill bs=1M count=256 status=none && echo "FILL_256M_OK" || echo "FILL_256M_FAILED"; rm -f /tmp/verlx_fill
'

printf 'idx\tinstance_id\tmode\tn\tmean_s\tmin_s\tmax_s\tfirst_s\n' > "$OUT/latency.tsv"
while IFS=$'\t' read -r idx iid ref; do
  [ -z "$idx" ] && continue
  case "$ref" in *@sha256:????????????????????????????????????????????????????????????????) ;; *) log "refusing tag-only ref $ref"; continue ;; esac
  SIF=$Q/sif/swepro-$idx.sif
  D=$OUT/$idx; mkdir -p "$D"
  echo "$iid" > "$D/instance_id"; echo "$ref" > "$D/ref"
  if [ ! -s "$SIF" ]; then
    echo "$APT build $SIF docker://$ref" > "$D/build-argv.txt"
    t0=$(now); timeout 45m "$APT" build "$SIF" "docker://$ref" > "$D/build.log" 2>&1; rc=$?; t1=$(now)
    echo "rc=$rc wall_s=$(dt "$t0" "$t1")" > "$D/build-result.txt"
  else
    echo "reused existing SIF (rc=prev)" > "$D/build-result.txt"
  fi
  log "[$idx] build: $(cat "$D/build-result.txt")"
  [ -s "$SIF" ] || { log "[$idx] no SIF"; continue; }
  sha256sum "$SIF" > "$D/sif.sha256"; stat -c '%s' "$SIF" > "$D/sif.bytes"
  "$APT" inspect --environment "$SIF" > "$D/inspect-env.txt" 2>&1
  "$APT" inspect --labels "$SIF" > "$D/inspect-labels.txt" 2>&1

  timeout 10m "$APT" exec "${FLAGS[@]}" "$SIF" /bin/bash --noprofile --norc -c "$PERMPROBE" > "$D/perm.txt" 2>&1
  echo "rc=$?" >> "$D/perm.txt"
  timeout 2m "$APT" exec "${FLAGS[@]}" "$SIF" /bin/bash --noprofile --norc -c "$NETPROBE" > "$D/net.txt" 2>&1
  echo "rc=$?" >> "$D/net.txt"
  log "[$idx] net: $(grep -cE '^CONNECTED|^RESOLVED' "$D/net.txt") successes, $(grep -cE 'FAILED' "$D/net.txt") failures"

  OV=$OUT/$idx/overlay.img
  t0=$(now); "$APT" overlay create --size 2048 "$OV" > "$D/overlay-create.txt" 2>&1; rc=$?; t1=$(now)
  echo "rc=$rc wall_s=$(dt "$t0" "$t1")" >> "$D/overlay-create.txt"
  timeout 10m "$APT" exec "${FLAGS[@]}" --overlay "$OV" "$SIF" /bin/bash --noprofile --norc -c "$OVPROBE" > "$D/overlay.txt" 2>&1
  echo "rc=$?" >> "$D/overlay.txt"
  timeout 2m "$APT" exec "${FLAGS[@]}" --overlay "$OV" "$SIF" /bin/bash --noprofile --norc -c \
    'for p in /tmp/verlx_probe /app/.verlx_probe /root/verlx_probe; do [ -e "$p" ] && echo "PERSISTED $p" || echo "ABSENT $p"; done' \
    > "$D/overlay-persist.txt" 2>&1
  echo "rc=$?" >> "$D/overlay-persist.txt"
  log "[$idx] overlay: $(tr '\n' ' ' < "$D/overlay.txt" | cut -c1-400)"

  # Contingency for root-owned /app: copy the repo into a user-owned host dir from INSIDE the container
  # (the container sees only /dest), so it can be bound at /app. Measures size and time.
  CP=$OUT/$idx/repo; mkdir -p "$CP"
  t0=$(now); timeout 20m "$APT" exec "${FLAGS[@]}" --bind "$CP:/dest:rw" "$SIF" /bin/cp -a /app/. /dest/ \
    > "$D/extract.txt" 2>&1; rc=$?; t1=$(now)
  echo "rc=$rc wall_s=$(dt "$t0" "$t1") bytes=$(du -sb "$CP" | cut -f1) files=$(find "$CP" | wc -l)" >> "$D/extract.txt"
  timeout 5m "$APT" exec "${FLAGS[@]}" --overlay "$OV" --bind "$CP:/app:rw" --pwd /app "$SIF" /bin/bash --noprofile --norc -c \
    'id -u; stat -c "%u %n" /app /app/.git; git rev-parse HEAD; git status --short | head -5; echo "status_lines=$(git status --short | wc -l)"; touch /app/.verlx_bind && echo BIND_WRITE_OK' \
    > "$D/extract-git.txt" 2>&1
  echo "rc=$?" >> "$D/extract-git.txt"
  log "[$idx] extract: $(tail -1 "$D/extract.txt") | $(tr '\n' ' ' < "$D/extract-git.txt" | cut -c1-300)"

  # Start-up latency: N=10 sequential /bin/true per mode (first run listed separately).
  for mode in plain overlay overlay+binds; do
    case $mode in
      plain) X=() ;;
      overlay) X=(--overlay "$OV") ;;
      overlay+binds) X=(--overlay "$OV" --bind "$CP:/app:rw" --bind "$D:/workspace:rw" --pwd /app) ;;
    esac
    ts=()
    for i in $(seq 1 11); do
      t0=$(now); "$APT" exec "${FLAGS[@]}" "${X[@]}" "$SIF" /bin/true >/dev/null 2>&1; t1=$(now)
      ts+=("$(dt "$t0" "$t1")")
    done
    printf '%s\n' "${ts[@]}" | python3 -I -c "
import sys
v=[float(x) for x in sys.stdin.read().split()]
w=v[1:]
print('$idx\t$iid\t$mode\t%d\t%.3f\t%.3f\t%.3f\t%.3f' % (len(w), sum(w)/len(w), min(w), max(w), v[0]))" >> "$OUT/latency.tsv"
  done
  log "[$idx] latency done"
done < "$Q/inputs/instances.tsv"

cat "$OUT/latency.tsv"
du -sh "$Q/sif" "$Q/cache" 2>/dev/null
sacct -j "$SLURM_JOB_ID" -o JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS -P > "$OUT/sacct.txt" 2>/dev/null
log "done; results in $OUT"
