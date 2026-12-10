#!/bin/bash
# SWE-bench Pro qualification phase 2: convert the pre-registered pilot set by digest (no blob cache kept) and
# verify the HOME fix. CPU only; image code runs only inside `apptainer exec` with BASE_FLAGS + --network none.
# Phase 3: SWEPRO_INPUTS / SWEPRO_SIF select the inputs and SIF dirs; an existing SIF is reused, not rebuilt.
# Inputs: $Q/inputs-p2/instances.tsv (idx, instance_id, digest-pinned ref). Outputs: $Q/sif-p2/, $Q/p2build-<job>/
#
#SBATCH --job-name=verlx-swepro-p2build
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=swepro-p2build-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/p2build-$SLURM_JOB_ID
IN=$Q/${SWEPRO_INPUTS:-inputs-p2}
SIFD=$Q/${SWEPRO_SIF:-sif-p2}
mkdir -p "$OUT" "$SIFD" || exit 2
log() { echo "[$(date -Is)] $*"; }
now() { date +%s.%N; }
dt() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", b - a}'; }
case "$(hostname)" in login*|turing|turing.*|head*) log "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || { log "apptainer module missing"; exit 2; }
APT=$(which apptainer)
log "host=$(hostname) job=$SLURM_JOB_ID $($APT --version)"
export APPTAINER_TMPDIR=/tmp/verlx-swepro-$SLURM_JOB_ID
mkdir -p "$APPTAINER_TMPDIR" && chmod 700 "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)
printf 'idx\tinstance_id\tbuild_rc\twall_s\tsif_bytes\tsif_sha256\n' > "$OUT/builds.tsv"
while IFS=$'\t' read -r idx iid ref; do
  [ -z "$idx" ] && continue
  case "$ref" in *@sha256:????????????????????????????????????????????????????????????????) ;; *) log "refusing tag-only ref $ref"; continue ;; esac
  SIF=$SIFD/swepro-$idx.sif
  if [ -s "$SIF" ]; then log "[$idx] SIF exists, reused (sha256 $(sha256sum "$SIF" | cut -c1-16))"; continue; fi
  echo "$APT build --disable-cache $SIF docker://$ref" > "$OUT/build-argv-$idx.txt"
  t0=$(now); timeout 30m "$APT" build --disable-cache "$SIF" "docker://$ref" > "$OUT/build-$idx.log" 2>&1; rc=$?; t1=$(now)
  sha=$( [ -s "$SIF" ] && sha256sum "$SIF" | cut -c1-64 ); bytes=$( [ -s "$SIF" ] && stat -c %s "$SIF" )
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$idx" "$iid" "$rc" "$(dt "$t0" "$t1")" "${bytes:-0}" "${sha:-none}" >> "$OUT/builds.tsv"
  log "[$idx] build rc=$rc wall=$(dt "$t0" "$t1")s bytes=${bytes:-0}"
  if [ "$idx" = 1 ] && [ -s "$SIF" ]; then
    # HOME fix check: --env HOME (expected overridden) vs /usr/bin/env HOME=/root (agent executor) vs export (entryscript_v2)
    { echo "env-flag: $("$APT" exec "${FLAGS[@]}" --env HOME=/root "$SIF" /bin/sh -c 'echo $HOME' 2>/dev/null)"
      echo "usr-bin-env: $("$APT" exec "${FLAGS[@]}" "$SIF" /usr/bin/env HOME=/root /bin/bash --noprofile --norc -c 'echo $HOME; cd ~ && pwd' 2>/dev/null | tr '\n' ' ')"
      echo "export: $("$APT" exec "${FLAGS[@]}" "$SIF" /bin/bash --noprofile --norc -c 'export HOME=/root; echo $HOME; cd ~ && pwd' 2>/dev/null | tr '\n' ' ')"
    } > "$OUT/home-check.txt"; cat "$OUT/home-check.txt"
  fi
done < "$IN/instances.tsv"
cat "$OUT/builds.tsv"
du -sh "$SIFD" "$Q" 2>/dev/null
log "done"
