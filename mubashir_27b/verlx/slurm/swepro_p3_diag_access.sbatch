#!/bin/bash
# SWE-bench Pro phase 3 diagnostic: the qutebrowser verifiers fail at conftest import with HypothesisWarning
# "the default location is unusable ... path='/app/.hypothesis/examples'" (job <job-id>). Hypothesis decides
# usability with os.access(dir, R_OK|W_OK|X_OK). This checks access() against real writes under the FUSE root.
# Also (tutanota job <job-id>: "cd: can't cd to build/test" right after tsc created it): the umask and whether a
# freshly created directory can be entered. Trusted probe only, qutebrowser SIF, network none, fresh overlay. Diagnosis only; the grader is not changed.
#
#SBATCH --job-name=verlx-swepro-diagacc
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=swepro-diagacc-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/diagacc-$SLURM_JOB_ID; mkdir -p "$OUT" || exit 2
case "$(hostname)" in login*|turing|turing.*|head*) echo "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || exit 2
APT=$(which apptainer)
echo "host=$(hostname) job=$SLURM_JOB_ID host-umask=$(umask)"
MKE2FS_CONFIG=/etc/mke2fs.conf "$APT" overlay create --size 2048 "$OUT/ov.img" >/dev/null 2>&1 || exit 2
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)
PROBE='
export HOME=/root
echo "## umask in container: $(umask)"
cd /app && mkdir -p verlx_d/sub && stat -c "mkdir mode %a" verlx_d/sub && (cd verlx_d/sub && echo "cd into new dir OK") || echo "cd into new dir FAILED"
(umask 022; mkdir -p /app/verlx_e/sub && stat -c "mkdir under umask 022: mode %a" /app/verlx_e/sub && cd /app/verlx_e/sub && echo "cd OK under umask 022") || echo "cd FAILED under umask 022"
rm -rf /app/verlx_d /app/verlx_e
python3 - <<"PY"
import os, stat
for p in ("/app", "/tmp", "/root", "/app/tests"):
    st = os.stat(p)
    try:
        open(os.path.join(p, ".verlx_w"), "w").close(); w = "write OK"; os.unlink(os.path.join(p, ".verlx_w"))
    except OSError as e:
        w = "write FAIL %s" % e
    print(p, oct(stat.S_IMODE(st.st_mode)), "uid", st.st_uid, "access R/W/X:", os.access(p, os.R_OK), os.access(p, os.W_OK),
          os.access(p, os.X_OK), "| eaccess W:", os.access(p, os.W_OK, effective_ids=True) if os.access in os.supports_effective_ids else "n/a", "|", w)
PY
python3 -c "import hypothesis, hypothesis.database as d; print(\"hypothesis\", hypothesis.__version__); print(\"_usable_dir(/app/.hypothesis/examples):\", d._usable_dir(\"/app/.hypothesis/examples\"))" 2>&1 | tail -2
'
timeout 5m "$APT" exec "${FLAGS[@]}" --overlay "$OUT/ov.img" "$Q/sif-p3/swepro-3.sif" /bin/bash --noprofile --norc -c "$PROBE" 2>&1
rm -f "$OUT/ov.img"
