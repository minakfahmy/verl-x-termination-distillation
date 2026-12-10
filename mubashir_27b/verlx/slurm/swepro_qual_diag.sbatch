#!/bin/bash
# SWE-bench Pro qualification, diagnostic job 3: why the ansible verifier's requirement step fails with
# "PermissionError: [Errno 1] Operation not permitted: b'/tmp/ansible-test-*-requirements'" under the
# setuid Apptainer grade argv (job <job-id>). Trusted probe commands only, inside the ansible SIF, network
# none, fresh overlay; plus a --writable-tmpfs control. CPU only.
# Job <job-id> MEASURED: subprocess with cwd=<fresh 0700 mkdtemp dir> fails with EPERM, in both the overlay
# and the --writable-tmpfs container; the root fs is a FUSE mount. This revision adds chdir by mode/owner
# and the full mountinfo.
#
#SBATCH --job-name=verlx-swepro-diag
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=swepro-diag-%j.out

set -uo pipefail
Q=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron/verlx/swepro-qual
OUT=$Q/diag-$SLURM_JOB_ID
SIF=$Q/sif/swepro-2.sif
mkdir -p "$OUT" || exit 2
case "$(hostname)" in login*|turing|turing.*|head*) echo "refusing: login host"; exit 2 ;; esac
module load apptainer/1.4.1 >/dev/null 2>&1 || exit 2
APT=$(which apptainer)
echo "host=$(hostname) job=$SLURM_JOB_ID $($APT --version)"
FLAGS=(--containall --cleanenv --no-home --no-mount hostfs,cwd,tmp --pid --ipc --uts --no-privs --network none)
MKE2FS_CONFIG=/etc/mke2fs.conf "$APT" overlay create --size 2048 "$OUT/overlay.img" || exit 2
PROBE='
echo "## mounts"; grep -E " / | /tmp | /app " /proc/self/mountinfo
echo "## exec script in /tmp, /root, /app"
for d in /tmp /root /app; do printf "#!/bin/sh\necho ran\n" > $d/verlx_x.sh; chmod +x $d/verlx_x.sh; $d/verlx_x.sh 2>&1 | sed "s|^|$d: |"; done
echo "## python mkdtemp + cwd + exec, as ansible-test does"
python3 - <<"PY" 2>&1
import os, subprocess, sys, tempfile
d = tempfile.mkdtemp(prefix="ansible-test-", suffix="-requirements")
print("mkdtemp", d, oct(os.stat(d).st_mode))
for argv, kw in ((["true"], {"cwd": d}), (["true"], {}), (["true"], {"preexec_fn": os.setsid}),
                 (["true"], {"start_new_session": True})):
    try:
        subprocess.run(argv, check=True, **kw); print("OK", argv, list(kw))
    except Exception as e:
        print("FAIL", argv, list(kw), type(e).__name__, e)
PY
echo "## chdir into fresh dirs (mode, owner)"
python3 - <<"PY" 2>&1
import os, tempfile
for mode in (0o700, 0o750, 0o755):
    d = tempfile.mkdtemp(prefix="verlx-"); os.chmod(d, mode); st = os.stat(d)
    try:
        os.chdir(d); r = "chdir OK"
    except OSError as e:
        r = "chdir FAIL %s" % e
    os.chdir("/")
    print(oct(mode), "uid", st.st_uid, "gid", st.st_gid, "me", os.getuid(), os.getgid(), "groups", os.getgroups(), r)
PY
echo "## full mountinfo"; cat /proc/self/mountinfo | cut -c1-200
echo "## ansible-test requirements.py execute_command"
f=$(ls /app/test/lib/ansible_test/_util/target/setup/requirements.py 2>/dev/null)
[ -n "$f" ] && grep -n "def execute_command" -A25 "$f" | head -40
grep -n "requirements\b\|mkdtemp\|def install" "$f" | head -20
'
echo "=== overlay"; timeout 5m "$APT" exec "${FLAGS[@]}" --overlay "$OUT/overlay.img" "$SIF" /bin/bash --noprofile --norc -c "$PROBE" 2>&1
echo "=== writable-tmpfs control"; timeout 5m "$APT" exec "${FLAGS[@]}" --writable-tmpfs "$SIF" /bin/bash --noprofile --norc -c "$PROBE" 2>&1 | sed -n '1,/## ansible-test/p'
rm -f "$OUT/overlay.img"
