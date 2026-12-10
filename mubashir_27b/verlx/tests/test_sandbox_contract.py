"""Contract tests for the Apptainer backend using a fake runner (no apptainer binary).

The fake runner records the apptainer command and environment the backend built, then
runs a small trusted probe script with the local interpreter so that the streaming
reader, timeout and process-group kill are exercised for real. No model code runs.
"""
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from verlx_harness.backends import apptainer as ap
from verlx_harness.execution import ExecutionPolicy, IsolationRequired, TrustedFixtureSubprocess
from verlx_harness.schema import Candidate

ROOT = Path(__file__).resolve().parent.parent
QUALIFY = ROOT / "sandbox" / "qualify.py"
PROFILE = ROOT / "sandbox" / "seccomp" / "verlx-deny.json"


class Fake:
    """Replaces the apptainer command with a local python probe."""

    def __init__(self, script="pass", pre=None):
        self.script = script
        self.pre = pre            # callable(cwd) run before spawning
        self.calls = []

    def __call__(self, cmd, env, cwd):
        self.calls.append((cmd, env, cwd))
        if self.pre:
            self.pre(Path(cwd))
        return ap.default_runner([sys.executable, "-I", "-c", self.script], env, cwd)


def backend(fake, tmp, **kw):
    image = tmp / "img.sif"
    image.write_bytes(b"not a real sif")
    return ap.ApptainerBackend(image, tmp / "record.json", runner=fake, host_path="/usr/bin:/bin", **kw)


class Flags(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_flags(self):
        fake = Fake()
        be = backend(fake, self.tmp)
        res = be.run({"a.py": "x=1"}, ["{python}", "-I", "runner.py"], wall_s=5, max_output_bytes=100)
        self.assertEqual(res.returncode, 0)
        cmd = fake.calls[0][0]
        self.assertEqual(cmd[:2], ["apptainer", "exec"])
        self.assertEqual(tuple(cmd[2:2 + len(ap.FLAGS)]), ap.FLAGS)
        for f in ("--bind", "--pwd"):
            self.assertIn(f, cmd)
        for f in ("--memory", "--memory-swap", "--cpus", "--pids-limit"):   # off by default (job <job-id>)
            self.assertNotIn(f, cmd)
        self.assertEqual(cmd[cmd.index("--pwd") + 1], "/work")
        bind = cmd[cmd.index("--bind") + 1]
        self.assertTrue(bind.endswith(":/work"))
        self.assertEqual(bind.split(":")[0], str(fake.calls[0][2]))
        self.assertEqual(cmd.count("--bind"), 1)
        img = cmd.index(str(be.image))
        self.assertEqual(cmd[img + 1:img + 4], [be.image_python, "-I", "-c"])
        self.assertEqual(cmd[img + 4], ap.WRAPPER_SOURCE)
        self.assertEqual(cmd[-3:], [be.image_python, "-I", "runner.py"])
        self.assertNotIn(sys.executable, cmd)
        self.assertNotIn("{python}", cmd)

    def test_cgroup_flags_optional(self):
        fake = Fake()
        backend(fake, self.tmp, cgroup_flags=True).run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        for f in ("--memory", "--memory-swap", "--cpus", "--pids-limit"):
            self.assertIn(f, fake.calls[0][0])
        self.assertEqual(tuple(fake.calls[0][0][2:2 + len(ap.FLAGS)]), ap.FLAGS)

    def test_step_prefix_and_nproc(self):
        fake = Fake()
        step = ("srun", "--overlap", "-n1", "-c1", "--mem=1G")
        be = backend(fake, self.tmp, step_prefix=step, step_job_id="1234567",
                     count_processes=lambda: 40, nproc_margin=64)
        be.run({}, ["{python}", "x.py"], wall_s=5, max_output_bytes=10)
        cmd = fake.calls[0][0]
        self.assertEqual(fake.calls[0][1]["SLURM_JOB_ID"], "1234567")
        self.assertEqual(sorted(fake.calls[0][1]), ["HOME", "LC_ALL", "PATH", "SLURM_JOB_ID"])
        self.assertEqual(tuple(cmd[:len(step)]), step)
        self.assertEqual(cmd[len(step):len(step) + 2], ["apptainer", "exec"])
        w = cmd.index(ap.WRAPPER_SOURCE)
        self.assertEqual(cmd[w + 4], "104")             # NPROC = host count 40 + margin 64
        self.assertEqual(cmd[w + 5], "--")

    def test_seccomp_and_work_root_in_command(self):
        fake = Fake()
        root = self.tmp / "wr"
        root.mkdir(mode=0o700)
        backend(fake, self.tmp, seccomp_profile=str(PROFILE), work_root=str(root)).run(
            {}, ["{python}"], wall_s=5, max_output_bytes=10)
        cmd, _, cwd = fake.calls[0]
        i = cmd.index("--security")
        self.assertEqual(cmd[i + 1], f"seccomp:{PROFILE.resolve()}")
        self.assertLess(i, cmd.index("--bind"))
        self.assertEqual(Path(cwd).parent, root)
        self.assertEqual(list(root.iterdir()), [])                # workdir removed after the run
        fake = Fake()
        backend(fake, self.tmp).run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertNotIn("--security", fake.calls[0][0])

    def test_profile_denies_listed_syscalls(self):
        prof = json.loads(PROFILE.read_text())
        self.assertEqual(prof["defaultAction"], "SCMP_ACT_ALLOW")
        names = {n for r in prof["syscalls"] if r["action"] == "SCMP_ACT_ERRNO" for n in r["names"]}
        spec = importlib.util.spec_from_file_location("verlx_qualify2", QUALIFY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # the probe only tests denied calls; clone3 is denied by the wrapper's own filter instead
        self.assertLessEqual(set(mod.SECCOMP_CALLS) - set(mod.SECCOMP_WANT), names)
        self.assertNotIn("clone3", names)        # apptainer would answer EPERM and break threads
        self.assertIn("pidfd_getfd", names)
        self.assertIn("process_madvise", names)
        rule = next(r for r in prof["syscalls"] if r["names"] == ["clone"])
        self.assertEqual(rule["args"][0]["value"] & 0x10000000, 0x10000000)
        self.assertIn("435", ap.WRAPPER_SOURCE)                  # wrapper stacks clone3 -> ENOSYS
        self.assertIn("0x50026", ap.WRAPPER_SOURCE)
        for must in ("ptrace", "mount", "bpf", "keyctl", "io_uring_setup", "unshare", "setns",
                     "perf_event_open", "userfaultfd", "kexec_load", "init_module"):
            self.assertIn(must, names)

    def test_wrapper_digest_pinned(self):
        be = backend(Fake(), self.tmp, seccomp_profile=str(PROFILE))
        layer = be.limit_layer()
        with mock.patch.object(ap, "WRAPPER_SOURCE", ap.WRAPPER_SOURCE + "#"):
            self.assertNotEqual(layer, be.limit_layer())

    def test_step_prefix_needs_job_id(self):
        # job <job-id>: without the job id srun asked for a new allocation ("Invalid account")
        with self.assertRaises(ValueError):
            backend(Fake(), self.tmp, step_prefix=("srun",), step_job_id="")
        fake = Fake()
        backend(fake, self.tmp).run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertNotIn("SLURM_JOB_ID", fake.calls[0][1])

    @unittest.skipUnless(sys.platform.startswith("linux"), "wrapper runs inside the Linux container")
    def test_wrapper_sets_nproc(self):
        import subprocess as sp
        import ctypes
        # The container runs with NoNewPrivs 1 (--no-privs); without it the kernel refuses the
        # wrapper's seccomp filter and the wrapper fails closed (seen on Turing login-03).
        nnp = lambda: ctypes.CDLL(None).prctl(38, 1, 0, 0, 0)      # PR_SET_NO_NEW_PRIVS
        out = sp.run([sys.executable, "-I", "-c", ap.WRAPPER_SOURCE, str(4 << 30), str(1 << 20), "5", "777", "--",
                      sys.executable, "-c", "import resource as r;print(r.getrlimit(r.RLIMIT_NPROC)[0])"],
                     capture_output=True, text=True, preexec_fn=nnp)
        self.assertEqual(out.stdout.strip(), "777", out.stderr)

    def test_env_scrubbed(self):
        fake = Fake()
        with mock.patch.dict(os.environ, {"APPTAINER_BIND": "/etc:/x", "AWS_SECRET": "s3cr3t"}):
            backend(fake, self.tmp).run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        env = fake.calls[0][1]
        self.assertEqual(set(env), {"PATH", "HOME", "LC_ALL"})
        self.assertNotIn("s3cr3t", json.dumps(env))
        self.assertEqual(env["HOME"], str(fake.calls[0][2]))


class Execution(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_output_and_snapshot(self):
        fake = Fake("import sys; print('hi'); open('out.txt','w').write('made'); sys.exit(3)")
        res = backend(fake, self.tmp).run({"d/a.py": "x=1"}, ["{python}"], wall_s=5, max_output_bytes=100)
        self.assertEqual(res.returncode, 3)
        self.assertEqual(res.stdout, "hi\n")
        self.assertFalse(res.timed_out or res.truncated)
        self.assertEqual(text_view(res.workdir_after), {"d/a.py": "x=1", "out.txt": "made"})
        # P3 contract: full-file digests of every regular file, and nothing else.
        self.assertEqual({k: v for k, v in res.workdir_after.items() if k.startswith("\x00")},
                         {"\x00sha256:d/a.py": _sha("x=1"), "\x00sha256:out.txt": _sha("made")})

    def test_timeout_kills_group(self):
        script = ("import os,sys,time\n"
                  "pid=os.fork()\n"
                  "if pid==0:\n    time.sleep(60)\nprint(pid, flush=True)\ntime.sleep(60)\n")
        res = backend(Fake(script), self.tmp).run({}, ["{python}"], wall_s=0.5, max_output_bytes=100)
        self.assertTrue(res.timed_out)
        self.assertIsNone(res.returncode)
        self.assertLess(res.wall_s, 10)
        child = int(res.stdout.split()[0])
        for _ in range(100):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            try:
                os.waitpid(child, os.WNOHANG)
            except ChildProcessError:
                pass
            time.sleep(0.02)
        else:
            self.fail("child survived the group kill")

    def test_truncation_streams_and_kills(self):
        script = "import sys\nwhile True:\n    sys.stdout.write('x'*65536); sys.stdout.flush()\n"
        t0 = time.monotonic()
        res = backend(Fake(script), self.tmp).run({}, ["{python}"], wall_s=20, max_output_bytes=1000)
        self.assertTrue(res.truncated)
        self.assertFalse(res.timed_out)
        self.assertLessEqual(len(res.stdout), 1000)
        self.assertLess(time.monotonic() - t0, 10)

    def test_stderr_truncation(self):
        script = "import sys\nsys.stderr.write('e'*5000)\n"
        res = backend(Fake(script), self.tmp).run({}, ["{python}"], wall_s=5, max_output_bytes=100)
        self.assertTrue(res.truncated)
        self.assertLessEqual(len(res.stderr), 100)

    def test_path_escape_refused(self):
        fake = Fake()
        be = backend(fake, self.tmp)
        for bad in ("/abs.py", "../x.py", "a/../b.py", "a//b.py", "a/", "", "a\\b.py", "a\x00b", "./a.py", 3):
            with self.assertRaises(ValueError, msg=repr(bad)):
                be.run({bad: ""}, ["{python}"], wall_s=1, max_output_bytes=10)
        self.assertEqual(fake.calls, [])

    def test_symlink_component_refused(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        work = self.tmp / "work"
        work.mkdir()
        (work / "lnk").symlink_to(outside)
        with self.assertRaises(ValueError):
            ap.write_files(work, {"lnk/a.py": "x"})
        self.assertEqual(list(outside.iterdir()), [])

    def test_symlink_excluded_from_snapshot(self):
        secret = self.tmp / "secret.txt"
        secret.write_text("TOPSECRET")
        sdir = self.tmp / "sdir"
        sdir.mkdir()
        (sdir / "inner.txt").write_text("TOPSECRET")

        def pre(cwd):
            (cwd / "l.txt").symlink_to(secret)
            (cwd / "ldir").symlink_to(sdir)

        res = backend(Fake("pass", pre), self.tmp).run({"a.py": "1"}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertEqual(res.workdir_after, {"a.py": "1", "\x00sha256:a.py": _sha("1")})   # no symlink digest
        self.assertNotIn("TOPSECRET", json.dumps(res.workdir_after))
        self.assertNotIn(_sha("TOPSECRET"), json.dumps(res.workdir_after))

    def test_snapshot_caps(self):
        root = self.tmp / "snap"
        root.mkdir()
        for i in range(20):
            (root / f"f{i:02d}.txt").write_text("y" * 100)
        snap = ap.snapshot(root, max_files=5)
        self.assertEqual(len(text_view(snap)), 5)
        self.assertIn("\x00snapshot_truncated", snap)                 # a cut is never silent
        snap = ap.snapshot(root, max_bytes=250)
        self.assertLessEqual(sum(len(v) for v in text_view(snap).values()), 250)
        self.assertLessEqual(len(text_view(snap)), 3)
        self.assertEqual(len(ap.snapshot(root, limit=10)["f00.txt"]), 10)
        # Digests are complete and exact whatever the text caps (P3 review F1/F4).
        full = ap.snapshot(root, max_files=5, limit=10)
        self.assertEqual({k for k in full if k.startswith("\x00sha256:")},
                         {f"\x00sha256:f{i:02d}.txt" for i in range(20)})
        self.assertEqual(full["\x00sha256:f19.txt"], _sha("y" * 100))



def _sha(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def text_view(snap):
    """The text part of a snapshot (P3 contract change: snapshots also carry NUL-prefixed metadata)."""
    return {k: v for k, v in snap.items() if not k.startswith("\x00")}

def record(be, **over):
    rec = {"owner_approval": {"approver": "owner", "date": "2026-10-12"},
           "image_sha256": "abc", "flags": list(ap.FLAGS), "limit_layer": be.limit_layer(),
           "checks": {n: {"verdict": "pass"} for n in ap.REQUIRED_CHECKS}}
    rec.update(over)
    be.record.write_text(json.dumps(rec))


class Qualification(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.be = backend(Fake(), self.tmp, digest=lambda p: "abc", seccomp_profile=str(PROFILE))

    def test_default_false(self):
        self.assertFalse(self.be.isolation_qualified)
        self.assertFalse(ap.ApptainerBackend("/no/img.sif", "/no/rec.json").isolation_qualified)
        self.assertIn("record", self.be.qualification_failure())

    def test_full_record_true(self):
        record(self.be)
        self.assertTrue(self.be.isolation_qualified)

    def test_missing_approval(self):
        record(self.be, owner_approval={"approver": "owner"})
        self.assertFalse(self.be.isolation_qualified)
        record(self.be, owner_approval={"approver": "", "date": "2026-10-12"})
        self.assertFalse(self.be.isolation_qualified)
        record(self.be, owner_approval=None)
        self.assertFalse(self.be.isolation_qualified)

    def test_digest_mismatch(self):
        record(self.be, image_sha256="abd")
        self.assertFalse(self.be.isolation_qualified)
        record(self.be)
        self.assertFalse(backend(Fake(), self.tmp, digest=lambda p: None).isolation_qualified)

    def test_failed_or_missing_check(self):
        checks = {n: {"verdict": "pass"} for n in ap.REQUIRED_CHECKS}
        checks["network"] = {"verdict": "fail"}
        record(self.be, checks=checks)
        self.assertFalse(self.be.isolation_qualified)
        del checks["network"]
        record(self.be, checks=checks)
        self.assertFalse(self.be.isolation_qualified)
        checks["network"] = {"verdict": "unknown"}
        record(self.be, checks=checks)
        self.assertFalse(self.be.isolation_qualified)

    def test_limit_layer_pinned(self):
        record(self.be, limit_layer={**self.be.limit_layer(), "cgroup_flags": True})
        self.assertFalse(self.be.isolation_qualified)
        self.assertIn("limit_layer", self.be.qualification_failure())

    def test_seccomp_profile_required(self):
        be = backend(Fake(), self.tmp, digest=lambda p: "abc")
        record(be)
        self.assertIn("seccomp", be.qualification_failure())
        be = backend(Fake(), self.tmp, digest=lambda p: None if str(p).endswith(".json") else "abc",
                     seccomp_profile=str(self.tmp / "gone.json"))
        record(be)
        self.assertIn("seccomp", be.qualification_failure())     # unreadable profile

    def test_seccomp_digest_and_work_root_pinned(self):
        record(self.be)
        be2 = backend(Fake(), self.tmp, digest=lambda p: "abc" if str(p).endswith(".sif") else "edited",
                      seccomp_profile=str(PROFILE))
        self.assertIn("limit_layer", be2.qualification_failure())
        be3 = backend(Fake(), self.tmp, digest=lambda p: "abc", seccomp_profile=str(PROFILE), work_root="/dev/shm")
        self.assertIn("limit_layer", be3.qualification_failure())

    def test_flag_set_pinned(self):
        record(self.be, flags=list(ap.FLAGS)[:-1])
        self.assertFalse(self.be.isolation_qualified)

    def test_policy_refuses_unqualified(self):
        pol = ExecutionPolicy(TrustedFixtureSubprocess(), isolated=self.be)
        with self.assertRaises(IsolationRequired):
            pol.backend_for(Candidate("i", "c", "model", {"files": {"a.py": "x=1"}}))
        self.assertEqual(pol.backend_for(Candidate("i", "c", "fixture", {})).name,
                         "trusted-fixture-subprocess")
        record(self.be)
        self.assertEqual(pol.backend_for(Candidate("i", "c", "model", {})).name, "apptainer")

    def test_required_checks_match_qualify(self):
        spec = importlib.util.spec_from_file_location("verlx_qualify", QUALIFY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(tuple(mod.REQUIRED_CHECKS), ap.REQUIRED_CHECKS)
        self.assertEqual(tuple(mod.FLAGS), ap.FLAGS)



def load_qualify():
    spec = importlib.util.spec_from_file_location("verlx_qualify", QUALIFY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lstat_with_uid(path, uid):
    """os.lstat replacement that reports another owner for one path (no root needed)."""
    real = os.lstat

    def fake(p, *a, **k):
        st = real(p, *a, **k)
        if str(p) == str(path):
            t = list(st)
            t[4] = uid
            return os.stat_result(t)
        return st
    return fake


class WorkRoot(unittest.TestCase):
    """work_root validation (after job <job-id>: /dev/shm/verlx-sbx vanished mid pass A)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "verlx-sbx"

    def run_once(self, fake=None, **kw):
        fake = fake or Fake()
        be = backend(fake, self.tmp, work_root=str(self.root), **kw)
        return be, fake, be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)

    def assert_refused(self, msg):
        fake = Fake()
        with self.assertRaisesRegex(ap.UnsafeWorkRoot, msg):
            self.run_once(fake)
        self.assertEqual(fake.calls, [])                          # fail closed: nothing ran

    def test_missing_dir_recreated_safely(self):
        be, fake, res = self.run_once()
        self.assertEqual(res.returncode, 0)
        st = os.lstat(self.root)
        self.assertEqual(st.st_mode & 0o777, 0o700)
        self.assertEqual(st.st_uid, os.getuid())
        self.assertEqual(be.work_root_recreations, 1)
        self.assertEqual(Path(fake.calls[0][2]).parent, self.root)

    def test_vanished_between_runs_recovers(self):
        # The job <job-id> failure: the second mkdtemp crashed with FileNotFoundError.
        self.root.mkdir(mode=0o700)
        fake = Fake()
        be = backend(fake, self.tmp, work_root=str(self.root))
        be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        os.rmdir(self.root)
        res = be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(be.work_root_recreations, 1)
        self.assertEqual(len(fake.calls), 2)

    def test_existing_safe_dir_accepted_unchanged(self):
        self.root.mkdir(mode=0o700)
        ino = os.lstat(self.root).st_ino
        be, _, res = self.run_once()
        self.assertEqual(res.returncode, 0)
        self.assertEqual(be.work_root_recreations, 0)
        self.assertEqual(os.lstat(self.root).st_ino, ino)

    def test_wrong_owner_refused(self):
        self.root.mkdir(mode=0o700)
        with mock.patch.object(ap.os, "lstat", lstat_with_uid(self.root, os.getuid() + 1)):
            self.assert_refused("owned by another user")

    def test_open_permissions_refused_not_repaired(self):
        for mode in (0o755, 0o770, 0o701, 0o1777):
            with self.subTest(mode=oct(mode)):
                self.root.mkdir(exist_ok=True)
                os.chmod(self.root, mode)
                self.assert_refused("open to group/other")
                self.assertEqual(os.lstat(self.root).st_mode & 0o7777, mode)

    def test_symlink_substitution_refused(self):
        target = self.tmp / "elsewhere"
        target.mkdir(mode=0o700)
        os.symlink(target, self.root)
        self.assert_refused("symlink")
        self.assertEqual(list(target.iterdir()), [])              # never followed
        os.unlink(self.root)
        os.symlink(self.tmp / "missing", self.root)               # dangling: not created
        self.assert_refused("symlink")
        self.assertFalse((self.tmp / "missing").exists())

    def test_non_directory_refused(self):
        self.root.write_text("x")
        self.assert_refused("not a directory")

    def test_race_on_recreate_validates_winner(self):
        target = self.tmp / "elsewhere"
        target.mkdir(mode=0o700)
        real_mkdir = os.mkdir

        def racing_mkdir(p, mode=0o777, **k):
            if str(p) == str(self.root):
                os.symlink(target, self.root)                     # attacker wins the race
                raise FileExistsError(p)
            return real_mkdir(p, mode, **k)
        with mock.patch.object(ap.os, "mkdir", racing_mkdir):
            self.assert_refused("symlink")

    def test_unsafe_parent_refused(self):
        parent = self.tmp / "shared"
        parent.mkdir()
        os.chmod(parent, 0o777)                                   # world-writable, no sticky bit
        fake = Fake()
        be = backend(fake, self.tmp, work_root=str(parent / "verlx-sbx"))
        with self.assertRaisesRegex(ap.UnsafeWorkRoot, "sticky"):
            be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertFalse((parent / "verlx-sbx").exists())
        self.assertEqual(fake.calls, [])
        os.chmod(parent, 0o1777)                                  # like /dev/shm: allowed
        res = be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertEqual(res.returncode, 0)
        with mock.patch.object(ap.os, "stat", lstat_with_uid(parent, os.getuid() + 1)):
            with self.assertRaisesRegex(ap.UnsafeWorkRoot, "parent owned by another user"):
                be.run({}, ["{python}"], wall_s=5, max_output_bytes=10)

    def test_relative_or_unnormalised_path_refused(self):
        for bad in ("verlx-sbx", str(self.tmp) + "/x/../verlx-sbx", str(self.tmp) + "//verlx-sbx"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ap.UnsafeWorkRoot, "absolute"):
                ap.ensure_work_root(bad)

    def test_diag_log_metadata_only(self):
        log = self.tmp / "diag.jsonl"
        be, _, _ = self.run_once(diag_log=str(log))
        events = [json.loads(ln) for ln in log.read_text().splitlines()]
        self.assertEqual([e["event"] for e in events], ["pre", "recreated", "post"])
        self.assertEqual(events[0]["work_root"], {"exists": False})
        post = events[2]["work_root"]
        self.assertEqual((post["type"], post["own"], post["mode"], post["entries"]), ("dir", True, "700", 0))
        self.assertEqual(events[2]["rc"], 0)
        self.assertNotIn("verlx-sbx-", log.read_text())           # no names or contents

    def test_diag_log_records_refusal_and_never_breaks_a_run(self):
        log = self.tmp / "diag.jsonl"
        self.root.mkdir(mode=0o755)
        with self.assertRaises(ap.UnsafeWorkRoot):
            self.run_once(diag_log=str(log))
        self.assertEqual(json.loads(log.read_text().splitlines()[-1])["event"], "refused")
        os.chmod(self.root, 0o700)
        _, _, res = self.run_once(diag_log=str(self.tmp / "no-such-dir" / "diag.jsonl"))
        self.assertEqual(res.returncode, 0)

    def test_work_root_unset_keeps_default_tempdir(self):
        fake = Fake()
        backend(fake, self.tmp).run({}, ["{python}"], wall_s=5, max_output_bytes=10)
        self.assertEqual(Path(fake.calls[0][2]).parent, Path(tempfile.gettempdir()))


class QualifyWorkRoot(unittest.TestCase):
    """qualify.py applies the same validation and fails closed."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.mod = load_qualify()
        self.image = self.tmp / "img.sif"
        self.image.write_bytes(b"x")
        self.out = self.tmp / "rec.json"

    def main(self, argv):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.mod.main(argv)

    def argv(self, root):
        return ["run", "--image", str(self.image), "--out", str(self.out), "--apptainer", "true",
                "--work-root", str(root)]

    def test_unsafe_work_root_aborts_before_any_probe(self):
        root = self.tmp / "wr"
        root.mkdir(mode=0o775)
        with mock.patch.object(self.mod, "run_check") as rc:
            self.assertEqual(self.main(self.argv(root)), 2)
        rc.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertFalse((root / "verlx-hidden-probe").exists())

    def test_missing_work_root_recreated_0700(self):
        root = self.tmp / "wr"
        with mock.patch.object(self.mod, "run_check", return_value={"verdict": "pass"}):
            self.assertEqual(self.main(self.argv(root)), 0)
        self.assertEqual(os.lstat(root).st_mode & 0o777, 0o700)
        self.assertTrue((root / "verlx-hidden-probe" / "secret.txt").exists())

    def test_refusal_mid_run_fails_that_check(self):
        root = self.tmp / "wr"
        root.mkdir(mode=0o700)

        def rc(be, name):
            if name == "memory":
                raise self.mod_unsafe("work_root is a symlink")
            return {"verdict": "pass"}
        from verlx_harness.backends.apptainer import UnsafeWorkRoot
        self.mod_unsafe = UnsafeWorkRoot
        with mock.patch.object(self.mod, "run_check", rc):
            self.assertEqual(self.main(self.argv(root)), 1)
        rec = json.loads(self.out.read_text())
        self.assertEqual(rec["checks"]["memory"]["verdict"], "fail")
        self.assertIn("symlink", rec["checks"]["memory"]["refused"])
        self.assertEqual(rec["work_root_recreations"], 0)
        self.assertIsNone(rec["owner_approval"])


if __name__ == "__main__":
    unittest.main()
