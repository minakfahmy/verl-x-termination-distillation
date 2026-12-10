"""seatbelt-2 isolation, limits and safe-extraction tests (harmless fixtures only).

Every "attack" here only targets a canary directory created by the test, or the sandbox itself.
A denied operation is detected by the program exiting with code 7 on PermissionError; any other
outcome (success, or a different error that would mean the call was *allowed* but failed for
another reason) fails the test.
"""
import os
import shutil
import socket
import tempfile
import unittest

from ultron_eval import sandbox, sandbox2

DENIED = 7


def guarded(stmt):
    return ("import sys\ntry:\n" + "".join(f"    {l}\n" for l in stmt.splitlines())
            + f"except PermissionError:\n    sys.exit({DENIED})\nsys.exit(0)\n")


@unittest.skipUnless(sandbox2.available(), "macOS sandbox-exec required")
class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outside = os.path.realpath(tempfile.mkdtemp(prefix="ultron-canary-"))
        cls.canary = os.path.join(cls.outside, "secret.txt")
        with open(cls.canary, "w") as f:
            f.write("CANARY")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.outside, ignore_errors=True)

    def denied(self, stmt, **kw):
        r = sandbox2.run_source(guarded(stmt), timeout_s=30, cpu_s=30, **kw)
        self.assertEqual(r["returncode"], DENIED, f"not denied: {stmt!r} -> {r['status']} {r['stderr_tail'][-300:]}")

    def test_reads_outside_denied(self):
        self.denied(f"open({self.canary!r}).read()")
        self.denied(f"import os; os.listdir({self.outside!r})")
        self.denied(f"import os; os.listdir({os.path.expanduser('~')!r})")
        self.denied("open('/etc/passwd').read()")
        self.denied("import os; os.listdir('/tmp')")
        self.denied("import os; os.listdir('/Users')")

    def test_metadata_outside_denied(self):          # W2
        self.denied(f"import os; os.stat({self.canary!r})")
        self.denied(f"import os; os.lstat({os.path.expanduser('~/.ssh')!r})")

    def test_writes_outside_denied(self):
        self.denied(f"open({os.path.join(self.outside, 'new.txt')!r}, 'w').write('x')")
        self.denied(f"open({self.canary!r}, 'a').write('x')")
        self.denied("open('/tmp/ultron-sbx2-write-test', 'w').write('x')")
        self.denied(f"import os; os.symlink({self.outside!r}, 'link'); open('link/via-link.txt', 'w').write('x')")
        self.assertEqual(sorted(os.listdir(self.outside)), ["secret.txt"])
        with open(self.canary) as f:
            self.assertEqual(f.read(), "CANARY")

    def test_symlink_read_outside_denied(self):
        self.denied(f"import os; os.symlink({self.canary!r}, 's'); open('s').read()")

    def test_network_denied(self):
        self.denied("import socket; socket.create_connection(('127.0.0.1', 9), timeout=2)")
        self.denied("import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)")
        self.denied("import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b'x', ('127.0.0.1', 9))")
        self.denied("import socket; socket.socket(socket.AF_UNIX).connect('/var/run/syslog')")
        self.denied("import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()")

    def test_dns_fails(self):
        r = sandbox2.run_source("import socket\ntry:\n    socket.getaddrinfo('example.com', 80)\nexcept OSError:\n"
                                "    raise SystemExit(7)\n", timeout_s=30, cpu_s=30)
        self.assertEqual(r["returncode"], DENIED)

    def test_process_creation_denied(self):
        self.denied("import os; os.fork()")
        self.denied("import subprocess; subprocess.run(['/bin/echo', 'x'])")
        self.denied("import os; os.posix_spawn('/bin/echo', ['echo'], {})")
        self.denied("import os; os.execv('/bin/echo', ['echo'])")
        r = sandbox2.run_source("import os, sys\nsys.exit(7 if os.system('/bin/echo x') != 0 else 0)\n",
                                timeout_s=30, cpu_s=30)
        self.assertEqual(r["returncode"], DENIED)

    def test_env_is_minimal(self):
        r = sandbox2.run_source("import os, json; print(json.dumps(sorted(os.environ)))", timeout_s=30, cpu_s=30)
        keys = set(__import__("json").loads(r["stdout_tail"]))
        self.assertFalse({k for k in keys if k.startswith(("DYLD_", "PYTHONPATH", "SSH_", "AWS", "HF_", "ANTHROPIC"))})
        self.assertIn("USER", keys)

    def test_torch_imports(self):                   # W5
        r = sandbox2.run_source("import torch, numpy\nprint(float(torch.ones(4).sum()) + float(numpy.ones(2).sum()))",
                                timeout_s=120, cpu_s=120)
        self.assertEqual((r["status"], r["stdout_tail"].strip()), ("ok", "6.0"), r["stderr_tail"][-500:])

    def test_self_test(self):
        ok, details = sandbox2.self_test()
        self.assertTrue(ok, details)


@unittest.skipUnless(sandbox2.available(), "macOS sandbox-exec required")
class Limits(unittest.TestCase):
    def test_wall_timeout(self):
        r = sandbox2.run_source("import time\nwhile True: time.sleep(1)", timeout_s=2, cpu_s=30)
        self.assertEqual(r["status"], "timeout")
        self.assertLess(r["wall_s"], 6)

    def test_cpu_limit(self):
        r = sandbox2.run_source("while True: pass", timeout_s=30, cpu_s=1)
        self.assertEqual(r["status"], "cpu_limit")

    def test_memory_watchdog(self):                 # W3
        r = sandbox2.run_source("b = bytearray(3 << 30)\nfor i in range(0, len(b), 4096): b[i] = 1\n",
                                timeout_s=60, cpu_s=60, mem_bytes=512 << 20)
        self.assertEqual(r["status"], "memory_limit")
        self.assertGreater(r["peak_rss"], 256 << 20)

    def test_output_limit(self):                    # W4
        r = sandbox2.run_source("import sys\nwhile True: sys.stdout.write('x' * 65536)", timeout_s=30, cpu_s=30,
                                fsize_bytes=1 << 20)
        self.assertEqual(r["status"], "output_limit")
        self.assertLessEqual(len(r["stdout_tail"]), 4000)

    def test_disk_fill_limited(self):
        r = sandbox2.run_source("f = open('big', 'wb')\nwhile True: f.write(b'0' * 65536)", timeout_s=30, cpu_s=30,
                                fsize_bytes=1 << 20)
        self.assertEqual(r["status"], "output_limit")

    def test_fd_limit(self):
        r = sandbox2.run_source("fs = [open('f%d' % i, 'w') for i in range(1000)]", timeout_s=30, cpu_s=30, nofile=64)
        self.assertEqual(r["status"], "error")
        self.assertIn("Too many open files", r["stderr_tail"])

    def test_threads_cannot_escape_limits(self):
        r = sandbox2.run_source("import threading\ndef spin():\n    while True: pass\n"
                                "for _ in range(8): threading.Thread(target=spin, daemon=True).start()\n"
                                "import time\ntime.sleep(60)", timeout_s=3, cpu_s=30)
        self.assertIn(r["status"], ("timeout", "cpu_limit"))

    def test_exit_status_mapping(self):
        self.assertEqual(sandbox2.run_source("raise SystemExit(3)")["status"], "error")
        self.assertEqual(sandbox2.run_source("pass")["status"], "ok")


@unittest.skipUnless(sandbox2.available(), "macOS sandbox-exec required")
class Extraction(unittest.TestCase):
    def test_regular_output_extracted(self):
        r = sandbox2.run_source("open('obs.json', 'w').write('{\"a\": 1}')", outputs=["obs.json"])
        self.assertEqual(r["outputs"], {"obs.json": b'{"a": 1}'})

    def test_symlink_output_refused(self):
        r = sandbox2.run_source("import os; os.symlink('/etc/hosts', 'obs.json')", outputs=["obs.json"])
        self.assertEqual(r["outputs"], {})
        self.assertIn("obs.json", r["output_errors"])

    def test_symlinked_dir_refused(self):
        r = sandbox2.run_source("import os; os.symlink('/etc', 'd')", outputs=["d/hosts"])
        self.assertIn("d/hosts", r["output_errors"])

    def test_hardlink_output_refused(self):
        r = sandbox2.run_source("import os; open('a', 'w').write('x'); os.link('a', 'obs.json')", outputs=["obs.json"])
        self.assertIn("obs.json", r["output_errors"])

    def test_oversize_output_refused(self):
        r = sandbox2.run_source("open('obs.json', 'w').write('x' * 5000)", outputs=["obs.json"], output_cap=1000)
        self.assertIn("obs.json", r["output_errors"])

    def test_fifo_output_refused(self):
        r = sandbox2.run_source("import os; os.mkfifo('obs.json')", outputs=["obs.json"])
        self.assertNotIn("obs.json", r["outputs"])

    def test_unsafe_relative_paths(self):
        for bad in ("../x", "/etc/hosts", "a//b", ""):
            with self.assertRaises(sandbox2.UnsafeOutput):
                sandbox2._safe_rel(bad)

    def test_workdir_removed(self):
        r = sandbox2.run_source("import os; print(os.getcwd())")
        self.assertFalse(os.path.exists(r["stdout_tail"].strip()))


class Unavailable(unittest.TestCase):
    def test_refuses_without_sandbox(self):
        orig = sandbox2.available
        sandbox2.available = lambda: False
        try:
            with self.assertRaises(sandbox2.SandboxUnavailable):
                sandbox2.run_source("pass")
        finally:
            sandbox2.available = orig

    def test_seatbelt1_untouched(self):
        self.assertEqual(sandbox.SANDBOX_VERSION, "seatbelt-1")
        self.assertEqual(sandbox2.SANDBOX_VERSION, "seatbelt-2")

    def test_profile_rejects_special_paths(self):
        with self.assertRaises(sandbox2.SandboxUnavailable):
            sandbox2.render_profile('/tmp/a"b', "/opt/x")


if __name__ == "__main__":
    unittest.main()
