"""Resource bounds of TrustedFixtureSubprocess (independent review findings; authored code only)."""
import tempfile
import unittest
from pathlib import Path

from verlx_harness.execution import TrustedFixtureSubprocess, _snapshot


class ExecBounds(unittest.TestCase):
    def test_stdout_flood_is_capped(self):
        src = "import sys\nchunk = 'x' * 65536\nfor _ in range(80):\n    sys.stdout.write(chunk)\n"
        r = TrustedFixtureSubprocess().run({"f.py": src}, ["{python}", "f.py"], wall_s=10,
                                           max_output_bytes=4096, max_file_bytes=1 << 20)
        self.assertTrue(r.truncated)
        self.assertLessEqual(len(r.stdout), 4096)
        self.assertNotEqual(r.returncode, 0)        # killed by RLIMIT_FSIZE past 1 MiB

    def test_small_output_untouched(self):
        r = TrustedFixtureSubprocess().run({"f.py": "print('ok')\n"}, ["{python}", "f.py"], wall_s=10,
                                           max_output_bytes=4096)
        self.assertEqual((r.returncode, r.stdout, r.truncated), (0, "ok\n", False))

    def test_snapshot_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in range(30):
                (root / f"f{i}.txt").write_text("y" * 5000)
            snap = _snapshot(root, limit=100, max_files=10)
            self.assertIn("\x00snapshot_truncated", snap)
            files = [k for k in snap if not k.startswith("\x00")]
            self.assertEqual(len(files), 10)
            self.assertTrue(all(len(snap[k]) == 100 for k in files))


if __name__ == "__main__":
    unittest.main()
