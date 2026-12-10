"""B3: environment-drift guard against configs/env.lock.json."""
import json
import os
import unittest

from ultron_eval.envcheck import check, installed_packages

from .fixtures import REPO, tmpdir

LOCK = os.path.join(REPO, "configs", "env.lock.json")


def locked():
    with open(LOCK) as f:
        lock = json.load(f)
    return lock, dict(lock["packages"]), lock["python"].split()[0]


class TestEnvCheck(unittest.TestCase):
    def test_identical_environment_passes_and_hash_matches_snapshot_tool(self):
        lock, pkgs, py = locked()
        r = check(LOCK, installed=pkgs, python_version=py)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["non_critical_diffs"], {})
        self.assertEqual(r["installed_packages_sha256"], lock["packages_sha256"])
        self.assertEqual(r["critical"]["torch"], "2.14.0")

    def test_critical_version_drift_is_refused(self):
        _, pkgs, py = locked()
        r = check(LOCK, installed=dict(pkgs, transformers="5.18.0"), python_version=py)
        self.assertFalse(r["ok"])
        self.assertEqual(r["problems"], ["transformers: installed 5.18.0 != locked 5.17.0"])

    def test_critical_package_that_must_stay_absent(self):
        _, pkgs, py = locked()     # fused linear-attention kernels would change Qwen3.5 numerics
        r = check(LOCK, installed=dict(pkgs, **{"flash_linear_attention": "0.4.0"}), python_version=py)
        self.assertEqual(r["problems"], ["flash-linear-attention: installed 0.4.0 != locked absent"])

    def test_missing_critical_package_and_python_minor(self):
        _, pkgs, _ = locked()
        pkgs.pop("bitsandbytes")
        r = check(LOCK, installed=pkgs, python_version="3.12.3")
        self.assertEqual(r["problems"], ["python 3.12.3 != locked 3.11.12",
                                         "bitsandbytes: installed absent != locked 0.50.2"])

    def test_non_critical_drift_is_recorded_not_refused(self):
        _, pkgs, py = locked()
        r = check(LOCK, installed=dict(pkgs, rich="16.0.0", newpkg="1"), python_version="3.11.99")
        self.assertTrue(r["ok"])
        self.assertEqual(r["non_critical_diffs"], {"newpkg": [None, "1"], "rich": ["15.0.0", "16.0.0"]})

    def test_reads_this_interpreter_without_importing(self):
        # no specific package is guaranteed (Debian/Ubuntu system Python ships without pip)
        pkgs = installed_packages()
        self.assertTrue(all(isinstance(k, str) and k == k.lower() and "_" not in k
                            and isinstance(v, str) for k, v in pkgs.items()))
        r = check(LOCK)              # any interpreter: a consistent report, never a crash
        self.assertEqual(r["ok"], not r["problems"])
        self.assertEqual(sorted(r["critical"]), sorted(k.replace("_", "-") for k in locked()[0]["critical"]))


if __name__ == "__main__":
    unittest.main()
