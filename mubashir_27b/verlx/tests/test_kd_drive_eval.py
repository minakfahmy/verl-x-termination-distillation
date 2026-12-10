"""tools/kd_drive.py eval refusal paths and slurm/kd_drive_eval.sbatch (Phase 5.6), CPU only: every refusal fires
BEFORE any model load (no Slurm allocation exists here, so reaching guard_real proves the checks before it passed)."""
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

_WHY = None
try:
    import kd_drive
    from verlx_harness.kd import dataset as D
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


@unittest.skipUnless(HAVE, "imports failed: " + str(_WHY))
class DriveEvalRefusals(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-eval-"))
        self.addCleanup(self._rm)
        self.items = [{"item_id": f"t{i}", "statement": f"synthetic statement {i}"} for i in range(3)]
        (self.d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in self.items))
        (self.d / "tpl.txt").write_text("{statement}\n{starter_code}")
        self.sha = D.write_eval_manifest(self.d / "manifest.json", self.items, {"label": "SYNTHETIC test manifest"})
        self.env = {k: os.environ.pop(k) for k in ("SLURM_JOB_ID", "KD_APPROVED_BY") if k in os.environ}

    def _rm(self):
        os.environ.update(self.env)
        for p in self.d.rglob("*"):
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
        shutil.rmtree(self.d, True)

    def run_eval(self, *extra, items=None, arm="T0"):
        argv = ["eval", "--ultron-core", str(self.d), "--items", str(items or self.d / "items.jsonl"), "--template",
                str(self.d / "tpl.txt"), "--out", str(self.d / "out"), "--arm", arm] + list(extra)
        with self.assertRaises(SystemExit) as cm:
            kd_drive.main(argv)
        return str(cm.exception.code)

    def good(self):
        return ["--eval-manifest", str(self.d / "manifest.json"), "--expected-sha256", self.sha]

    def test_missing_manifest_or_digest_refused(self):
        self.assertIn("needs --eval-manifest and --expected-sha256", self.run_eval())
        self.assertIn("needs --eval-manifest", self.run_eval("--eval-manifest", str(self.d / "manifest.json")))
        self.assertIn("needs --eval-manifest", self.run_eval("--expected-sha256", self.sha))

    def test_wrong_published_digest_refused(self):
        msg = self.run_eval("--eval-manifest", str(self.d / "manifest.json"), "--expected-sha256", "0" * 64)
        self.assertIn("differs from the published digest", msg)

    def test_items_differing_from_the_manifest_refused(self):
        other = self.d / "other.jsonl"
        other.write_text("".join(json.dumps(dict(i, statement=i["statement"] + "!")) + "\n" for i in self.items))
        self.assertIn("differs from the frozen manifest", self.run_eval(*self.good(), items=other))
        fewer = self.d / "fewer.jsonl"
        fewer.write_text("".join(json.dumps(i) + "\n" for i in self.items[:2]))
        self.assertIn("refusing", self.run_eval(*self.good(), items=fewer))   # a shard is not the frozen item set

    def test_edited_or_writable_manifest_refused(self):
        m = self.d / "manifest.json"
        os.chmod(m, 0o644)
        self.assertIn("writable", self.run_eval(*self.good()))
        body = json.loads(m.read_text())
        body["meta"]["label"] = "edited"
        m.write_text(json.dumps(body))
        os.chmod(m, 0o444)
        self.assertIn("hash mismatch", self.run_eval(*self.good()))

    def test_arm_adapter_pairing_refused_before_load(self):
        self.assertIn("T0 runs without --adapter", self.run_eval(*self.good(), "--adapter", str(self.d)))
        self.assertIn("need their exported adapter", self.run_eval(*self.good(), arm="A3"))
        ad = self.d / "adapter-S"
        ad.mkdir()
        (ad / "adapter_model.safetensors").write_bytes(b"x")
        self.assertIn("no KD_IDENTITY.json", self.run_eval(*self.good(), "--adapter", str(ad), arm="A3"))
        (ad / "KD_IDENTITY.json").write_text(json.dumps({"arm": "S", "step": 9}))
        self.assertIn("trained as arm S, not D1", self.run_eval(*self.good(), "--adapter", str(ad), arm="A3"))
        empty = self.d / "adapter-empty"
        empty.mkdir()
        self.assertIn("no adapter files", self.run_eval(*self.good(), "--adapter", str(empty), arm="A2"))

    def test_valid_inputs_reach_the_allocation_guard_and_load_nothing(self):
        msg = self.run_eval(*self.good())
        self.assertIn("only inside a Slurm allocation", msg)
        ad = self.d / "adapter-D1"
        ad.mkdir()
        (ad / "adapter_model.safetensors").write_bytes(b"x")
        (ad / "KD_IDENTITY.json").write_text(json.dumps({"arm": "D1", "step": 9}))
        self.assertIn("only inside a Slurm allocation", self.run_eval(*self.good(), "--adapter", str(ad), arm="A3"))
        self.assertFalse((self.d / "out").exists())

    def test_sbatch_is_confirmatory_only_and_prepared(self):
        sb = (REPO / "slurm" / "kd_drive_eval.sbatch").read_text()
        self.assertIn("PREPARED, NOT SUBMITTED", sb)
        self.assertNotIn("--development", [x for line in sb.splitlines() if not line.startswith("#")
                                           for x in line.split()])
        for v in ("KD_EVAL_MANIFEST:?", "KD_EVAL_SHA256:?", "KD_EVAL_ARM:?", "KD_EVAL_ITEMS:?"):
            self.assertIn(v, sb)
        self.assertIn('--eval-manifest "$MAN" --expected-sha256 "$SHA"', sb)
        self.assertIn("#SBATCH --gres=gpu:1", sb)
        self.assertIn("kd_preflight", sb)


if __name__ == "__main__":
    unittest.main()
