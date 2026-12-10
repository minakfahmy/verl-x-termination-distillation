"""Held-out isolation enforced in code (review e146fad2 H2): verlx_harness/kd/isolation.py and its entry points."""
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

from verlx_harness.kd import dataset as D, isolation as ISO  # noqa: E402


class Isolation(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-iso-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.held = ["h1", "h2", "h3"]
        self.digest = D.write_eval_manifest(self.d / "heldout.json", [{"item_id": i} for i in self.held], {"split": "test"})
        self.fam = {"h1": "c900", "h2": "c900", "h3": "c901", "t1": "c100", "t2": "c101", "t3": "c900"}

    def attest(self, ids, fam=None, name="iso.json"):
        return ISO.attest(ids, self.d / "heldout.json", self.digest, fam or self.fam, self.d / name)

    def test_attest_and_require(self):
        att = self.attest(["t2", "t1", "t1"])
        self.assertEqual((att["train_ids"], att["n_heldout"], att["heldout_families"]), (["t1", "t2"], 3, 2))
        self.assertFalse(os.stat(self.d / "iso.json").st_mode & stat.S_IWUSR)        # written read-only
        ISO.require(self.d / "iso.json", self.digest, ["t1"])
        for ids, digest, why in ((["t1", "t9"], self.digest, "not cleared"), (["t1"], "0" * 64, "different held-out"),
                                 (["t1"], None, "need --isolation")):
            with self.assertRaisesRegex(ISO.IsolationError, why):
                ISO.require(self.d / "iso.json", digest, ids)

    def test_attest_refusals(self):
        for ids, fam, why in ((["h1"], None, "evaluation item"), (["t3"], None, "shares family"),
                              (["t1", "tx"], None, "no family"),
                              (["t1"], {k: v for k, v in self.fam.items() if k != "h3"}, "no family")):
            with self.assertRaisesRegex(ISO.IsolationError, why):
                self.attest(ids, fam, name=f"x{len(why)}.json")
        with self.assertRaisesRegex(ISO.IsolationError, "held-out manifest"):
            ISO.attest(["t1"], self.d / "heldout.json", "0" * 64, self.fam, self.d / "bad.json")

    def test_tampered_attestation_refused(self):
        self.attest(["t1"])
        p = self.d / "iso.json"
        att = json.loads(p.read_text())
        os.chmod(p, 0o644)
        for edit in ({"train_ids": ["t1", "h1"]}, {"heldout_manifest_sha256": "1" * 64}):
            p.write_text(json.dumps(dict(att, **edit)))
            with self.assertRaisesRegex(ISO.IsolationError, "intact|altered|different"):
                ISO.require(p, self.digest, ["t1"])

    def test_pool_prompts_cli_needs_isolation(self):
        import kd_pool
        self.attest(["t1"])
        probs = self.d / "p.jsonl"
        probs.write_text(json.dumps({"problem_id": "t1", "statement": "s", "split": "train"}) + "\n")
        tpl = self.d / "t.txt"
        tpl.write_text("{statement}")
        base = ["prompts", "--problems", str(probs), "--template", str(tpl), "--out", str(self.d / "o.jsonl")]
        with self.assertRaisesRegex(SystemExit, "need --isolation"):
            kd_pool.main(base)
        kd_pool.main(base + ["--isolation", str(self.d / "iso.json"), "--heldout-sha256", self.digest])
        self.assertEqual(len((self.d / "o.jsonl").read_text().splitlines()), 1)
        probs.write_text(json.dumps({"problem_id": "h1", "statement": "s", "split": "train"}) + "\n")
        with self.assertRaisesRegex(SystemExit, "not cleared"):
            kd_pool.main(base + ["--isolation", str(self.d / "iso.json"), "--heldout-sha256", self.digest])

    def test_pool_build_cli_needs_isolation_and_refuses_eval_rows(self):
        # review 464794f3 (H2): the pool boundary is gated before any tokenizer is loaded
        import kd_pool
        self.attest(["t1"])
        gen, ver, pr = self.d / "g.jsonl", self.d / "v.jsonl", self.d / "pr.jsonl"
        gen.write_text(json.dumps({"item_id": "t1", "repeat": 1, "meta": {"kd": {"kind": "rollout"}}}) + "\n")
        ver.write_text("")
        pr.write_text(json.dumps({"item_id": "t1"}) + "\n")
        base = ["build", "--gen", str(gen), "--verdicts", str(ver), "--prompts", str(pr), "--tokenizer", "/nonexistent",
                "--out", str(self.d / "pool.jsonl"), "--sandbox-record-sha", "0" * 64]
        iso = ["--isolation", str(self.d / "iso.json"), "--heldout-sha256", self.digest]
        with self.assertRaisesRegex(SystemExit, "need --isolation"):
            kd_pool.main(base)
        pr.write_text(json.dumps({"item_id": "h1"}) + "\n")
        with self.assertRaisesRegex(SystemExit, "not cleared"):
            kd_pool.main(base + iso)
        gen.write_text(json.dumps({"item_id": "t1", "repeat": 1, "meta": {"kd": {"kind": "eval"}}}) + "\n")
        with self.assertRaisesRegex(SystemExit, "evaluation generations"):
            kd_pool.main(base + iso)


if __name__ == "__main__":
    unittest.main()
