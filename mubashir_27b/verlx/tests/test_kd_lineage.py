"""PROPOSED training-side lineage manifest tool (tools/kd_lineage.py; Phase 5.9 C1-06, gate G4). Synthetic rows only."""
import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import kd_lineage as KL  # noqa: E402
from verlx_harness.kd import clearance as CL, dataset as D, isolation as ISO  # noqa: E402


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


class Lineage(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-lin-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        d = self.d
        self.fam = {"t1": "cf-contest:100", "t2": "cf-contest:101", "t3": "cf-contest:102", "h1": "cf-contest:900"}
        # an attestation needs an eval manifest; the manifest itself is never a build input
        digest = D.write_eval_manifest(d / "hx.json", [{"item_id": "h1"}], {"split": "test"})
        ISO.attest(["t1", "t2"], d / "hx.json", digest, self.fam, d / "iso.json")
        clr = CL.sign({"schema": 2, "cleared": ["t2:" + "a" * 64, "t3:" + "b" * 64], "hits": [],
                       "problems_without_hidden_material": [], "public_example_policy": "keep",
                       "public_examples_removed": {}, "screened_hidden_sha256": "c" * 64, "hidden_sha256": "c" * 64,
                       "tokenizer_sha256": "d" * 64})
        (d / "clr.json").write_text(json.dumps(clr, sort_keys=True))
        wj(d / "pool.jsonl", [{"item_id": "t3", "contest_id": 102, "canon_key": "102/C"},
                              {"problem_id": "t4", "contest_id": "103", "statement": "four"}])
        wj(d / "public.jsonl", [{"problem_id": "t1", "statement": "one"}, {"problem_id": "t4", "statement": "four"}])
        (d / "families.json").write_text(json.dumps(self.fam))
        (d / "train_ids.txt").write_text("t1\nt2\n\n")
        self.inputs = {"attestation": [d / "iso.json"], "clearance": [d / "clr.json"], "rows": [d / "pool.jsonl"],
                       "statements": [d / "public.jsonl"], "families": [d / "families.json"],
                       "ids": [d / "train_ids.txt"]}

    def build(self, name="lin.json", **over):
        inputs = dict(self.inputs, **over)
        return KL.build(inputs, self.d / name)

    def cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = KL.main([str(a) for a in argv])
        return rc, buf.getvalue()

    def sealed(self, rows, name="fam_list.jsonl"):
        wj(self.d / name, rows)
        return self.d / name

    # ---- build -------------------------------------------------------------------------------------------------
    def test_build_content(self):
        m = self.build()
        self.assertEqual(m["kind"], "kd-lineage-v1 PROPOSED")
        self.assertEqual([p["problem_id"] for p in m["problems"]], ["t1", "t2", "t3", "t4"])
        by = {p["problem_id"]: p for p in m["problems"]}
        self.assertEqual(by["t3"]["normalised_id"], "102/C")                  # canon_key wins
        self.assertEqual(by["t4"]["family"], "cf-contest:103")                 # family from the row's contest_id
        self.assertEqual(by["t1"]["family"], "cf-contest:100")
        self.assertIsNone(by["t2"]["statement_sha256"])                        # no public statement given
        self.assertEqual(by["t1"]["statement_sha256"], ISO.statement_sha256("one"))
        self.assertEqual(by["t4"]["statement_sha256"], ISO.statement_sha256("four"))
        self.assertEqual(set(Path(s).name for s in by["t2"]["sources"]), {"iso.json", "clr.json", "train_ids.txt"})
        self.assertEqual([s["role"] for s in m["sources"]], sorted(s["role"] for s in m["sources"]))
        self.assertEqual((m["n_problems"], m["n_families"], m["n_with_statement"], m["n_sources"]), (4, 4, 2, 6))
        self.assertFalse(os.stat(self.d / "lin.json").st_mode & stat.S_IWUSR)   # written read-only

    def test_build_deterministic(self):
        self.build("a.json")
        self.build("b.json")
        self.assertEqual((self.d / "a.json").read_bytes(), (self.d / "b.json").read_bytes())

    def test_self_digest(self):
        m = self.build()
        on_disk = json.loads((self.d / "lin.json").read_text())
        self.assertEqual(on_disk, m)
        body = {k: v for k, v in on_disk.items() if k != "self_digest"}
        self.assertEqual(on_disk["self_digest"], ISO._digest(body))
        self.assertEqual(KL.verify(self.d / "lin.json")["ok"], True)

    def test_tamper_detected(self):
        self.build()
        p = self.d / "lin.json"
        m = json.loads(p.read_text())
        os.chmod(p, 0o644)
        m["problems"][0]["family"] = "cf-contest:1"
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(KL.LineageError, "intact"):
            KL.verify(p)
        with self.assertRaisesRegex(SystemExit, "intact"):
            KL.main(["verify", "--manifest", str(p)])
        # a changed or missing source is reported by verify
        self.build("lin2.json")
        (self.d / "train_ids.txt").write_text("t1\nt2\nt9\n")
        rep = KL.verify(self.d / "lin2.json")
        self.assertFalse(rep["ok"])
        self.assertEqual([x["problem"] for x in rep["problems"]], ["changed"])
        (self.d / "train_ids.txt").unlink()
        self.assertEqual([x["problem"] for x in KL.verify(self.d / "lin2.json")["problems"]], ["missing"])
        self.assertEqual(self.cli("verify", "--manifest", self.d / "lin2.json")[0], 1)

    def test_tampered_inputs(self):
        att = json.loads((self.d / "iso.json").read_text())
        os.chmod(self.d / "iso.json", 0o644)
        (self.d / "iso.json").write_text(json.dumps(dict(att, train_ids=["t1", "t2", "h1"])))
        with self.assertRaisesRegex(KL.LineageError, "intact"):
            self.build()
        clr = json.loads((self.d / "clr.json").read_text())
        clr["cleared"].append("h1:" + "e" * 64)
        (self.d / "clr.json").write_text(json.dumps(clr))
        with self.assertRaisesRegex(KL.LineageError, "clearance self digest"):
            self.build(attestation=[])

    def test_missing_family(self):
        (self.d / "train_ids.txt").write_text("t1\nt2\nt7\n")
        with self.assertRaisesRegex(KL.LineageError, "no family.*t7"):
            self.build()
        self.assertFalse((self.d / "lin.json").exists())
        # families JSON and the row contest must agree
        (self.d / "train_ids.txt").write_text("t1\n")
        (self.d / "families.json").write_text(json.dumps(dict(self.fam, t3="cf-contest:5")))
        with self.assertRaisesRegex(KL.LineageError, "families JSON says"):
            self.build()

    def test_heldout_name_refused(self):
        # refused by basename before any open: the files do not exist
        for bad in ("heldout.draw.json", "SEALED_MANIFEST.json", "EXCLUSION_SUPERSET_MANIFEST.json",
                    "items.codeforces.jsonl", "lcb_problems.jsonl", "problems.jsonl", "x/pool.heldout_candidates.jsonl"):
            with self.assertRaisesRegex(KL.LineageError, "refusing by name"):
                self.build(ids=[self.d / "train_ids.txt", self.d / "nope" / bad])
        self.assertFalse((self.d / "lin.json").exists())
        with self.assertRaisesRegex(SystemExit, "refusing by name"):
            KL.main(["build", "--ids", str(self.d / "nope" / "heldout.txt"), "--out", str(self.d / "lin.json")])
        # a row carrying hidden material is refused
        wj(self.d / "p2.jsonl", [{"problem_id": "t1", "contest_id": 100, "tests": [{"input": "1", "output": "2"}]}])
        with self.assertRaisesRegex(KL.LineageError, "hidden-material"):
            self.build(rows=[self.d / "p2.jsonl"])

    def test_extra_stmt_keys(self):
        wj(self.d / "public.jsonl", [{"problem_id": "t1", "statement": "one", "split": "train"}])
        with self.assertRaisesRegex(KL.LineageError, "only problem_id and statement"):
            self.build()
        wj(self.d / "public.jsonl", [{"problem_id": "t1"}])
        with self.assertRaisesRegex(KL.LineageError, "needs problem_id and a string statement"):
            self.build()
        # two statement sources disagreeing on one problem is an error
        wj(self.d / "public.jsonl", [{"problem_id": "t4", "statement": "FOUR"}])
        with self.assertRaisesRegex(KL.LineageError, "statement digest for t4 differs"):
            self.build()

    def test_overwrite_refused(self):
        self.build()
        before = (self.d / "lin.json").read_bytes()
        with self.assertRaisesRegex(KL.LineageError, "write-once"):
            self.build()
        with self.assertRaisesRegex(SystemExit, "write-once"):
            KL.main(["build", "--ids", str(self.d / "train_ids.txt"), "--families", str(self.d / "families.json"),
                     "--out", str(self.d / "lin.json")])
        self.assertEqual((self.d / "lin.json").read_bytes(), before)

    def test_cli_build_and_verify(self):
        rc, out = self.cli("build", "--attestation", self.d / "iso.json", "--clearance", self.d / "clr.json",
                           "--rows", self.d / "pool.jsonl", "--statements", self.d / "public.jsonl",
                           "--families", self.d / "families.json", "--ids", self.d / "train_ids.txt",
                           "--out", self.d / "cli.json")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["n_problems"], 4)
        rc, out = self.cli("verify", "--manifest", self.d / "cli.json")
        self.assertEqual((rc, json.loads(out)["ok"]), (0, True))
        # relative source paths resolve against --base
        rel = {k: [Path(p).name for p in v] for k, v in self.inputs.items()}
        cwd = os.getcwd()
        os.chdir(self.d)
        try:
            KL.build(rel, "rel.json")
        finally:
            os.chdir(cwd)
        self.assertTrue(KL.verify(self.d / "rel.json", base=self.d)["ok"])
        self.assertFalse(KL.verify(self.d / "rel.json")["ok"])

    # ---- check -------------------------------------------------------------------------------------------------
    def test_check_pass(self):
        self.build()
        s = self.sealed([{"item_id": "zz9", "family": "cf-contest:900"}, {"item_id": "zz8", "family": "cf-contest:901"}])
        rep = KL.check(self.d / "lin.json", s)
        self.assertTrue(rep["ok"])
        self.assertEqual((rep["n_sealed"], rep["n_sealed_families"], rep["n_problems"]), (2, 2, 4))
        self.assertEqual(rep["overlap"]["family"]["n_families"], 0)
        rc, out = self.cli("check", "--manifest", self.d / "lin.json", "--sealed", s, "--out", self.d / "rep.json")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads((self.d / "rep.json").read_text())["ok"], True)
        with self.assertRaisesRegex(SystemExit, "write-once"):
            KL.main(["check", "--manifest", str(self.d / "lin.json"), "--sealed", str(s), "--out", str(self.d / "rep.json")])

    def hit(self, rows):
        self.build()
        s = self.sealed(rows)
        rep = KL.check(self.d / "lin.json", s)
        rc, out = self.cli("check", "--manifest", self.d / "lin.json", "--sealed", s)
        self.assertEqual(rc, 2)
        self.assertFalse(rep["ok"])
        train = {"t1", "t2", "t3", "t4"}
        for r in rows:                      # never a sealed id or family label in the output (an id hit is, by
            if r["item_id"] not in train:   # definition, also a training id and may be printed)
                self.assertNotIn(r["item_id"], out)
                self.assertNotIn(r["item_id"], json.dumps(rep))
            self.assertNotIn(r["family"], out)
        return rep["overlap"]

    def test_check_id_hit(self):
        ov = self.hit([{"item_id": "t2", "family": "cf-contest:777"}, {"item_id": "zz9", "family": "cf-contest:778"}])
        self.assertEqual(ov["id"], {"n": 1, "training_ids": ["t2"]})
        self.assertEqual(ov["normalised_id"]["training_ids"], ["t2"])
        self.assertEqual(ov["family"]["n"], 0)

    def test_check_norm_hit(self):
        # different ids, equal after NFKC / strip / lower; and a sealed id equal to a training canon_key
        ov = self.hit([{"item_id": " T4　", "family": "cf-contest:777"}, {"item_id": "102/c", "family": "cf-contest:778"}])
        self.assertEqual(ov["id"]["n"], 0)
        self.assertEqual(ov["normalised_id"], {"n": 2, "training_ids": ["t3", "t4"]})
        self.assertEqual(ov["family"]["n"], 0)

    def test_check_family_hit(self):
        ov = self.hit([{"item_id": "zz9", "family": "cf-contest:101"}, {"item_id": "zz8", "family": "cf-contest:101"}])
        self.assertEqual((ov["id"]["n"], ov["normalised_id"]["n"]), (0, 0))
        self.assertEqual(ov["family"], {"n_families": 1, "n": 1, "training_ids": ["t2"]})

    def test_sealed_extra_keys(self):
        self.build()
        for rows, why in (([{"item_id": "zz9", "family": "f", "statement": "x"}], "other keys are refused"),
                          ([{"item_id": "zz9"}], "other keys are refused"),
                          ([], "empty"),
                          ([{"item_id": "", "family": "f"}], "non-empty")):
            with self.assertRaisesRegex(KL.LineageError, why):
                KL.check(self.d / "lin.json", self.sealed(rows))
        # a JSON array is accepted too
        (self.d / "arr.json").write_text(json.dumps([{"item_id": "zz9", "family": "cf-contest:900"}]))
        self.assertTrue(KL.check(self.d / "lin.json", self.d / "arr.json")["ok"])
        # check refuses an edited manifest
        p = self.d / "lin.json"
        m = json.loads(p.read_text())
        os.chmod(p, 0o644)
        m["problems"] = m["problems"][1:]
        p.write_text(json.dumps(m))
        with self.assertRaisesRegex(KL.LineageError, "intact"):
            KL.check(p, self.d / "arr.json")


if __name__ == "__main__":
    unittest.main()
