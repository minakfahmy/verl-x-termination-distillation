"""verlx_harness/kd/scorestore.py: resumable, hash-checked teacher score storage (CPU, synthetic teacher)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

_WHY = None
try:
    import torch
    from transformers import Qwen4ExpTextConfig  # noqa: F401
    from verlx_harness.kd import scorestore as S, teacher as T
    from tests import kd_fixtures as FX
    from tests.test_kd_teacher import seqs
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


@unittest.skipUnless(HAVE, "transformers with qwen4_exp not installed: " + str(_WHY))
class Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root, _, _ = FX.teacher_ckpt()
        cls.teacher = T.StreamedTeacher(root, dtype=torch.float32)
        cls.seqs = seqs(3, lens=(37, 50, 23)) + seqs(2, lens=(30, 41), seed=9)
        for j, s in enumerate(cls.seqs):
            s["id"] = f"q{j}"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="kd-store-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def manifest(self, **extra):
        return S.run_manifest(self.teacher, self.seqs, k=8, close_id=FX.CLOSE, code_commit="test", extra=extra)

    def test_ledger_records_micro_batch_context(self):
        # independent review b2cd9e5d S8: batch-mates change stored scores at the rounding level; the ledger says who they were
        st = S.ScoreStore(self.dir / "ctx", self.manifest())
        S.run_scoring(self.teacher, self.seqs, st, FX.CLOSE, super_batch_tokens=90, micro_batch_tokens=64,
                      log=lambda *_: None)
        rows = [json.loads(x) for x in (self.dir / "ctx" / "done.jsonl").read_text().splitlines() if x.strip()]
        self.assertEqual(len(rows), len(self.seqs))
        for r in rows:
            c = r["batch_context"]
            self.assertEqual(set(c) >= {"micro_batch", "row", "padded_len", "mates", "super_batch", "dtype"}, True)
            self.assertNotIn(r["id"], c["mates"])
            self.assertGreaterEqual(c["padded_len"], r["positions"])
        self.assertEqual(sorted(r["id"] for r in rows), sorted(s["id"] for s in self.seqs))

    def test_full_run_then_resume_is_noop(self):
        st = S.ScoreStore(self.dir, self.manifest())
        s1 = S.run_scoring(self.teacher, self.seqs, st, FX.CLOSE, super_batch_tokens=90, log=lambda *_: None)
        self.assertEqual(s1["scored"], 5)
        self.assertGreater(len(s1["passes"]), 1)                      # several layer-streamed passes
        st2 = S.ScoreStore(self.dir, self.manifest())
        s2 = S.run_scoring(self.teacher, self.seqs, st2, FX.CLOSE, log=lambda *_: None)
        self.assertEqual((s2["scored"], s2["skipped_done"]), (0, 5))
        for s in self.seqs:
            rec = st2.get(s["id"], s["ids"])
            self.assertEqual(rec["positions"].numel(), len(s["ids"]) - s["score_from"])

    def test_crash_recovery_torn_ledger_missing_and_corrupt_files(self):
        st = S.ScoreStore(self.dir, self.manifest())
        S.run_scoring(self.teacher, self.seqs, st, FX.CLOSE, log=lambda *_: None)
        with open(self.dir / "done.jsonl", "a") as f:
            f.write('{"id": "q9", "inp')                               # torn last line
        (self.dir / "seq" / "q1.safetensors").unlink()                  # lost file
        p = self.dir / "seq" / "q3.safetensors"
        b = bytearray(p.read_bytes())
        b[-1] ^= 0xFF
        p.write_bytes(bytes(b))                                         # corrupt file
        st2 = S.ScoreStore(self.dir, self.manifest())
        self.assertEqual(sorted(s["id"] for s in st2.pending(self.seqs)), ["q1", "q3"])
        with self.assertRaises(S.StoreError):
            st2.get("q3")
        s2 = S.run_scoring(self.teacher, self.seqs, st2, FX.CLOSE, log=lambda *_: None)
        self.assertEqual(s2["scored"], 2)
        self.assertEqual(S.ScoreStore(self.dir, self.manifest()).pending(self.seqs), [])

    def test_changed_input_rescored_and_mismatched_manifest_refused(self):
        st = S.ScoreStore(self.dir, self.manifest())
        S.run_scoring(self.teacher, self.seqs, st, FX.CLOSE, log=lambda *_: None)
        changed = [dict(s) for s in self.seqs]
        changed[0]["ids"] = changed[0]["ids"][:-1] + [7]
        self.assertEqual([s["id"] for s in st.pending(changed)], ["q0"])
        with self.assertRaises(S.StoreError):
            st.get("q0", changed[0]["ids"])
        with self.assertRaisesRegex(S.StoreError, "resume refused"):
            S.ScoreStore(self.dir, self.manifest(k_note="different run"))

    def test_deterministic_files(self):
        d2 = Path(tempfile.mkdtemp(prefix="kd-store2-"))
        self.addCleanup(shutil.rmtree, d2, True)
        a, b = S.ScoreStore(self.dir, self.manifest()), S.ScoreStore(d2, self.manifest())
        S.run_scoring(self.teacher, self.seqs, a, FX.CLOSE, log=lambda *_: None)
        S.run_scoring(self.teacher, self.seqs, b, FX.CLOSE, super_batch_tokens=60, micro_batch_tokens=64,
                      log=lambda *_: None)
        for s in self.seqs:
            x, y = a.get(s["id"]), b.get(s["id"])
            self.assertTrue(torch.equal(x["topk_ids"], y["topk_ids"]))
            self.assertLess(float((x["topk_logp"] - y["topk_logp"]).abs().max()), 2e-5)
        run1 = [json.loads(l)["content_sha256"] for l in (self.dir / "done.jsonl").read_text().splitlines()]
        d3 = Path(tempfile.mkdtemp(prefix="kd-store3-"))
        self.addCleanup(shutil.rmtree, d3, True)
        c = S.ScoreStore(d3, self.manifest())
        S.run_scoring(self.teacher, self.seqs, c, FX.CLOSE, log=lambda *_: None)
        run3 = [json.loads(l)["content_sha256"] for l in (d3 / "done.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(run1), sorted(run3))                   # same settings -> identical content

    def test_disk_space_and_bad_ids(self):
        st = S.ScoreStore(self.dir, self.manifest(), min_free_bytes=1 << 62)
        with self.assertRaisesRegex(S.StoreError, "disk space"):
            S.run_scoring(self.teacher, self.seqs, st, FX.CLOSE, log=lambda *_: None)
        st = S.ScoreStore(self.dir, self.manifest())
        bad = dict(self.seqs[0], id="../escape")
        rec = self.teacher.score([bad], close_id=FX.CLOSE, k=8)[0]
        with self.assertRaises(S.StoreError):
            st.put(bad, rec)

    def test_second_process_writer_refused(self):
        """Review 9e1c3a35 N5: the canonical store lock excludes any other process, from any entry point."""
        import subprocess
        import sys
        S.ScoreStore(self.dir, self.manifest())                         # this process holds the writer lock
        code = ("import json,sys; sys.path.insert(0, %r); from verlx_harness.kd import scorestore as S\n"
                "m = json.loads(open(%r).read())\n"
                "try:\n    S.ScoreStore(%r, m)\nexcept S.StoreError:\n    sys.exit(7)\nsys.exit(0)\n"
                % (str(Path(__file__).resolve().parents[1]), str(self.dir / "manifest.json"), str(self.dir)))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 7, r.stderr[-500:])
        S.ScoreStore.open_existing(self.dir)                           # readers never block

    def test_store_lock_is_a_write_invariant(self):
        """Review f0dc1188 R5: readers cannot write; the lock lasts until the LAST writer handle closes."""
        rec = self.teacher.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]
        a = S.ScoreStore(self.dir, self.manifest())
        b = S.ScoreStore(self.dir, self.manifest())
        r = S.ScoreStore.open_existing(self.dir)
        with self.assertRaises(S.StoreError):
            r.put(self.seqs[0], rec)
        a.close()
        b.put(self.seqs[0], rec)                                       # still locked and writable through b
        with self.assertRaises(S.StoreError):
            a.put(self.seqs[0], rec)                                   # a closed handle cannot write
        b.close()

    def test_wrong_position_count_refused(self):
        st = S.ScoreStore(self.dir, self.manifest())
        rec = self.teacher.score(self.seqs[:1], close_id=FX.CLOSE, k=8)[0]
        with self.assertRaises(S.StoreError):
            st.put(dict(self.seqs[0], score_from=self.seqs[0]["score_from"] + 1), rec)


if __name__ == "__main__":
    unittest.main()
