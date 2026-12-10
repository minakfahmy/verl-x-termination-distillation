"""Phase 5.6 teacher-signal checks beyond teacher.validate_scores: positions contiguity vs score_from (on read, in
scorestore.get and signals preflight), p_close vs the k-th top-k probability, target_logp vs p_close at a </think>
target, and </think> presence in real pilot rows (signals.record_consistency). MOCK stores only."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

_WHY = None
try:
    import torch
    from safetensors.torch import load_file, save_file
    from verlx_harness.kd import signals as SG, scorestore as S
    from verlx_harness.kd.ckpt import sha256_file
    from tests import kd_fixtures as FX
    from transformers import Qwen3_5ForCausalLM  # noqa: F401
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


@unittest.skipUnless(HAVE, "torch / safetensors not installed: " + str(_WHY))
class Checks(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-sigchk-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.rows = [dict(FX.rollout(i, reasoning_len=12), example_id=f"f{i}", problem_id=f"p{i}") for i in range(3)]
        self.st = SG.mock_store(self.d / "p1", [(e["example_id"], e["ids"], e["score_from"]) for e in self.rows],
                                k=16, close_id=FX.CLOSE, vocab=FX.VOCAB)

    def rec(self, i=0):
        e = self.rows[i]
        return self.st.get(e["example_id"], e["ids"]), e

    def forge(self, key, mutate, meta=None):
        p = Path(self.st.root) / "seq" / f"{key}.safetensors"
        rec = load_file(str(p))
        mutate(rec)
        save_file({k: rec[k].contiguous() for k in S.KEYS}, str(p), metadata=meta or {"id": key})
        led = Path(self.st.root) / "done.jsonl"
        lines = [json.loads(x) for x in led.read_text().splitlines()]
        for e in lines:
            if e["id"] == key:
                e["file_sha256"] = sha256_file(p)
        led.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in lines))
        return S.ScoreStore.open_existing(self.st.root)

    def test_valid_records_are_consistent(self):
        for i in range(3):
            r, e = self.rec(i)
            self.assertEqual(SG.record_consistency(r, e["ids"], e["score_from"], FX.CLOSE, require_close=True), [])

    def test_positions_must_match_score_from(self):
        r, e = self.rec()
        self.assertTrue(SG.record_consistency(r, e["ids"], e["score_from"] + 1, FX.CLOSE))
        shifted = dict(r, positions=r["positions"] + 1)
        self.assertTrue(SG.record_consistency(shifted, e["ids"], e["score_from"], FX.CLOSE))
        self.assertTrue(SG.record_consistency(dict(r, positions=r["positions"].float()), e["ids"], e["score_from"],
                                              FX.CLOSE))

    def test_p_close_bucket_and_target_consistency(self):
        r, e = self.rec()
        out = ~(r["topk_ids"].long() == FX.CLOSE).any(-1)
        self.assertTrue(out.any())
        bad = dict(r, p_close=torch.where(out, r["topk_logp"][:, -1].exp() * 1.5 + 1e-3, r["p_close"]))
        self.assertTrue(any("k-th" in x for x in SG.record_consistency(bad, e["ids"], e["score_from"], FX.CLOSE)))
        tgt = torch.tensor(e["ids"][e["score_from"]:])
        at = tgt == FX.CLOSE
        self.assertEqual(int(at.sum()), 1)
        t2 = r["target_logp"].clone()
        t2[at] = t2[at] - 0.5
        self.assertTrue(any("target_logp" in x for x in SG.record_consistency(dict(r, target_logp=t2), e["ids"],
                                                                                e["score_from"], FX.CLOSE)))

    def test_close_token_presence_is_required_for_real_rows(self):
        r, e = self.rec()
        ids = [FX.NL if t == FX.CLOSE else t for t in e["ids"]]
        self.assertFalse([x for x in SG.record_consistency(r, ids, e["score_from"], FX.CLOSE) if "exactly one" in x])
        self.assertTrue(any("exactly one" in x for x in SG.record_consistency(r, ids, e["score_from"], FX.CLOSE,
                                                                               require_close=True)))

    def test_store_get_rechecks_positions_and_metadata(self):
        e = self.rows[1]

        def shift(r):
            r["positions"] = r["positions"] + 1
        st = self.forge("f1", shift, meta={"id": "f1", "score_from": str(e["score_from"])})
        with self.assertRaisesRegex(S.StoreError, "do not end at|score_from"):
            st.get("f1", e["ids"])

        def gap(r):
            p = r["positions"].clone()
            p[-1] = p[-1] + 5
            r["positions"] = p
        st = self.forge("f1", gap)
        with self.assertRaisesRegex(S.StoreError, "contiguous"):
            st.get("f1")
        self.setUp()
        st = self.forge("f2", lambda r: None, meta={"id": "f0"})
        with self.assertRaisesRegex(S.StoreError, "carries the id"):
            st.get("f2", self.rows[2]["ids"])

    def test_preflight_reports_inconsistent_records(self):
        def pc(r):
            out = ~(r["topk_ids"].long() == FX.CLOSE).any(-1)
            r["p_close"] = torch.where(out, r["topk_logp"][:, -1].exp() * 1.5 + 1e-3, r["p_close"])
        st = self.forge("f0", pc)
        with self.assertRaisesRegex(SG.SignalError, "f0 .*k-th"):
            SG.build_manifest([st], self.rows, [], [])


if __name__ == "__main__":
    unittest.main()
