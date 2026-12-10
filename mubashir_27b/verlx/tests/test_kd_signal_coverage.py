"""Phase 5.3 teacher-signal coverage (verlx_harness/kd/signals.py): every fit, D2, dev and sentinel row of the pilot
has exactly one compatible, valid signal bound to the exact dataset, checked before any GPU is allocated; mock
signals are labelled and refused by a real preflight; scoring statistics are checked against what the backend and
the stored k can provide. CPU only; every store holds MOCK signals from a tiny random model."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

_WHY = None
try:
    import torch
    from safetensors.torch import save_file
    from verlx_harness.kd import signals as SG, scorestore as S
    from verlx_harness.kd.ckpt import sha256_file
    from tests import kd_fixtures as FX
    from transformers import Qwen3_5ForCausalLM  # noqa: F401 - the fixture model (independent review 6dac8a15 L19: skip, not error)
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


def rows(prefix, n, start):
    return [dict(FX.rollout(start + i, reasoning_len=12), example_id=f"{prefix}{i}", problem_id=f"{prefix}p{i}")
            for i in range(n)]


@unittest.skipUnless(HAVE, "torch / safetensors not installed: " + str(_WHY))
class Coverage(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="kd-sigcov-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.fit, self.dev, self.sent = rows("f", 4, 0), rows("v", 2, 40), rows("s", 2, 60)
        self.d2 = [dict(self.fit[0], ids=self.fit[0]["ids"][:-3] + [FX.CLOSE, FX.NL, FX.IM_END],
                        stop_kind="teacher_ranked")] + [dict(e, stop_kind="natural") for e in self.fit[1:]]
        p1 = [(e["example_id"], e["ids"], e["score_from"]) for e in self.fit + self.dev + self.sent]
        p2 = [(self.d2[0]["example_id"] + "-d2", self.d2[0]["ids"], self.d2[0]["score_from"])]
        self.st = [SG.mock_store(self.d / "p1", p1, k=16, close_id=FX.CLOSE, vocab=FX.VOCAB),
                   SG.mock_store(self.d / "p2", p2, k=16, close_id=FX.CLOSE, vocab=FX.VOCAB)]
        self.bind = {"split_manifest_self_digest": "SPLIT"}
        self.man = SG.build_manifest(self.st, self.fit, self.dev, self.sent, d2=self.d2, dataset_binding=self.bind)

    def pre(self, man=None, stores=None, real=False, **kw):
        return SG.preflight(man or self.man, stores or self.st, kw.pop("fit", self.fit), kw.pop("dev", self.dev),
                            kw.pop("sent", self.sent), kw.pop("d2", self.d2), real=real, dataset_binding=self.bind,
                            statistic=kw.pop("statistic", "target_nll"), **kw)

    def reopen(self):
        return [S.ScoreStore.open_existing(s.root) for s in self.st]

    def test_complete_coverage_passes_and_is_labelled_mock(self):
        r = self.pre()
        self.assertEqual(r["coverage"], {"fit": 4, "fit-d2": 4, "dev": 2, "sentinel": 2})
        self.assertEqual(self.man["label"], "MOCK")
        self.assertIn("NOT teacher outputs", self.man["mock_label"])
        self.assertTrue(all(json.loads((Path(s.root) / "manifest.json").read_text())["mock_teacher"] for s in self.st))

    def test_missing_dev_and_sentinel_signals_fail_before_training(self):
        led = Path(self.st[0].root) / "done.jsonl"
        keep = [x for x in led.read_text().splitlines() if json.loads(x)["id"] not in ("v1", "s0")]
        led.write_text("\n".join(keep) + "\n")
        with self.assertRaises(SG.SignalError) as c:
            self.pre(stores=self.reopen())
        msg = " ".join(c.exception.problems)
        self.assertIn("v1 (dev): no teacher signal", msg)
        self.assertIn("s0 (sentinel): no teacher signal", msg)
        with self.assertRaises(SG.SignalError):              # and the manifest cannot be (re)built over the hole
            SG.build_manifest(self.reopen(), self.fit, self.dev, self.sent, d2=self.d2)

    def test_duplicate_signals_are_refused(self):
        led = Path(self.st[0].root) / "done.jsonl"
        first = led.read_text().splitlines()[0]
        led.write_text(led.read_text() + first + "\n")       # a second ledger line for the same key
        with self.assertRaisesRegex(SG.SignalError, "superseded ledger line"):   # independent review R1 L1: bound, not silent
            self.pre(stores=self.reopen())
        p3 = SG.mock_store(self.d / "p3", [("v0", self.dev[0]["ids"], self.dev[0]["score_from"])], k=16,
                           close_id=FX.CLOSE, vocab=FX.VOCAB)
        with self.assertRaisesRegex(SG.SignalError, "ambiguous source"):
            SG.build_manifest(self.st[:1] + [p3], self.fit, self.dev, self.sent)
        with self.assertRaisesRegex(SG.SignalError, "required twice"):
            SG.build_manifest(self.st, self.fit + self.fit[:1], self.dev, self.sent)

    def test_wrong_tokens_length_and_bounds_are_refused(self):
        other = [dict(self.dev[0], ids=self.dev[0]["ids"][:-1] + [FX.EOS])] + self.dev[1:]
        with self.assertRaisesRegex(SG.SignalError, "another token sequence"):
            self.pre(dev=other)
        with self.assertRaisesRegex(SG.SignalError, "sequence length"):
            self.pre(max_tokens=20)
        bad = [dict(self.sent[0], score_from=len(self.sent[0]["ids"]))] + self.sent[1:]
        with self.assertRaisesRegex(SG.SignalError, "score_from"):
            self.pre(sent=bad)

    def _forge(self, key, mutate):
        """Replace one stored record by a mutated one whose ledger hashes match (bypasses put's validation)."""
        st = self.st[0]
        p = Path(st.root) / "seq" / f"{key}.safetensors"
        from safetensors.torch import load_file
        rec = load_file(str(p))
        mutate(rec)
        save_file({k: rec[k].contiguous() for k in S.KEYS}, str(p), metadata={"id": key})
        led = Path(st.root) / "done.jsonl"
        lines = [json.loads(x) for x in led.read_text().splitlines()]
        for e in lines:
            if e["id"] == key:
                e["file_sha256"] = sha256_file(p)
        led.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in lines))

    def test_non_finite_and_unnormalised_scores_are_refused(self):
        def nan(r):
            r["topk_logp"][0, 0] = float("nan")
        self._forge("s1", nan)
        with self.assertRaisesRegex(SG.SignalError, "s1 .*non-finite"):
            self.pre(stores=self.reopen())
        self.setUp()

        def mass(r):
            r["topk_mass"][:] = r["topk_mass"] * 0.5
        self._forge("f2", mass)
        with self.assertRaisesRegex(SG.SignalError, "f2 .*top-k mass differs"):
            self.pre(stores=self.reopen())

    def test_manifest_binding_is_exact(self):
        edited = dict(self.man, coverage={"fit": 99})
        with self.assertRaisesRegex(SG.SignalError, "self_digest"):
            self.pre(man=edited)
        with self.assertRaisesRegex(SG.SignalError, "another dataset"):
            SG.preflight(self.man, self.st, self.fit, self.dev, self.sent, self.d2, real=False,
                         dataset_binding={"split_manifest_self_digest": "OTHER"}, statistic="target_nll")
        with self.assertRaisesRegex(SG.SignalError, "another dataset"):
            self.pre(sent=self.sent[:1])
        with self.assertRaisesRegex(SG.SignalError, "stores differ"):
            self.pre(stores=self.st[:1])

    def test_a_real_preflight_refuses_mock_signals(self):
        with self.assertRaises(SG.SignalError) as c:
            self.pre(real=True, student_tokenizer_sha256="t", expect={"revision": "r"})
        msg = " ".join(c.exception.problems)
        for want in ("mock", "not allowed for training", "labelled MOCK", "revision", "tokenizer"):
            self.assertIn(want, msg)
        with self.assertRaisesRegex(SG.SignalError, "mock or unlabelled"):
            SG.check_arm_coverage(self.man, self.st, "D1", self.fit, self.dev, self.sent, real=True)

    def test_arm_coverage_checks_each_process_subset(self):
        self.assertEqual(SG.check_arm_coverage(self.man, self.st, "D2", self.d2, self.dev, self.sent,
                                               real=False)["signals"], 8)
        self.assertEqual(SG.arm_required("S", self.fit, self.dev, self.sent), [])
        unbound = SG.sign(dict(self.man, entries=[e for e in self.man["entries"] if e["role"] != "dev"]))
        with self.assertRaisesRegex(SG.SignalError, "not bound"):
            SG.check_arm_coverage(unbound, self.st, "D1", self.fit, self.dev, self.sent, real=False)

    def test_real_runs_need_content_hashes_and_a_recorded_backend(self):
        led = Path(self.st[0].root) / "done.jsonl"            # independent review L15: a ledger line without its content hash
        rows_ = [json.loads(x) for x in led.read_text().splitlines()]
        rows_[0].pop("content_sha256")
        led.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in rows_))
        with self.assertRaisesRegex(SG.SignalError, "no content hash"):
            SG.check_arm_coverage(self.man, self.reopen(), "D1", self.fit, self.dev, self.sent, real=True)
        with self.assertRaisesRegex(SG.SignalError, "differs from the one the manifest bound"):
            self.pre(stores=self.reopen())                     # and it no longer matches the bound entry
        m = json.loads((Path(self.st[1].root) / "manifest.json").read_text())   # independent review L12: no backend recorded
        for k in ("mock_teacher", "synthetic", "backend", "label"):
            m.pop(k, None)
        self.assertEqual(SG._provenance(type("St", (), {"manifest": m, "root": self.st[1].root})())["backend"],
                         "unknown")

    def test_scoring_statistics_are_checked_not_assumed(self):
        provs = [SG._provenance(s) for s in self.st]
        with self.assertRaisesRegex(SG.SignalError, "k >= 64"):            # the frozen statistic needs k = 64
            SG.check_statistic("topk_mass_k64", provs)
        SG.check_statistic("top20_mass", [dict(p, k=64) for p in provs])
        SG.check_statistic("topk_mass_k64", [dict(p, k=64) for p in provs])          # independent review F4: exactly 64
        for k in (63, 128):
            with self.assertRaisesRegex(SG.SignalError, "k >= 64" if k == 63 else "exactly k = 64"):
                SG.check_statistic("topk_mass_k64", [dict(p, k=k) for p in provs])
        with self.assertRaisesRegex(SG.SignalError, "full-vocabulary"):    # a hosted top-20 list is not normalised
            SG.check_statistic("top20_mass", [dict(p, backend="hosted-api", k=64) for p in provs])
        with self.assertRaisesRegex(SG.SignalError, "unknown"):
            SG.check_statistic("top100_mass", provs)
        with self.assertRaisesRegex(SG.SignalError, "k >= 64"):
            self.pre(statistic="topk_mass_k64")
        rec = self.st[0].get("f0")
        with self.assertRaisesRegex(SG.SignalError, "exactly 64"):             # never a k = 16 mass as m64
            SG.statistic_values(rec, "topk_mass_k64")
        with self.assertRaisesRegex(SG.SignalError, "k = 16"):
            SG.statistic_values(rec, "top20_mass")
        s = SG.statistic_summary(self.st, [{"key": "f0", "ids": self.fit[0]["ids"], "role": "fit"},
                                           {"key": "v0", "ids": self.dev[0]["ids"], "role": "dev"}], "target_nll")
        self.assertTrue(s["finite"] and s["median_of_example_means"] > 0)
        self.assertEqual(sorted(s["by_role"]), ["dev", "fit"])                     # independent review F5: per role, tails
        self.assertGreaterEqual(s["max_example_mean"], s["min_example_mean"])


if __name__ == "__main__":
    unittest.main()
