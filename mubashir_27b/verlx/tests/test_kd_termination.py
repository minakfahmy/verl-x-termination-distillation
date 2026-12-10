"""verlx_harness/kd/termination.py: D2 stop-point candidates, teacher ranking, verified probing, leakage guard,
provenance records (CPU, FakeVerifier: nothing is executed)."""
import unittest

_WHY = None
try:
    import torch
    from verlx_harness.kd import termination as TM
    from verlx_harness.kd.sandbox import FakeVerifier
    from tests import kd_fixtures as FX
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


class ScriptedAnswerer:
    """Answers with a token that encodes the cut position, so FakeVerifier can decide pass/fail per t."""

    def __init__(self, good_from):
        self.good_from = good_from
        self.calls = []

    def describe(self):
        return {"kind": "scripted"}

    def answer(self, prefix, seed=0):
        t = len(prefix) - 3                                           # prefix = ids[:t + 1] + [CLOSE, NL]
        self.calls.append(t)
        return [100 if t >= self.good_from else 101, FX.IM_END]


def teacher_rec(ex, q_by_pos):
    n = len(ex["ids"])
    pos = torch.arange(ex["score_from"] - 1, n - 1)
    pc = torch.tensor([q_by_pos.get(int(p), 0.001) for p in pos])
    return {"positions": pos.int(), "p_close": pc}


@unittest.skipUnless(HAVE, "torch not installed: " + str(_WHY))
class Candidates(unittest.TestCase):
    def test_spacing_bounds_and_newlines(self):
        ex = FX.rollout(1, reasoning_len=60, nl_every=5)
        c = TM.candidate_stops(ex["ids"], ex["think_start"], ex["verified_stop"], [FX.NL], min_gap=10)
        self.assertTrue(all(ex["ids"][t] == FX.NL for t in c))
        self.assertTrue(all(b - a >= 10 for a, b in zip(c, c[1:])))
        self.assertTrue(all(ex["think_start"] < t < ex["verified_stop"] - 1 for t in c))
        self.assertGreater(len(c), 3)
        with self.assertRaises(ValueError):
            TM.candidate_stops(ex["ids"], 50, 40, [FX.NL])

    def test_ranking_uses_teacher_close_probability(self):
        ex = FX.rollout(2, reasoning_len=60, nl_every=5)
        c = TM.candidate_stops(ex["ids"], ex["think_start"], ex["verified_stop"], [FX.NL], min_gap=10)
        q = {c[0]: 0.2, c[1]: 0.9, c[2]: 0.5, c[3]: 0.9}
        rk = TM.rank_candidates(c, teacher_rec(ex, q), c=3)
        self.assertEqual(rk["ranked"][:3], [c[1], c[3], c[2]])           # ties broken by earlier position
        self.assertEqual(rk["probe_order"], sorted([c[1], c[3], c[2]]))
        with self.assertRaises(ValueError):
            TM.rank_candidates([1], teacher_rec(ex, q))                 # inside the prompt: not scored


@unittest.skipUnless(HAVE, "torch not installed: " + str(_WHY))
class Selection(unittest.TestCase):
    def setUp(self):
        self.ex = FX.rollout(4, reasoning_len=80, nl_every=5)
        self.c = TM.candidate_stops(self.ex["ids"], self.ex["think_start"], self.ex["verified_stop"], [FX.NL],
                                    min_gap=10)
        self.guard = TM.LeakageGuard({self.ex["problem_id"]: ["assert solve(3) == 9 and solve(4) == 16 and ok"]}, n=5)
        self.ver = FakeVerifier({self.ex["problem_id"]: "t100"})
        self.kw = dict(newline_ids=[FX.NL], close_ids=[FX.CLOSE, FX.NL], end_ids=[FX.IM_END], c=3, min_gap=10)

    def select(self, q, good_from, **kw):
        ans = ScriptedAnswerer(good_from)
        d2, rec = TM.select_stop(self.ex, teacher_rec(self.ex, q), "sha-teacher", ans, self.ver, self.guard, FX.decode,
                                 **dict(self.kw, **kw))
        return d2, rec, ans

    def test_earliest_passing_probe_becomes_t_star(self):
        c = self.c
        q = {c[1]: 0.9, c[3]: 0.8, c[5]: 0.7}
        d2, rec, ans = self.select(q, good_from=c[3])
        self.assertEqual(ans.calls, [c[1], c[3]])                          # increasing order, stop at first pass
        self.assertEqual(rec.t_star, c[3])
        self.assertEqual(rec.premature, [c[1]])
        self.assertFalse(rec.unshortened)
        self.assertEqual(d2["ids"][:c[3] + 1], self.ex["ids"][:c[3] + 1])  # only a shortening of the reasoning
        self.assertEqual(d2["ids"][c[3] + 1:c[3] + 3], [FX.CLOSE, FX.NL])
        self.assertEqual(d2["ids"][-1], FX.IM_END)
        self.assertEqual(rec.tokens_saved, len(self.ex["ids"]) - len(d2["ids"]))
        self.assertGreater(rec.tokens_saved, 0)
        self.assertEqual(d2["score_from"], self.ex["score_from"])
        self.assertEqual(d2["close_pos"], c[3] + 1)
        self.assertEqual(len(rec.record_sha256), 64)

    def test_no_pass_keeps_d1_example(self):
        q = {self.c[1]: 0.9, self.c[2]: 0.8, self.c[3]: 0.7}
        d2, rec, _ = self.select(q, good_from=10 ** 6)
        self.assertTrue(rec.unshortened)
        self.assertIsNone(rec.t_star)
        self.assertEqual(d2["ids"], self.ex["ids"])
        self.assertEqual(sorted(rec.premature), sorted(rec.probe_order))

    def test_probe_all_finds_grid_earliest(self):
        c = self.c
        q = {t: 0.5 for t in c}
        q[c[-1]] = 0.9
        _, rec, ans = self.select(q, good_from=c[2], probe_all=True)
        self.assertEqual(len(ans.calls), len(c))
        self.assertEqual(rec.t_star, c[2])
        self.assertEqual(rec.premature, [c[0], c[1]])

    def test_d2_hard_fallback_without_teacher(self):
        """Fallback (a): no teacher scores; every candidate is probed; t* = verification-only earliest stop."""
        c = self.c
        ans = ScriptedAnswerer(good_from=c[2])
        d2, rec = TM.select_stop(self.ex, None, "no-teacher", ans, self.ver, self.guard, FX.decode,
                                 **dict(self.kw, probe_all=True))
        self.assertEqual(rec.t_star, c[2])
        self.assertEqual(len(ans.calls), len(c))
        self.assertTrue(all(v is None for v in rec.q_T.values()))
        with self.assertRaises(ValueError):
            TM.select_stop(self.ex, None, "x", ans, self.ver, self.guard, FX.decode, **self.kw)

    def test_record_is_stable_and_complete(self):
        q = {self.c[1]: 0.9}
        _, r1, _ = self.select(q, good_from=self.c[1])
        _, r2, _ = self.select(q, good_from=self.c[1])
        self.assertEqual(r1.record_sha256, r2.record_sha256)
        p = r1.probes[0]
        for k in ("t", "q_T", "answer_sha256", "verdict", "passed", "evidence_sha256", "tests_sha256"):
            self.assertIn(k, p)
        self.assertEqual(r1.teacher_scores_sha256, "sha-teacher")

    def test_leakage_guard_refuses_hidden_material(self):
        g = TM.LeakageGuard({"p": ["assert solve(3) == 9 and solve(4) == 16"]}, n=5)
        g.check("p", "solve the problem in python", "prompt")
        with self.assertRaises(TM.LeakageError):
            g.check("p", "here: assert solve(3) == 9 and solve(4) == 16", "prompt")
        with self.assertRaises(TM.LeakageError):
            g.check("p", "note solve ( 3 ) == 9 and solve", "reasoning")       # 5-gram overlap
        leaky = dict(self.ex)
        self.guard = TM.LeakageGuard({self.ex["problem_id"]: [FX.decode(self.ex["ids"][2:30])]}, n=13)
        with self.assertRaises(TM.LeakageError):
            TM.select_stop(leaky, teacher_rec(self.ex, {}), "x", ScriptedAnswerer(0), self.ver, self.guard,
                           FX.decode, **self.kw)

    def test_summary_statistics(self):
        c = self.c
        recs = [self.select({c[1]: 0.9, c[3]: 0.8}, good_from=c[3])[1], self.select({c[1]: 0.9}, good_from=10 ** 6)[1]]
        s = TM.summarise(recs)
        self.assertEqual((s["examples"], s["shortened"]), (2, 1))
        # top-3 probing always probes 3 candidates: record 1 probes c0, c1 (fail) then c3 (pass); record 2 fails 3
        self.assertEqual(s["probes"], 6)
        self.assertAlmostEqual(s["failed_selected_continuations_rate"], 5 / 6)
        self.assertEqual(s["failed_selected_continuations"], 5)
        # D6 (independent review R1 R2): the old key stays as a deprecated alias with the same value; readers accept either
        self.assertEqual(s["teacher_false_closure_rate"], s["failed_selected_continuations_rate"])
        self.assertEqual(TM.DEPRECATED_ALIASES, {"teacher_false_closure_rate": "failed_selected_continuations_rate"})
        old = {k: v for k, v in s.items() if k != "failed_selected_continuations_rate"}
        self.assertAlmostEqual(TM.failed_selected_continuations_rate(old), 5 / 6)
        self.assertAlmostEqual(TM.failed_selected_continuations_rate(s), 5 / 6)


    def test_batched_probing_gives_the_same_t_star(self):
        """plan -> answer every probe -> grade all -> resolve == sequential probing (earliest pass)."""
        c = self.c
        q = {c[1]: 0.9, c[3]: 0.8, c[5]: 0.7}
        _, seq_rec, _ = self.select(q, good_from=c[3])
        rec, probes = TM.plan_probes(self.ex, teacher_rec(self.ex, q), "sha-teacher", self.guard, FX.decode,
                                     newline_ids=[FX.NL], close_ids=[FX.CLOSE, FX.NL], c=3, min_gap=10)
        ans = ScriptedAnswerer(good_from=c[3])
        answers = {t: ans.answer(p) for t, p in probes}
        verdicts = {t: self.ver.verify(self.ex["problem_id"], FX.decode(a)) for t, a in answers.items()}
        d2, rec = TM.resolve_stop(self.ex, rec, answers, verdicts, self.guard, FX.decode, close_ids=[FX.CLOSE, FX.NL],
                                  end_ids=[FX.IM_END], sequential=False)
        self.assertEqual(rec.t_star, seq_rec.t_star)
        self.assertEqual(rec.premature, seq_rec.premature)
        self.assertEqual(len(rec.probes), 3)                                 # batched: every probe recorded
        with self.assertRaises(ValueError):
            TM.resolve_stop(self.ex, rec, {}, {}, self.guard, FX.decode, close_ids=[FX.CLOSE, FX.NL],
                            end_ids=[FX.IM_END], sequential=False)


try:
    from transformers import Qwen3_5ForCausalLM  # noqa: F401
    HAVE_Q35 = HAVE
except Exception:  # noqa: BLE001
    HAVE_Q35 = False


@unittest.skipUnless(HAVE_Q35, "transformers with qwen3_5 not installed")
class Answerer(unittest.TestCase):
    def test_hf_answerer_frozen_and_deterministic(self):
        m = FX.tiny_student()
        with self.assertRaises(RuntimeError):
            TM.HFAnswerer(m, 5, [FX.IM_END])                               # trainable -> refused
        for p in m.parameters():
            p.requires_grad_(False)
        a = TM.HFAnswerer(m, 6, [FX.IM_END])
        pre = FX.rollout(1)["ids"][:30] + [FX.CLOSE, FX.NL]
        self.assertEqual(a.answer(pre), a.answer(pre))
        s = TM.HFAnswerer(m, 6, [FX.IM_END], temperature=0.8, top_p=0.95)
        self.assertEqual(s.answer(pre, seed=3), s.answer(pre, seed=3))
        self.assertLessEqual(len(a.answer(pre)), 6)


if __name__ == "__main__":
    unittest.main()
