"""CPU tests for the simplified termination-aware KD re-implementation. Run: python -m unittest discover -s examples/termination_kd_demo"""
import unittest

import torch
import torch.nn.functional as F

import termination_kd as K

# <think> a b \n c d \n e f \n g h \n </think> 9 9
TRACE = [K.THINK, 4, 5, K.NEWLINE, 6, 7, K.NEWLINE, 8, 9, K.NEWLINE, 10, 11, K.NEWLINE, K.CLOSE, 15, 15]
NATURAL = TRACE.index(K.CLOSE)


class Loss(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.s = torch.randn(2, 5, K.VOCAB, generator=g)
        self.t = torch.randn(2, 5, K.VOCAB, generator=g)
        self.y = torch.randint(0, K.VOCAB, (2, 5), generator=g)
        self.m = torch.ones(2, 5)

    def test_lam_one_is_cross_entropy(self):
        ce = F.cross_entropy(self.s.reshape(-1, K.VOCAB), self.y.reshape(-1))
        self.assertAlmostEqual(float(K.kd_loss(self.s, self.t, self.y, self.m, lam=1.0)), float(ce), places=5)

    def test_kl_term_is_zero_when_student_equals_teacher_and_positive_otherwise(self):
        pure_kl_same = K.kd_loss(self.s, self.s, self.y, self.m, lam=0.0)
        self.assertAlmostEqual(float(pure_kl_same), 0.0, places=6)
        self.assertGreater(float(K.kd_loss(self.s, self.t, self.y, self.m, lam=0.0)), 0.0)

    def test_mask_excludes_positions(self):
        m = self.m.clone(); m[:, 3:] = 0
        a = K.kd_loss(self.s, self.t, self.y, m)
        s2 = self.s.clone(); s2[:, 3:] += 100.0            # masked positions cannot change the loss
        self.assertAlmostEqual(float(a), float(K.kd_loss(s2, self.t, self.y, m)), places=5)

    def test_bad_lambda_refused(self):
        with self.assertRaises(ValueError):
            K.kd_loss(self.s, self.t, self.y, self.m, lam=1.5)


class StopSelection(unittest.TestCase):
    def test_candidates_are_line_ends_inside_the_reasoning(self):
        self.assertEqual(K.stop_candidates(TRACE, 0, NATURAL), [3, 6, 9, 12])

    def test_earliest_passing_probe_is_chosen_and_failures_are_logged(self):
        teacher = K.TinyLM(seed=3)
        choice = K.choose_stop(TRACE, 0, NATURAL, teacher, verify_after=lambda t: t >= 6, top_c=4)
        self.assertEqual(choice.probed, [3, 6, 9, 12])
        self.assertEqual(choice.t_star, 6)
        self.assertEqual(choice.failed, [3])

    def test_only_top_c_by_teacher_are_probed(self):
        teacher = K.TinyLM(seed=3)
        q = K.teacher_close_prob(teacher, TRACE, [3, 6, 9, 12])
        best = max(q, key=q.get)
        choice = K.choose_stop(TRACE, 0, NATURAL, teacher, verify_after=lambda t: True, top_c=1)
        self.assertEqual(choice.probed, [best])
        self.assertEqual(choice.t_star, best)

    def test_no_pass_keeps_the_example_unshortened(self):
        choice = K.choose_stop(TRACE, 0, NATURAL, K.TinyLM(seed=3), verify_after=lambda t: False)
        self.assertIsNone(choice.t_star)
        self.assertEqual(len(choice.failed), len(choice.probed))

    def test_shorten_keeps_closure_and_answer(self):
        short = K.shorten(TRACE, 6, NATURAL)
        self.assertEqual(short, [K.THINK, 4, 5, K.NEWLINE, 6, 7, K.NEWLINE, K.CLOSE, 15, 15])
        with self.assertRaises(ValueError):
            K.shorten(TRACE, NATURAL, NATURAL)


class Training(unittest.TestCase):
    def test_kd_on_shortened_trace_teaches_an_earlier_stop_than_sft_on_the_full_trace(self):
        short = K.shorten(TRACE, 6, NATURAL)
        # a teacher that has learned to stop at the first verified line end
        teacher = K.TinyLM(seed=7)
        K.train_steps(teacher, None, [short], [0], lam=1.0, steps=150)

        sft = K.TinyLM(seed=11)
        sft_losses = K.train_steps(sft, None, [TRACE], [0], lam=1.0, steps=80)
        d2 = K.TinyLM(seed=11)
        d2_losses = K.train_steps(d2, teacher, [short], [0], lam=0.5, steps=80)
        self.assertLess(sft_losses[-1], sft_losses[0])
        self.assertLess(d2_losses[-1], d2_losses[0])

        p_sft = K.teacher_close_prob(sft, TRACE, [6])[6]       # same prefix for both students
        p_d2 = K.teacher_close_prob(d2, TRACE, [6])[6]
        self.assertGreater(p_d2, 0.5)
        self.assertLess(p_sft, 0.1)

    def test_training_is_deterministic(self):
        a = K.train_steps(K.TinyLM(seed=2), None, [TRACE], [0], lam=1.0, steps=5)
        b = K.train_steps(K.TinyLM(seed=2), None, [TRACE], [0], lam=1.0, steps=5)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
