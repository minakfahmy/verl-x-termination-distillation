import unittest

from ultron_eval import stats


class TestStats(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = stats.wilson(7, 10)
        self.assertAlmostEqual(lo, 0.3968, places=4)
        self.assertAlmostEqual(hi, 0.8922, places=4)
        self.assertEqual(stats.wilson(0, 10)[0], 0.0)
        self.assertAlmostEqual(stats.wilson(0, 10)[1], 0.2775, places=4)
        self.assertAlmostEqual(stats.wilson(10, 10)[0], 0.7225, places=4)
        self.assertIsNone(stats.wilson(0, 0))

    def test_wilson_contains_point_estimate_and_shrinks_with_n(self):
        for k, n in [(1, 3), (30, 100), (299, 300)]:
            lo, hi = stats.wilson(k, n)
            self.assertLessEqual(lo, k / n)
            self.assertGreaterEqual(hi, k / n)
        w = lambda n: (lambda c: c[1] - c[0])(stats.wilson(int(0.6 * n), n))
        self.assertGreater(w(50), w(300))
        self.assertAlmostEqual(w(300) / 2, 0.055, places=2)   # plan: n=300, p=0.6 -> +-5.5 pp

    def test_bootstrap_is_reproducible_and_keeps_macro_weighting(self):
        strata = [[1, 1, 1, 0], [0] * 10 + [1] * 10]
        a = stats.stratified_bootstrap(strata, stats.macro_mean, b=500, seed=5)
        b = stats.stratified_bootstrap(strata, stats.macro_mean, b=500, seed=5)
        self.assertEqual(a, b)
        self.assertEqual(stats.macro_mean(strata), 0.625)   # not the pooled 13/24
        self.assertLess(a[0], 0.625)
        self.assertGreater(a[1], 0.625)
        self.assertIsNone(stats.stratified_bootstrap([[1], []], stats.macro_mean, b=10))
        self.assertEqual(stats.stratified_bootstrap([[1, 1]], stats.macro_mean, b=50), [1, 1])

    def test_mcnemar_exact(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(stats.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(stats.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertEqual(stats.mcnemar_exact(2, 8), stats.mcnemar_exact(8, 2))

    def test_holm(self):
        self.assertEqual(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(stats.holm([0.5]), [0.5])
        self.assertEqual(stats.holm([0.9, 0.8]), [1.0, 1.0])
        self.assertEqual(stats.holm([0.2, 0.3]), [0.4, 0.4])

    def test_paired_bootstrap_delta(self):
        a, b = [0, 1, 0, 1] * 10, [1, 1, 0, 1] * 10
        lo, hi = stats.paired_bootstrap_delta(a, b, b=500, seed=1)
        self.assertLessEqual(lo, 0.25)
        self.assertGreaterEqual(hi, 0.25)
        self.assertEqual(stats.paired_bootstrap_delta(a, a, b=100), [0, 0])
        self.assertIsNone(stats.paired_bootstrap_delta([1], [1, 0]))


if __name__ == "__main__":
    unittest.main()
