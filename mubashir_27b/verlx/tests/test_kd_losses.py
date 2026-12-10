"""verlx_harness/kd/losses.py: KL on stored top-k teacher scores with an exact </think> bucket (CPU)."""
import unittest

_WHY = None
try:
    import torch
    import torch.nn.functional as F
    from verlx_harness.bench import kdloss
    from verlx_harness.kd import losses as L
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)

V, CLOSE = 97, 5


def stored(zt, k):
    lp = F.log_softmax(zt.float(), -1)
    v, i = lp.topk(k, -1)
    return i, v, lp[:, CLOSE].exp()


def full_kl(zs, zt):
    lt, ls = F.log_softmax(zt, -1), F.log_softmax(zs, -1)
    return (lt.exp() * (lt - ls)).sum()


@unittest.skipUnless(HAVE, "torch not installed: " + str(_WHY))
class Buckets(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.zs, self.zt = torch.randn(12, V), torch.randn(12, V) * 3

    def test_exact_when_topk_covers_vocab(self):
        i, v, pc = stored(self.zt, V)
        self.assertAlmostEqual(float(L.kl_buckets_sum(self.zs, i, v, pc, CLOSE)), float(full_kl(self.zs, self.zt)), places=3)

    def test_bounded_by_full_kl_and_refines_topk(self):
        i, v, pc = stored(self.zt, 8)
        b = float(L.kl_buckets_sum(self.zs, i, v, pc, CLOSE))
        m = torch.ones(1, 12, dtype=torch.bool)
        topk_only = float(kdloss.kd_kl_topk(self.zs[None], i[None], v[None], m)) * 12
        self.assertLessEqual(b, float(full_kl(self.zs, self.zt)) + 1e-4)
        self.assertGreaterEqual(b, topk_only - 1e-4)                    # finer partition, larger KL

    def test_identical_to_topk_kl_when_close_in_topk(self):
        zt = self.zt.clone()
        zt[:, CLOSE] = 20.0                                              # close is the top-1 everywhere
        i, v, pc = stored(zt, 8)
        m = torch.ones(1, 12, dtype=torch.bool)
        self.assertAlmostEqual(float(L.kl_buckets_sum(self.zs, i, v, pc, CLOSE)),
                               float(kdloss.kd_kl_topk(self.zs[None], i[None], v[None], m)) * 12, places=4)

    def test_close_probability_is_matched_exactly_at_optimum(self):
        """Minimising KL_b over the student must reproduce the teacher's p(</think>) even when </think> is outside
        the top-k (the tail bucket alone would only match the tail mass)."""
        zt = torch.randn(1, V) * 3
        zt[0, CLOSE] = zt.min()                                          # close far outside the top-8
        i, v, pc = stored(zt, 8)
        zs = torch.zeros(1, V, requires_grad=True)
        opt = torch.optim.Adam([zs], lr=0.1)
        for _ in range(1500):
            opt.zero_grad()
            L.kl_buckets_sum(zs, i, v, pc, CLOSE).backward()
            opt.step()
        ps = torch.softmax(zs.detach(), -1)[0, CLOSE]
        self.assertAlmostEqual(float(ps), float(pc[0]), delta=2e-3 + 0.05 * float(pc[0]))

    def test_gradient_equals_softmax_minus_teacher_at_full_vocab(self):
        i, v, pc = stored(self.zt, V)
        zs = self.zs.clone().requires_grad_(True)
        L.kl_buckets_sum(zs, i, v, pc, CLOSE).backward()
        want = torch.softmax(self.zs, -1) - torch.softmax(self.zt, -1)
        self.assertTrue(torch.allclose(zs.grad, want, atol=1e-5))

    def test_zero_at_identity_and_finite_grad(self):
        i, v, pc = stored(self.zt, 16)
        zs = self.zt.clone().requires_grad_(True)
        val = L.kl_buckets_sum(zs, i, v, pc, CLOSE)
        self.assertLess(abs(float(val)), 1e-4)
        val.backward()
        self.assertTrue(torch.isfinite(zs.grad).all())
        self.assertLess(float(zs.grad.abs().max()), 1e-5)

    def test_tempered_approximation(self):
        i, v, pc = stored(self.zt, 16)
        zs = self.zs.clone().requires_grad_(True)
        val = L.kl_buckets_sum(zs, i, v, pc, CLOSE, tau=2.0)
        self.assertGreater(float(val), 0)
        val.backward()
        self.assertTrue(torch.isfinite(zs.grad).all() and zs.grad.abs().sum() > 0)
        self.assertLess(abs(float(L.kl_buckets_sum(self.zt, i, v, pc, CLOSE, tau=2.0))), 1e-3)

    def test_weights_and_ce(self):
        i, v, pc = stored(self.zt, 8)
        w = torch.zeros(12)
        self.assertEqual(float(L.kl_buckets_sum(self.zs, i, v, pc, CLOSE, weights=w)), 0.0)
        tgt = torch.randint(0, V, (12,))
        self.assertAlmostEqual(float(L.ce_sum(self.zs, tgt, torch.ones(12))) / 12,
                               float(F.cross_entropy(self.zs, tgt)), places=5)

    def test_close_bce_gradient(self):
        zs = self.zs.clone().requires_grad_(True)
        L.close_bce_sum(zs, torch.full((12,), 0.9), CLOSE).backward()
        self.assertLess(float(zs.grad[:, CLOSE].sum()), 0)                # pushes p(close) up


if __name__ == "__main__":
    unittest.main()
