"""verlx_harness/bench/kdloss.py: the T3 gradient question on a tiny random Qwen3.5 model with a real PEFT LoRA
adapter (CPU). Same weights + same context => KL term is exactly 0 with exactly 0 adapter gradient at init;
privileged context => nonzero. Skipped without torch/transformers/peft (the Mac); run in a Turing CPU job."""
import unittest

try:
    import torch
    from peft import LoraConfig, get_peft_model
    from verlx_harness.bench import kdloss as kd
    from tests.test_hf_prefill import tiny_model, ids_of
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


def lora(model):
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", init_lora_weights=True)
    return get_peft_model(model, cfg)


def response_logits(model, prompt, resp):
    """Logits that predict resp[1:] from prompt + resp (aligned on response positions)."""
    ids = torch.tensor([prompt + resp])
    out = model(input_ids=ids).logits
    p = len(prompt)
    return out[:, p:p + len(resp) - 1, :], torch.tensor([resp[1:]])


def adapter_grad_norm(model):
    g = [p.grad.norm() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None]
    return float(torch.stack(g).norm()) if g else 0.0


@unittest.skipUnless(HAVE, "torch / transformers / peft not installed")
class KD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.student = lora(tiny_model())
        self.prompt, self.resp = ids_of(40, seed=21), ids_of(30, seed=22)
        self.priv = ids_of(25, seed=23)            # stand-in for a privileged-context note (teacher only)

    def teacher_logits(self, prompt):
        with torch.no_grad(), self.student.disable_adapter():     # T3 teacher = same base, adapter off
            return response_logits(self.student, prompt, self.resp)[0]

    def test_analytic_gradient(self):
        zs = torch.randn(1, 5, 97, requires_grad=True)
        zt = torch.randn(1, 5, 97)
        m = torch.ones(1, 5, dtype=torch.bool)
        tau = 2.0
        kd.kd_kl(zs, zt, m, tau=tau).backward()
        want = tau * (torch.softmax(zs.detach() / tau, -1) - torch.softmax(zt / tau, -1)) / 5
        self.assertTrue(torch.allclose(zs.grad, want, atol=1e-6))

    def test_identical_context_gives_zero_kl_and_zero_gradient(self):
        """Same weights, same context: KL and the adapter gradient vanish up to float32 round-off (job <job-id>
        measured 3.4e-8). Compared with the privileged-context gradient, so the bound is relative."""
        def grad_for(teacher_prompt):
            self.student.zero_grad(set_to_none=True)
            t = self.teacher_logits(teacher_prompt)
            s, _ = response_logits(self.student, self.prompt, self.resp)
            m = torch.ones(s.shape[:2], dtype=torch.bool)
            loss = kd.kd_kl(s, t, m)
            loss.backward()
            return float(loss), adapter_grad_norm(self.student)
        kl_same, g_same = grad_for(self.prompt)
        kl_priv, g_priv = grad_for(self.priv + self.prompt)
        print(f"\nKL same={kl_same:.3e} grad={g_same:.3e} | KL privileged={kl_priv:.3e} grad={g_priv:.3e}")
        self.assertLess(kl_same, 1e-9)
        self.assertGreater(g_priv, 1e-6)
        self.assertLess(g_same, 1e-4 * g_priv)

    def test_privileged_context_gives_signal(self):
        t = self.teacher_logits(self.priv + self.prompt)
        s, _ = response_logits(self.student, self.prompt, self.resp)
        m = torch.ones(s.shape[:2], dtype=torch.bool)
        loss = kd.kd_kl(s, t, m)
        self.assertGreater(float(loss), 1e-4)
        loss.backward()
        self.assertGreater(adapter_grad_norm(self.student), 1e-6)
        rep = kd.kl_signal_report(s.detach(), t, m, close_id=5)
        self.assertGreater(rep["kl_mean"], 0.0)

    def test_ce_term_has_signal_even_when_kl_is_zero(self):
        t = self.teacher_logits(self.prompt)
        s, y = response_logits(self.student, self.prompt, self.resp)
        m = torch.ones(s.shape[:2], dtype=torch.bool)
        out = kd.distill_loss(s, y, m, teacher_logits=t, lam=0.5)
        self.assertLess(float(out["kd"]), 1e-10)
        out["loss"].backward()
        self.assertGreater(adapter_grad_norm(self.student), 1e-6)

    def test_chunking_is_exact(self):
        zs, zt = torch.randn(2, 7, 97), torch.randn(2, 7, 97)
        m = torch.rand(2, 7) > 0.3
        self.assertAlmostEqual(float(kd.kd_kl(zs, zt, m, chunk=3)), float(kd.kd_kl(zs, zt, m, chunk=1000)), places=5)

    def test_topk_kl_exact_when_topk_covers_vocab_and_bounded_otherwise(self):
        zs, zt = torch.randn(2, 6, 97), torch.randn(2, 6, 97) * 3
        m = torch.ones(2, 6, dtype=torch.bool)
        full = float(kd.kd_kl(zs, zt, m))
        ids, lp = kd.teacher_topk(zt, k=97)
        self.assertAlmostEqual(float(kd.kd_kl_topk(zs, ids, lp, m)), full, places=4)
        ids, lp = kd.teacher_topk(zt, k=8)
        approx = float(kd.kd_kl_topk(zs, ids, lp, m))
        self.assertLessEqual(approx, full + 1e-5)          # coarsening never exceeds the full KL
        self.assertGreater(approx, 0.0)

    def test_topk_kl_gradient_flows_to_adapter(self):
        t = self.teacher_logits(self.priv + self.prompt)
        s, _ = response_logits(self.student, self.prompt, self.resp)
        m = torch.ones(s.shape[:2], dtype=torch.bool)
        ids, lp = kd.teacher_topk(t, k=16)
        kd.kd_kl_topk(s, ids, lp, m).backward()
        self.assertGreater(adapter_grad_norm(self.student), 1e-6)

    def test_misaligned_refused(self):
        with self.assertRaises(ValueError):
            kd.kd_kl(torch.zeros(1, 3, 5), torch.zeros(1, 4, 5), torch.ones(1, 3, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
