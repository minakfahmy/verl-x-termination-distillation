"""verlx_harness/kd/trainer.py: S / D1 / D2 adapter training on a tiny Qwen3.5 student with a real PEFT LoRA
(CPU). Gradients reach only the adapter, base weights are untouched, accumulation is exact, resume is
step-exact, runs are reproducible, and the matched-arm precondition is enforced."""
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

_WHY = None
try:
    import torch
    import peft  # noqa: F401
    from verlx_harness.kd import trainer as TR
    from verlx_harness.kd.teacher import reference_scores
    from tests import kd_fixtures as FX
    HAVE = True
except Exception as _e:  # noqa: BLE001
    HAVE, _WHY = False, repr(_e)


def base_hash(model):
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if "lora_" not in n:
            h.update(n.encode())
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Fixture:
    def __init__(self, n=6):
        self.examples = [FX.rollout(s, reasoning_len=30) for s in range(n)]
        teacher = FX.tiny_student(seed=7)                                  # a different tiny model: a non-trivial KD signal (fixture)
        recs = reference_scores(teacher, [{"id": e["example_id"], "ids": e["ids"], "score_from": e["score_from"]}
                                          for e in self.examples], close_id=FX.CLOSE, k=16)
        self.scores = {e["example_id"]: r for e, r in zip(self.examples, recs)}
        self.manifest = {"example_ids": [e["example_id"] for e in self.examples], "pool_sha256": "pool"}

    def teacher(self, ex):
        return self.scores[ex["example_id"]]


@unittest.skipUnless(HAVE, "torch / transformers / peft not installed: " + str(_WHY))
class Trainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def make(self, arm, out=None, **kw):
        out = out or tempfile.mkdtemp(prefix=f"kd-{arm}-")
        self.addCleanup(shutil.rmtree, out, True)
        cfg = TR.TrainConfig(arm=arm, close_id=FX.CLOSE, total_steps=kw.pop("total_steps", 4), lr=kw.pop("lr", 5e-3),
                             seed=kw.pop("seed", 0), epochs=kw.pop("epochs", 10), **kw)
        model = FX.with_lora(FX.tiny_student(seed=0))
        return TR.DistillTrainer(model, cfg, self.fx.examples, dict(self.fx.manifest, arm=arm), out,
                                 teacher=None if arm == "S" else self.fx.teacher, val_examples=self.fx.examples[:2])

    def adapter(self, tr):
        return {n: p.detach().clone() for n, p in tr.params}

    def test_gradients_reach_only_the_adapter_and_base_is_unchanged(self):
        for arm in ("S", "D1", "D2"):
            tr = self.make(arm)
            h0 = base_hash(tr.model)
            r = tr.train_step()
            self.assertGreater(r["grad_norm"], 0.0, arm)
            self.assertTrue(all(p.grad is None for n, p in tr.model.named_parameters() if "lora_" not in n))
            if arm != "S":
                self.assertGreater(r["kd"], 0.0)
            tr.fit()
            self.assertEqual(base_hash(tr.model), h0, f"{arm}: base weights changed")
            ck = torch.load(tr.save(), weights_only=False)
            self.assertTrue(all("lora_" in n for n in ck["adapter"]))      # checkpoints hold adapters only

    def test_kd_and_ce_terms_each_give_gradient(self):
        tr = self.make("D1", lam=0.0)                                         # KL only
        self.assertGreater(tr.train_step()["grad_norm"], 0)
        tr = self.make("S")                                                   # CE only
        self.assertGreater(tr.train_step()["grad_norm"], 0)

    def test_nonfinite_gradient_is_diagnosed(self):
        # J-S2a <job-id>: a non-finite grad norm must say where it came from (loss finite? which device/params?)
        tr = self.make("D1")
        name, p = tr.params[0]
        p.register_hook(lambda g: g * float("nan"))
        before = self.adapter(tr)
        with self.assertRaisesRegex(TR.TrainerError, "non-finite gradient norm") as cm:
            tr.train_step()
        d = cm.exception.diag
        self.assertTrue(all(d["loss_sums_finite"].values()))
        self.assertGreaterEqual(d["n_nonfinite_params"], 1)
        self.assertEqual(set(d["nonfinite_params_by_device"]), {"cpu"})
        self.assertLessEqual(len(d["first_nonfinite"]), 12)
        self.assertGreater(d["first_nonfinite"][0]["nan"], 0)
        self.assertEqual(tr.step, 0)                                   # no optimizer step was taken
        for n, v in self.adapter(tr).items():
            self.assertTrue(torch.equal(v, before[n]))

    def test_host_grad_clip_equals_torch(self):
        # split2 replaces torch's clip (it copies norms GPU-to-GPU, corrupt on Turing A30 pairs: kd/p2p.py)
        for scale in (1e-3, 10.0):
            g = torch.Generator().manual_seed(1)
            a = [torch.nn.Parameter(torch.zeros(5, 7)) for _ in range(3)]
            b = [torch.nn.Parameter(torch.zeros(5, 7)) for _ in range(3)]
            for pa, pb in zip(a, b):
                gr = torch.randn(5, 7, generator=g) * scale
                pa.grad, pb.grad = gr.clone(), gr.clone()
            want = float(torch.nn.utils.clip_grad_norm_(a, 1.0))
            got = TR.clip_grad_norm_host(b, 1.0)
            self.assertAlmostEqual(got, want, places=5)
            for pa, pb in zip(a, b):
                self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=1e-7))

    def test_staged_transfer_patch_is_idempotent_and_cpu_transparent(self):
        from verlx_harness.kd import p2p
        import accelerate.hooks as H
        p2p.install_staged_transfers()
        first = H.send_to_device
        p2p.install_staged_transfers()
        self.assertIs(H.send_to_device, first)
        x = {"a": torch.arange(4), "b": [torch.ones(2)]}
        y = H.send_to_device(x, "cpu")
        self.assertTrue(torch.equal(y["a"], x["a"]) and torch.equal(y["b"][0], x["b"][0]))
        self.assertTrue(torch.equal(p2p.to_device(torch.arange(3), "cpu"), torch.arange(3)))
        self.assertEqual(p2p.install_device_guards(torch.nn.Linear(2, 2)), 0)     # no device map: nothing to guard
        self.assertFalse(p2p.current_device_check(torch.nn.Linear(2, 2))["checked"])

    def test_refuses_trainable_base_weights(self):
        cfg = TR.TrainConfig(arm="S")
        m = FX.tiny_student()                                                 # everything trainable
        with self.assertRaisesRegex(TR.TrainerError, "non-adapter"):
            TR.DistillTrainer(m, cfg, self.fx.examples, self.fx.manifest, tempfile.mkdtemp())

    def test_accumulation_is_exact(self):
        a = self.make("D1", micro_batch=2, accum=1, total_steps=1)
        b = self.make("D1", micro_batch=1, accum=2, total_steps=1)
        ra, rb = a.train_step(), b.train_step()
        self.assertAlmostEqual(ra["loss"], rb["loss"], places=5)
        self.assertAlmostEqual(ra["grad_norm"], rb["grad_norm"], places=4)
        for (n, p), (_, q) in zip(a.params, b.params):
            self.assertTrue(torch.allclose(p, q, atol=1e-6), n)

    def test_resume_is_step_exact(self):
        full = self.make("D2", total_steps=6, warmup_steps=2)
        full.fit()
        out = tempfile.mkdtemp(prefix="kd-resume-")
        part = self.make("D2", out=out, total_steps=6, warmup_steps=2)
        part.fit(max_steps=3)
        part.save()
        again = self.make("D2", out=out, total_steps=6, warmup_steps=2)
        self.assertEqual(again.resume(), 3)
        again.fit()
        for (n, p), (_, q) in zip(full.params, again.params):
            self.assertTrue(torch.allclose(p, q, atol=1e-6), n)

    def test_corrupt_latest_falls_back_to_verified_older_checkpoint(self):
        """Review c2ec4a3d M2: a torn or corrupt newest checkpoint must not strand the run."""
        out = tempfile.mkdtemp(prefix="kd-fallback-")
        a = self.make("D1", out=out, total_steps=6)
        a.fit(max_steps=2)
        a.save()
        a.fit(max_steps=4)
        newest = a.save()
        newest.write_bytes(newest.read_bytes()[:100])                       # torn write of the newest checkpoint
        b = self.make("D1", out=out, total_steps=6)
        self.assertEqual(b.resume(), 2)
        self.assertIn("resume_fallback", Path(b.log_path).read_text())
        (Path(out) / "LATEST").write_text("")                               # empty LATEST is not fatal either
        c = self.make("D1", out=out, total_steps=6)
        self.assertEqual(c.resume(), 2)
        with self.assertRaises(TR.TrainerError):
            self.make("D1", out=out, total_steps=6).resume(newest)          # an explicit corrupt path is refused

    def test_unrecoverable_existing_run_is_not_a_silent_fresh_start(self):
        """Review 9e1c3a35 N6: checkpoints exist but none verifies -> refuse, unless restart is explicit."""
        out = tempfile.mkdtemp(prefix="kd-allcorrupt-")
        a = self.make("D1", out=out)
        a.fit(max_steps=2)
        p = a.save()
        p.write_bytes(b"corrupt")
        with self.assertRaisesRegex(TR.TrainerError, "none verifies"):
            self.make("D1", out=out).resume()
        self.assertEqual(self.make("D1", out=out).resume(restart=True), 0)
        self.assertEqual(self.make("D1", out=tempfile.mkdtemp()).resume(), 0)   # an empty dir is a fresh run

    def test_directory_fsync_errors_propagate(self):
        import errno
        import os
        from unittest import mock
        import stat as st_
        real = os.fsync
        def eio(fd):                                   # fail ONLY directory fsyncs (review f0dc1188 R8)
            if st_.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "I/O error")
            return real(fd)
        tr = self.make("S")
        with mock.patch.object(os, "fsync", eio):
            with self.assertRaises(OSError):
                tr.save()

    def test_resume_refuses_a_different_run(self):
        out = tempfile.mkdtemp(prefix="kd-resume2-")
        a = self.make("D1", out=out)
        a.train_step()
        a.save()
        b = self.make("D1", out=out, lr=1e-3)
        with self.assertRaisesRegex(TR.TrainerError, "identity"):
            b.resume()

    def test_reproducible(self):
        a, b = self.make("D1"), self.make("D1")
        a.fit()
        b.fit()
        for (n, p), (_, q) in zip(a.params, b.params):
            self.assertTrue(torch.equal(p, q), n)

    def test_training_reduces_its_objective_and_logs(self):
        """KL-only training (lam = 0) must reduce the KL to the teacher; CE-only (S) must reduce CE. With lam = 0.5
        on random synthetic data the two terms conflict (random targets vs a random teacher), so the mixed
        objective is not a useful monotonicity check."""
        tr = self.make("D1", lam=0.0, total_steps=30, lr=5e-3, eval_every=10)
        v0 = tr.validate()
        hist = tr.fit()
        v1 = tr.validate()
        self.assertLess(v1["val_kd"], 0.9 * v0["val_kd"])
        self.assertLess(sum(h["kd"] for h in hist[-5:]), sum(h["kd"] for h in hist[:5]))
        s = self.make("S", total_steps=30, lr=5e-3)
        c0 = s.validate()["val_ce"]
        s.fit()
        self.assertLess(s.validate()["val_ce"], c0)
        lines = Path(tr.log_path).read_text().splitlines()
        self.assertGreaterEqual(len(lines), 30)
        self.assertIsNotNone(v1["val_p_close_at_stop_mean"])

    def test_chunked_head_equals_full_logits(self):
        """Checkpointed chunked LM head + loss == full-logit path, for the sums and the adapter gradients."""
        for arm in ("S", "D1"):
            res = []
            for chunk in (0, 7, 1024):
                tr = self.make(arm, chunk_positions=chunk, close_bce=0.3 if arm == "D1" else 0.0)
                tr.model.train()
                s = tr.example_loss_sums(self.fx.examples[1])
                loss = s["ce"] + s.get("kd", 0.0) + s.get("close_bce", 0.0)
                loss.backward()
                res.append((float(loss), {n: p.grad.clone() for n, p in tr.params}))
            for val, g in res[1:]:
                self.assertAlmostEqual(val, res[0][0], places=4)
                for n in g:
                    self.assertTrue(torch.allclose(g[n], res[0][1][n], atol=1e-6), f"{arm} {n}")

    def test_close_weight_changes_only_closure_token_weight(self):
        a = self.make("S", total_steps=1)
        b = self.make("S", total_steps=1, close_weight=5.0)
        ex = self.fx.examples[0]
        sa, sb = a.example_loss_sums(ex), b.example_loss_sums(ex)
        self.assertGreater(float(sb["ce"]), float(sa["ce"]))

    def test_misaligned_teacher_refused(self):
        tr = self.make("D1")
        tr.teacher = lambda ex: {k: (v[1:] if torch.is_tensor(v) else v) for k, v in self.fx.scores[ex["example_id"]].items()}
        with self.assertRaisesRegex(TR.TrainerError, "aligned"):
            tr.train_step()

    def test_interior_position_permutation_refused(self):
        """Review c2ec4a3d M1: count and endpoints alone would accept [4, 6, 5, 7]."""
        tr = self.make("D1")
        def permuted(ex):
            r = dict(self.fx.scores[ex["example_id"]])
            pos = r["positions"].clone()
            pos[1], pos[2] = pos[2].clone(), pos[1].clone()
            r["positions"] = pos
            return r
        tr.teacher = permuted
        with self.assertRaisesRegex(TR.TrainerError, "aligned"):
            tr.train_step()

    def test_changed_example_body_under_same_ids_refused(self):
        """Review c2ec4a3d H4: the trainer recomputes the content hash the arm manifest carries."""
        from verlx_harness.kd.dataset import examples_sha256
        man = dict(self.fx.manifest, arm="S", examples_sha256=examples_sha256(self.fx.examples))
        cfg = TR.TrainConfig(arm="S", close_id=FX.CLOSE)
        TR.DistillTrainer(FX.with_lora(FX.tiny_student()), cfg, self.fx.examples, man, tempfile.mkdtemp())
        changed = [dict(e) for e in self.fx.examples]
        changed[2]["ids"] = changed[2]["ids"][:-1] + [7]
        with self.assertRaisesRegex(TR.TrainerError, "contents"):
            TR.DistillTrainer(FX.with_lora(FX.tiny_student()), cfg, changed, man, tempfile.mkdtemp())
        moved = [dict(e) for e in self.fx.examples]
        moved[0]["score_from"] += 1
        with self.assertRaisesRegex(TR.TrainerError, "contents"):
            TR.DistillTrainer(FX.with_lora(FX.tiny_student()), cfg, moved, man, tempfile.mkdtemp())
        with self.assertRaisesRegex(TR.TrainerError, "examples_sha256"):
            TR.DistillTrainer(FX.with_lora(FX.tiny_student()), cfg, self.fx.examples,
                              dict(self.fx.manifest, arm="S", require_content_hash=True), tempfile.mkdtemp())

    def test_exported_adapter_reloads_to_identical_logits(self):
        from peft import PeftModel
        tr = self.make("D1", total_steps=3)
        tr.fit()
        tr.save()
        d = Path(tr.out) / "adapter-step000003"
        self.assertTrue((d / "adapter_config.json").exists() and (d / "KD_IDENTITY.json").exists())
        x = torch.tensor([self.fx.examples[0]["ids"]])
        tr.model.eval()
        with torch.no_grad():
            want = tr.model(input_ids=x).logits
            fresh = PeftModel.from_pretrained(FX.tiny_student(seed=0), str(d), is_trainable=False).get_base_model()
            got = fresh(input_ids=x).logits
        self.assertTrue(torch.allclose(want, got, atol=1e-5))

    def test_matched_arm_check(self):
        cfgs = {a: TR.TrainConfig(arm=a, close_id=FX.CLOSE) for a in ("S", "D1", "D2")}
        m = {a: dict(self.fx.manifest, arm=a) for a in cfgs}
        rep = TR.check_matched(m, cfgs)
        self.assertEqual(rep["n_examples"], 6)
        bad = dict(m, D2=dict(m["D2"], example_ids=list(reversed(m["D2"]["example_ids"]))))
        with self.assertRaisesRegex(TR.TrainerError, "example ids"):
            TR.check_matched(bad, cfgs)
        cfgs2 = dict(cfgs, D1=TR.TrainConfig(arm="D1", close_id=FX.CLOSE, lr=1.0))
        with self.assertRaisesRegex(TR.TrainerError, "shared hyper-parameters"):
            TR.check_matched(m, cfgs2)
        self.assertEqual(TR.TrainConfig(arm="S", lam=0.3).lam, 1.0)            # S is CE only by definition
        # review e146fad2 H3: loader settings are part of the paired identity
        for k, v in (("kbit_prep", "peft"), ("placement", "split2"), ("lora", (32, 64, 0.0, "all-linear"))):
            other = dict(cfgs, D1=TR.TrainConfig(arm="D1", close_id=FX.CLOSE, **{k: v}))
            with self.assertRaisesRegex(TR.TrainerError, "shared hyper-parameters"):
                TR.check_matched(m, other)
            self.assertNotEqual(other["D1"].run_hash(), cfgs["D1"].run_hash())
        with self.assertRaises(TR.TrainerError):
            TR.TrainConfig(arm="D1", kbit_prep="fp32")
        with self.assertRaisesRegex(TR.TrainerError, "quant"):              # review 464794f3: only the implemented loader
            TR.TrainConfig(arm="D1", quant="nf4-bf16")
        # review 354295ca finding 7: check-arms and train build the config in one place
        hp = {"close_id": 248069, "lr": 1e-4, "placement": "split2h"}
        self.assertEqual(TR.run_config("D1", hp).run_hash(),
                         TR.TrainConfig(arm="D1", close_id=248069, lr=1e-4, placement="split2h",
                                        autocast_bf16=True).run_hash())
        self.assertEqual(hp, {"close_id": 248069, "lr": 1e-4, "placement": "split2h"})   # input not mutated
        for bad, why in (({"lr": 1e-4}, "close_id"), (dict(hp, autocast_bf16=True), "autocast_bf16"),
                         (dict(hp, autocast_bf16=False), "autocast_bf16")):
            with self.assertRaisesRegex(TR.TrainerError, why):
                TR.run_config("D1", bad)
        self.assertEqual(TR.run_config("D1", {}, synthetic=True).close_id, 5)
        self.assertEqual(TR.TrainConfig(arm="D1", close_id=FX.CLOSE, lora=[16, 32, 0.0, "all-linear"]).run_hash(), cfgs["D1"].run_hash())

    def test_manifest_and_teacher_preconditions(self):
        with self.assertRaisesRegex(TR.TrainerError, "teacher"):
            TR.DistillTrainer(FX.with_lora(FX.tiny_student()), TR.TrainConfig(arm="D1"), self.fx.examples,
                              self.fx.manifest, tempfile.mkdtemp())
        with self.assertRaisesRegex(TR.TrainerError, "order"):
            TR.DistillTrainer(FX.with_lora(FX.tiny_student()), TR.TrainConfig(arm="S"), self.fx.examples[::-1],
                              self.fx.manifest, tempfile.mkdtemp())


@unittest.skipUnless(HAVE, "torch / transformers / peft not installed: " + str(_WHY))
class Phase56Recovery(unittest.TestCase):
    """Phase 5.6 (C1) regression tests: wall-time guard, stale-log refusal at step 0, deliberate restart, per-step
    resources and in-sample checks. Tiny CPU fixture only."""
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture()

    def make(self, arm="D1", out=None, **kw):
        out = out or tempfile.mkdtemp(prefix=f"kd56-{arm}-")
        self.addCleanup(shutil.rmtree, out, True)
        cfg = TR.TrainConfig(arm=arm, close_id=FX.CLOSE, total_steps=kw.pop("total_steps", 6), lr=5e-3, seed=0,
                             epochs=10, save_every=kw.pop("save_every", 2), eval_every=kw.pop("eval_every", 0))
        model = FX.with_lora(FX.tiny_student(seed=0))
        return TR.DistillTrainer(model, cfg, self.fx.examples, dict(self.fx.manifest, arm=arm), out,
                                 teacher=None if arm == "S" else self.fx.teacher, **kw)

    def test_wall_time_guard_checkpoints_and_resume_is_bit_identical(self):
        ref = self.make()
        ref.fit()
        out = tempfile.mkdtemp(prefix="kd56-wall-")
        a = self.make(out=out)
        a.fit(max_steps=3)                                  # step durations are now known
        with self.assertRaises(TR.WallTimeStop):
            a.fit(deadline=0.0)                             # any deadline already passed: stop before step 4
        self.assertEqual(a.step, 3)
        ev = [r for _, r in TR._chain(a.log_path) if r.get("event") == "wall_time_stop"]
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["checkpoint"], "ckpt-step000003.pt")
        b = self.make(out=out)
        self.assertEqual(b.resume(), 3)                     # the guard's checkpoint verifies and resumes
        b.fit()
        self.assertEqual(b.step, 6)
        TR.verify_train_log(b.log_path, b.identity)
        for (n, p), (m, q) in zip(ref.params, b.params):
            self.assertTrue(torch.equal(p, q), n)           # deterministic CPU: bit-identical to the uninterrupted run
        no_deadline = self.make()
        no_deadline.fit(deadline=None)
        self.assertEqual(no_deadline.step, 6)

    def test_fresh_run_over_a_log_with_steps_is_refused_before_compute(self):
        """Defect: only sentinel (pilot D1/D2) runs had this guard; any other run appended a second step 1 to the log of
        an attempt killed before its first checkpoint and failed verify_train_log only after all its compute."""
        out = tempfile.mkdtemp(prefix="kd56-stale-")
        a = self.make(arm="S", out=out, save_every=0)
        a.fit(max_steps=2)                                  # killed before any checkpoint
        b = self.make(arm="S", out=out, save_every=0)
        self.assertEqual(b.resume(), 0)
        with self.assertRaisesRegex(TR.TrainerError, "already holds step rows"):
            b.fit()
        self.assertEqual(b.step, 0)                         # nothing was computed
        c = self.make(arm="S", out=out, save_every=0)
        self.assertEqual(c.resume(restart=True), 0)         # deliberate restart sets the stale log aside
        aside = list(Path(out).glob("train_log.abandoned-*.jsonl"))
        self.assertEqual(len(aside), 1)
        c.fit()
        TR.verify_train_log(c.log_path, c.identity)         # a fresh, verifiable chain
        self.assertEqual(TR.trajectory(c.log_path)["physical_updates"], 6)
        first = [r for _, r in TR._chain(c.log_path)][0]
        self.assertEqual(first["event"], "restart_stale_log_set_aside")
        self.assertEqual(first["abandoned_log_sha256"], TR._sha256(aside[0]))

    def test_foreign_identity_log_refused_for_every_arm(self):
        out = tempfile.mkdtemp(prefix="kd56-foreign-")
        self.make(arm="S", out=out, save_every=0).fit(max_steps=1)
        with self.assertRaisesRegex(TR.TrainerError, "another run identity"):
            self.make(arm="D1", out=out, save_every=0).fit()

    def test_step_resources_and_fit_eval_rows(self):
        calls = []
        tr = self.make(step_resources=lambda: calls.append(1) or {"probe": len(calls)},
                       fit_eval_examples=self.fx.examples[:2], eval_every=3)
        tr.fit(eval_at_start=True)
        rows = [r for _, r in TR._chain(tr.log_path)]
        steps = [r for r in rows if "grad_norm" in r and "event" not in r]
        self.assertEqual([r["resources"]["probe"] for r in steps], list(range(1, 7)))
        self.assertTrue(all(r["resources"]["step_s"] >= 0 for r in steps))
        fe = [r for r in rows if r.get("event") == "fit_eval"]
        self.assertEqual([r["step"] for r in fe], [0, 3, 6])
        self.assertTrue(all(r["in_sample"] and r["fit_eval_kd"] > 0 for r in fe))
        TR.verify_train_log(tr.log_path, tr.identity)


@unittest.skipUnless(HAVE, "torch / transformers / peft not installed: " + str(_WHY))
class FableR1(unittest.TestCase):
    """independent review R1: M6 (resume across an epoch boundary), L5, L6, L7. Tiny CPU fixture."""
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture(n=5)

    def make(self, out=None, **kw):
        out = out or tempfile.mkdtemp(prefix="kdf-")
        self.addCleanup(shutil.rmtree, out, True)
        cfg = TR.TrainConfig(arm="D1", close_id=FX.CLOSE, total_steps=kw.pop("total_steps", 12), lr=5e-3, seed=0,
                             epochs=kw.pop("epochs", 3), save_every=kw.pop("save_every", 0),
                             eval_every=kw.pop("eval_every", 0))
        model = FX.with_lora(FX.tiny_student(seed=0))
        return TR.DistillTrainer(model, cfg, self.fx.examples, dict(self.fx.manifest, arm="D1"), out,
                                 teacher=self.fx.teacher, **kw)

    def test_resume_across_an_epoch_boundary_is_exact(self):
        a = self.make()
        a.fit()
        out = tempfile.mkdtemp(prefix="kdf-roll-")
        b = self.make(out=out)
        b.fit(max_steps=7)                                  # 5 examples per epoch: step 7 is inside epoch 2
        b.save()
        c = self.make(out=out)
        self.assertEqual(c.resume(), 7)
        c.fit()
        ids = lambda tr: [r["example_ids"] for r in TR.trajectory(tr.log_path)["canonical"]]  # noqa: E731
        self.assertEqual(ids(c)[7:], ids(a)[7:])           # steps 8-12 consume the same examples, across epochs 2-3
        self.assertEqual(ids(a)[5:10], [[e] for e in [ids(a)[5][0]] + [x[0] for x in ids(a)[6:10]]])
        self.assertNotEqual([x[0] for x in ids(a)[:5]], [x[0] for x in ids(a)[5:10]])    # a new permutation per epoch
        self.assertEqual(sorted(x[0] for x in ids(a)[5:10]), sorted(e["example_id"] for e in self.fx.examples))
        self.assertEqual((a.epoch, a.cursor), (c.epoch, c.cursor))
        self.assertEqual((a.epoch, a.cursor), (2, 2))
        for (n, p), (_, q) in zip(a.params, c.params):
            self.assertTrue(torch.allclose(p, q, atol=1e-6), n)
        TR.verify_train_log(c.log_path, c.identity)

    def test_unknown_hparams_key_is_a_clean_refusal(self):
        with self.assertRaisesRegex(TR.TrainerError, "lr_"):
            TR.run_config("D1", {"close_id": 5, "lr_": 1e-5}, synthetic=True)
        with self.assertRaisesRegex(TR.TrainerError, "placement"):        # M4: real hparams must state placement
            TR.run_config("D1", {"close_id": 248069}, synthetic=False)
        TR.run_config("D1", {"close_id": 248069, "placement": "split2h"}, synthetic=False)

    def test_final_checkpoint_is_written_once(self):
        tr = self.make(total_steps=6, save_every=3)
        tr.fit()
        n = len(tr._save_seconds)
        self.assertEqual(n, 2)                              # steps 3 and 6
        p = tr.save_final()
        self.assertEqual(len(tr._save_seconds), n)          # not rewritten
        self.assertEqual(p.name, "ckpt-step000006.pt")
        tr2 = self.make(total_steps=5, save_every=3)
        tr2.fit()
        tr2.save_final()                                    # step 5 was never saved: written now
        self.assertEqual(tr2.last_saved_step, 5)

    def test_dev_p_close_reported_per_stop_kind(self):
        nat = dict(self.fx.examples[0], stop_kind="natural")
        bud = dict(self.fx.examples[1], stop_kind="budget")
        tr = self.make(val_examples=[nat, bud])
        v = tr.validate()
        self.assertEqual(sorted(v["val_p_close_at_stop_by_kind"]), ["budget", "natural"])
        pooled = sum(v["val_p_close_at_stop_by_kind"].values()) / 2
        self.assertAlmostEqual(v["val_p_close_at_stop_mean"], pooled, places=12)


if __name__ == "__main__":
    unittest.main()
