"""Mandatory deterministic training (owner decision 2026-10-28, after H4 determinism diagnostic <job-id>):
non-deterministic configurations are refused, the settings are part of the run and pairing identities, a checkpoint
from a run made under another (or no) determinism identity cannot be resumed, and a trainer refuses to step once
deterministic algorithms are switched off."""
import json
import os
import shutil
import tempfile
import unittest
from dataclasses import asdict
from unittest import mock

import torch

from verlx_harness.kd import trainer as TR

try:
    from transformers import Qwen3_5ForCausalLM  # noqa: F401
    import peft  # noqa: F401
    from tests import kd_fixtures as FX
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


def legacy_hash(cfg) -> str:
    """The run hash a pre-determinism (H4 <job-id>-era) config had: the same fields without the two new ones."""
    import hashlib
    d = asdict(cfg)
    for k in ("deterministic", "cublas_workspace"):
        d.pop(k)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


class Config(unittest.TestCase):
    def tearDown(self):
        torch.use_deterministic_algorithms(True)                 # keep the process in the mandatory mode

    def test_non_deterministic_configs_are_refused(self):
        with self.assertRaisesRegex(TR.TrainerError, "deterministic must be True"):
            TR.TrainConfig(arm="S", deterministic=False)
        with self.assertRaisesRegex(TR.TrainerError, "cublas_workspace"):
            TR.TrainConfig(arm="S", cublas_workspace="")
        with self.assertRaisesRegex(TR.TrainerError, "deterministic must be True"):
            TR.run_config("D1", {"close_id": 248069, "deterministic": False})

    def test_settings_are_in_run_and_pairing_identity(self):
        a, b = TR.TrainConfig(arm="D1", close_id=5), TR.TrainConfig(arm="D1", close_id=5, cublas_workspace=":16:8")
        self.assertIn("deterministic", asdict(a))
        self.assertNotEqual(a.run_hash(), b.run_hash())
        self.assertNotEqual(a.shared_hash(), b.shared_hash())
        self.assertNotEqual(a.run_hash(), legacy_hash(a))             # pre-determinism runs hash differently
        ms = {k: {"example_ids": ["e1"], "pool_sha256": "p"} for k in ("S", "D1")}
        with self.assertRaisesRegex(TR.TrainerError, "shared hyper-parameters differ"):
            TR.check_matched(ms, {"S": TR.TrainConfig(arm="S", close_id=5), "D1": b})
        TR.check_matched(ms, {"S": TR.TrainConfig(arm="S", close_id=5), "D1": a})

    def test_cuda_needs_the_configured_cublas_workspace(self):
        cfg = TR.TrainConfig(arm="S")
        for val in (None, ":16:8"):                                  # unset, or another setting than the config's
            env = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
            if val:
                env["CUBLAS_WORKSPACE_CONFIG"] = val
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(TR.TrainerError, "CUBLAS_WORKSPACE_CONFIG"):
                    TR.enforce_determinism(cfg, "cuda:0")
        with mock.patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
            rec = TR.enforce_determinism(cfg, "cuda:0")
        self.assertEqual((rec["deterministic_algorithms"], rec["warn_only"]), (True, False))
        self.assertTrue(TR.enforce_determinism(cfg, "cpu")["deterministic_algorithms"])    # CPU: no cuBLAS check


@unittest.skipUnless(HAVE, "needs transformers with Qwen3.5 and peft (J-C0 on Turing runs it)")
class Trainer(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kd-det-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.addCleanup(torch.use_deterministic_algorithms, True)
        self.ex = [dict(FX.rollout(i), example_id=f"e{i}") for i in range(4)]
        self.man = {"example_ids": [e["example_id"] for e in self.ex], "arm": "S"}

    def make(self, out, **kw):
        cfg = TR.TrainConfig(arm="S", close_id=FX.CLOSE, total_steps=4, lr=5e-3, epochs=5, chunk_positions=16)
        return TR.DistillTrainer(FX.with_lora(FX.tiny_student(seed=0)), cfg, self.ex, self.man, out, **kw)

    def test_trainer_turns_determinism_on_and_refuses_to_step_without_it(self):
        torch.use_deterministic_algorithms(False)
        tr = self.make(self.d)
        self.assertTrue(tr.determinism["deterministic_algorithms"] and torch.are_deterministic_algorithms_enabled())
        tr.train_step()
        for off in ((False, False), (True, True)):                   # off, or only warn-only
            torch.use_deterministic_algorithms(off[0], warn_only=off[1])
            with self.assertRaisesRegex(TR.TrainerError, "turned off"):
                tr.train_step()
        torch.use_deterministic_algorithms(False)
        diag = self.make(self.d + "/diag", diagnostic_nondeterminism=True)    # the diagnostic's explicit opt-out
        self.assertIsNone(diag.determinism)
        diag.train_step()

    def test_checkpoint_from_a_non_deterministic_identity_cannot_be_resumed(self):
        tr = self.make(self.d)
        tr.train_step()
        tr.identity = dict(tr.identity, run_sha256=legacy_hash(tr.cfg))       # as written by the <job-id>-era code
        tr.save()
        fresh = self.make(self.d)
        with self.assertRaisesRegex(TR.TrainerError, "run identity differs"):
            fresh.resume()

    def test_deterministic_resume_is_bit_identical_to_uninterrupted(self):
        a = self.make(self.d + "/a")
        ra = [a.train_step() for _ in range(4)]
        b = self.make(self.d + "/b")
        b.train_step(), b.train_step()
        b.save()
        c = self.make(self.d + "/b")
        self.assertEqual(c.resume(), 2)
        rc = [c.train_step() for _ in range(2)]
        for x, y in zip(ra[2:], rc):
            self.assertEqual({k: x[k] for k in ("ce", "grad_norm", "loss")}, {k: y[k] for k in ("ce", "grad_norm", "loss")})
        self.assertTrue(all(torch.equal(p, q) for (_, p), (_, q) in zip(a.params, c.params)))


if __name__ == "__main__":
    unittest.main()
