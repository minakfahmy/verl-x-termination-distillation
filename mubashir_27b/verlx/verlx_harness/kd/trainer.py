"""Adapter trainer for the three trained arms (report sections 5 and 7).

    internal id (study label, kd/arm_names.py)
    S  (A2)  L = CE(y*)                                        verified self-training control, no teacher
    D1 (A3)  L = lam * CE(y*) + (1 - lam) * KL_b(p_T || p_S)   conventional teacher KD on the verified examples
    D2 (A4)  same loss as D1, on the SAME examples shortened to the teacher-ranked, sandbox-verified stop t*
             (termination-aware teacher distillation)
The internal ids S / D1 / D2 are stable (manifests, stores, run hashes); A2 / A3 / A4 are report labels only.

Loss positions: response tokens only (ids[score_from:]); the logit at position p predicts ids[p + 1].
Normalisation: per token over the whole optimizer step (sum over micro-batches / tokens in the step), so
gradient accumulation does not change the objective and D2's shorter examples are not up-weighted.
Termination weighting: `close_weight` multiplies the CE weight of the target </think> token (default 1.0 = off,
the pre-registered setting); `close_bce` adds the optional ablation term from losses.close_bce_sum.

Safety: the trainer refuses a model with any trainable parameter outside the adapter (name filter, default
"lora_"), and checkpoints contain ONLY trainable tensors, so the base weights are never modified or written.

Reproducibility: seeded per-epoch data order, a step-exact resume (RNG states, optimizer, scheduler, data cursor),
and a run identity (config hash + dataset manifest hash) that a resume must match.

Per-step diagnostics (Phase 5.1; every train_log step row): CE, teacher (KD) and total loss; the pre-clip total
gradient norm, the clip threshold, the clip coefficient and whether the step clipped; finiteness of every loss and
of the gradient; the step, the run identity (run_sha256 = config hash, manifest_sha256) and a hash chain over the
log lines (prev_sha256; verify_train_log). A non-finite loss or gradient writes a "nonfinite" row before the
fail-stop. Optionally (grad_diagnostics, every diag_every steps) the gradient is decomposed by loss term:
    "ce_probe"  ONE extra forward + backward of CE alone: g_ce measured, g_teacher = (g_total - lam g_ce) / (1 - lam)
                derived (exact in real arithmetic; fp round-off is amplified by lam / (1 - lam) when the teacher
                term is small, so a tiny teacher norm is reported but not trusted below ~1e-3 of lam ||g_ce||)
    "full"      THREE extra passes (CE alone, teacher term alone, and the round-off reference: CE alone with its
                loss multiplied by NOISE_REF_SCALE), plus selfcheck_rel =
                ||lam g_ce + (1 - lam) g_teacher - g_total|| / ||g_total||, the measured reliability of the split
and logs ||g_ce||, ||g_teacher|| (calibration a, b), their raw and lambda-weighted ratio R, and their cosine. The
probe passes run on the same micro-batches, restore the exact pre-clip gradients and the RNG state, and never touch
the optimizer, so the update is bit-identical with diagnostics on or off (tested on the tiny CPU fixture in fp32 and
in the bf16-autocast / bf16-base / fp32-adapter configuration; not yet qualified on the split2h GPU path). The
teacher term is everything that is not CE (KL_b, plus close_bce / (1 - lam) when close_bce > 0). Arm S has no
teacher term: no extra pass.

Round-off reference (DIAG_SCHEMA 3; from a GPU pilot diagnosis): the split is exact
in real arithmetic, but under bf16 autocast every pass rounds its own backward intermediates (logit gradients,
per-layer activation gradients, the bf16 residual-stream gradient over all decoder layers), so the three gradients
carry independent round-off of relative size delta and the residual is ~ delta * sqrt((lam a)^2 + ((1 - lam) b)^2 +
||g_total||^2), not 0. The reference pass computes g_ce once more from (NOISE_REF_SCALE x CE) / NOISE_REF_SCALE:
identical in real arithmetic, rounded differently at every backward op, so ||g_ref - g_ce|| / ||g_ce|| ~ sqrt(2)
delta is the round-off of THIS step, sequence, adapter state and execution path. grad_selfcheck_noise_ratio
(q) = residual / that prediction; diag_problem requires q <= noise_ratio_max (a split defect adds a residual that
round-off does not explain) as well as hard ceilings on the residual itself.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from . import losses as L

ARMS = ("S", "D1", "D2")          # internal ids; study labels A2 / A3 / A4 (kd/arm_names.ALIASES)
DETERMINISTIC_CUBLAS = (":4096:8", ":16:8")      # the two settings cuBLAS documents as deterministic
GRAD_DIAGNOSTICS = {"off": 0, "ce_probe": 1, "full": 3}     # mode -> extra forward + backward passes per diagnosed step
NOISE_REF_SCALE = 3.0             # not a power of two: scaling the loss by it changes every bf16 rounding downstream
# Reliability guard applied BEFORE the update of a diagnosed step (independent review 92b6abc9 H2). residual =
# ||lam g_ce + (1 - lam) g_teacher - g_total||. Schema 2 had one absolute bound on residual / total, proposed
# before any bf16 measurement, and a GPU pilot stopped on it at the bf16 round-off level of a deep backward
# pass. Schema 3: the residual must be explained by the measured
# round-off (q <= noise_ratio_max; CPU distribution q = 0.9-1.0 in fp32 and bf16) AND stay under hard ceilings that
# bound the error of the logged a, b, R and cos whatever the noise.
# Limits were characterised on CPU by an independent review (injected split defects): small defects pass, larger
# ones stop; the teacher ceiling can false-stop when the teacher term is very small. q > 3 stops BEFORE the update
# (fail-closed). Scope of this freeze: lam = 0.5 only; any other lam needs its own qualification.
DIAG_TOLERANCES = {"noise_ratio_max": 3.0,           # residual / round-off prediction (q)
                   "selfcheck_total_max": 0.05,      # residual / ||g_total||: hard ceiling
                   "selfcheck_teacher_max": 0.05,    # residual / ||(1 - lam) g_teacher||: guards a tiny teacher term
                   "noise_ref_scale": NOISE_REF_SCALE,
                   "status": "FROZEN for lam = 0.5 only, after independent review (limits stated above)"}
DIAG_SCHEMA = 3
# EXPERIMENTAL schema 5 (kd/diag_schema5.py, an opt-in diagnostic proposal) is NOT part of the portfolio export, so
# only schema 3 is accepted here; the schema-5 code paths below are unreachable in this export.
DIAG_SCHEMAS = (3,)
FROZEN_MAX_GRAD_NORM = 1.0        # Phase 5 calibration rule (independent review fee381e2 section 4): never raised to hide dominance
STEP_LOG_FIELDS = ("step", "arm", "tokens", "lr", "ce", "kd", "loss", "grad_norm", "clip_threshold", "clip_coef",
                   "clipped", "finite", "run_sha256", "manifest_sha256", "lam", "grad_diagnostics", "prev_sha256")


def enforce_determinism(cfg, device) -> dict:
    """Turn on torch deterministic algorithms (an op without a deterministic version then RAISES; no warn-only) and
    require the process to run with the configured CUBLAS_WORKSPACE_CONFIG on CUDA (cuBLAS reads it when its handle is
    created, so it must be set before the process starts: it is checked, never set here)."""
    if cfg.deterministic is not True:
        raise TrainerError("non-deterministic training is not allowed")
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if torch.device(device).type == "cuda" and env != cfg.cublas_workspace:
        raise TrainerError(f"CUBLAS_WORKSPACE_CONFIG is {env!r}, the run requires {cfg.cublas_workspace!r} "
                           "(export it before the process starts)")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(), "cublas_workspace_config": env}


class TrainerError(RuntimeError):
    pass


@dataclass
class TrainConfig:
    arm: str
    lam: float = 0.5
    tau: float = 1.0
    close_id: int = 0
    close_weight: float = 1.0
    close_bce: float = 0.0
    lr: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    warmup_steps: int = 0
    total_steps: int = 100
    micro_batch: int = 1
    accum: int = 1
    max_grad_norm: float = 1.0
    seed: int = 0
    epochs: int = 1
    eval_every: int = 0
    save_every: int = 0
    adapter_filter: str = "lora_"
    autocast_bf16: bool = False
    chunk_positions: int = 1024      # LM head + loss in checkpointed chunks (0 = full logits); see example_loss_sums
    export_adapter: bool = True      # save() also writes a PEFT adapter dir for evaluation
    offload_activations: bool = False  # tensors saved for backward during the decoder forward live in host RAM
    #                                    (with reentrant checkpointing: the 64 layer inputs, 7.5 GiB bf16 at 12k)
    # student loader settings: part of the run identity, so arms loaded differently can never be paired (review
    # e146fad2 H3). tools/kd_train.py refuses a load that differs from these.
    kbit_prep: str = "lowmem"          # "lowmem" (norm/gate params only to fp32) or "peft" (prepare_model_for_kbit_training)
    placement: str = "single"          # "single" (one A30), "split2" (layer split over two A30s) or "split2h" (the same
                                       # split, loaded P2P-free through host memory; J-S2c)
    quant: str = "nf4-dq-bf16"         # NF4, double quant, bf16 compute
    lora: tuple = (16, 32, 0.0, "all-linear")   # r, alpha, dropout, target modules
    # deterministic GPU execution (owner decision 2026-10-28 after the H4 determinism diagnostic <job-id>: default-mode
    # backward kernels are non-deterministic; torch deterministic algorithms made resumed runs bit-identical at 1.14x).
    # Both settings are part of the run identity AND of the shared (pairing) hash; a non-deterministic config is refused.
    deterministic: bool = True
    cublas_workspace: str = ":4096:8"  # CUBLAS_WORKSPACE_CONFIG the process must run with (checked, not set)

    def __post_init__(self):
        if self.arm not in ARMS:
            raise TrainerError(f"arm must be one of {ARMS}")
        if self.arm == "S" and self.lam != 1.0:
            self.lam = 1.0                               # S has no teacher term by definition
        if self.arm != "S" and not 0.0 <= self.lam < 1.0:
            raise TrainerError("D1/D2 need lam in [0, 1)")
        self.betas = tuple(self.betas)
        self.lora = tuple(self.lora)
        if self.kbit_prep not in ("lowmem", "peft"):
            raise TrainerError("kbit_prep must be lowmem or peft")
        if self.placement not in ("single", "split2", "split2h"):
            raise TrainerError("placement must be single, split2 or split2h")
        if self.quant != "nf4-dq-bf16":                # the only loader tools/kd_train.py implements (review 464794f3)
            raise TrainerError("quant must be nf4-dq-bf16 (NF4, double quant, bf16 compute)")
        if self.offload_activations and self.chunk_positions <= 0:
            raise TrainerError("offload_activations needs the chunked LM head path (chunk_positions > 0)")
        if self.deterministic is not True:
            raise TrainerError("deterministic must be True: KD training runs only with deterministic GPU execution")
        if self.cublas_workspace not in DETERMINISTIC_CUBLAS:
            raise TrainerError(f"cublas_workspace must be one of {DETERMINISTIC_CUBLAS}")

    def shared_hash(self) -> str:
        """Hash of every setting that must be equal across S/D1/D2 (everything except arm and lam)."""
        d = asdict(self)
        for k in ("arm", "lam"):
            d.pop(k)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    def run_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def run_config(arm: str, hparams: dict, *, synthetic: bool = False) -> TrainConfig:
    """The ONE place a training run's TrainConfig is built from an hparams file: kd_pilot check-arms (the approved
    spec) and kd_train train (the run) both call it, so their hashes cannot drift (review 354295ca finding 7)."""
    hp = dict(hparams)
    if "autocast_bf16" in hp:
        raise TrainerError("hparams must not set autocast_bf16: real runs always train under bf16 autocast")
    if "close_id" not in hp and not synthetic:
        raise TrainerError("hparams must set close_id for a real run (</think> = 248069 for Qwen3.8)")
    close_id = hp.pop("close_id", 5)
    if not synthetic and float(hp.get("max_grad_norm", FROZEN_MAX_GRAD_NORM)) != FROZEN_MAX_GRAD_NORM:
        raise TrainerError(f"max_grad_norm is frozen at {FROZEN_MAX_GRAD_NORM} for real runs (calibration rule); "
                           f"got {hp['max_grad_norm']}")
    known = {f.name for f in __import__("dataclasses").fields(TrainConfig)} - {"arm", "close_id", "autocast_bf16"}
    unknown = sorted(set(hp) - known)
    if unknown:                                   # independent review R1 L6: a misspelt key is a refusal, not a TypeError traceback
        raise TrainerError(f"unknown hparams key(s) {unknown}; known: {sorted(known)}")
    cfg = TrainConfig(arm=arm, close_id=close_id, autocast_bf16=not synthetic, **hp)
    if not synthetic and "placement" not in hp:
        # independent review R1 M4: the default placement "single" is not a qualified real training configuration (J-S1: 12k does
        # not fit one A30); a real hparams file must state its placement
        raise TrainerError("real hparams must set placement explicitly (the qualified path is split2h)")
    return cfg


def check_matched(manifests: dict, configs: dict) -> dict:
    """The paired-design precondition: S, D1, D2 use the same ordered example ids drawn from the same pool, and the
    same shared hyper-parameters. Raises TrainerError naming the first violation."""
    arms = sorted(manifests)
    ref = manifests[arms[0]]
    for a in arms[1:]:
        m = manifests[a]
        if m["example_ids"] != ref["example_ids"]:
            raise TrainerError(f"arm {a} example ids differ from {arms[0]}")
        if m["pool_sha256"] != ref["pool_sha256"]:
            raise TrainerError(f"arm {a} drawn from a different verified pool")
    hashes = {a: configs[a].shared_hash() for a in configs}
    if len(set(hashes.values())) != 1:
        raise TrainerError(f"shared hyper-parameters differ across arms: {hashes}")
    if "D1" in configs and "D2" in configs and configs["D1"].lam != configs["D2"].lam:
        raise TrainerError("D1 and D2 must use the same lambda (only S is CE-only)")
    return {"arms": arms, "n_examples": len(ref["example_ids"]), "shared_config_sha256": next(iter(hashes.values()))}


def _cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


class DistillTrainer:
    """examples: list of {"example_id", "ids", "score_from"}; teacher(example) -> stored score record (for D1/D2)
    aligned to positions [score_from - 1, len(ids) - 2]."""

    def __init__(self, model, cfg: TrainConfig, examples, manifest: dict, out_dir, teacher=None, val_examples=None,
                 log_path=None, diagnostic_nondeterminism: bool = False, grad_diagnostics: str = "off",
                 diag_every: int = 1, cadence: dict | None = None, step_resources=None, fit_eval_examples=None,
                 diag_schema: int = DIAG_SCHEMA):
        """step_resources (Phase 5.6 C1): optional callable -> dict, called once per optimizer step right before the
        step row is written; its result is logged under "resources" together with the measured step_s (wall-clock
        and memory fields: never part of an identity or a replay comparison). fit_eval_examples: training rows whose
        IN-SAMPLE CE (and KD) validate() also logs as a "fit_eval" row (no update; not a dev estimate)."""
        self.step_resources = step_resources
        self.fit_eval = list(fit_eval_examples or [])
        self._step_seconds, self._save_seconds = [], []
        if grad_diagnostics not in GRAD_DIAGNOSTICS:
            raise TrainerError(f"grad_diagnostics must be one of {sorted(GRAD_DIAGNOSTICS)}")
        if int(diag_every) < 1:
            raise TrainerError("diag_every must be >= 1")
        self.grad_diagnostics, self.diag_every = grad_diagnostics, int(diag_every)
        if diag_schema not in DIAG_SCHEMAS:
            raise TrainerError(f"diag_schema must be one of {DIAG_SCHEMAS}")
        if diag_schema == 5 and grad_diagnostics != "full":
            raise TrainerError("diag_schema 5 (EXPERIMENTAL) needs grad_diagnostics full")
        self.diag_schema = int(diag_schema)
        # Phase 5.3 (independent review a1946c4c B12): a pilot's cadence (kd/probes.cadence_spec) is written into every
        # step, sentinel and event row, so the log describes its own cadence and the verdict never takes it on trust
        if cadence is not None and cfg.arm != "S" and (cadence.get("diag_every") != self.diag_every
                                                       or cadence.get("grad_diagnostics") != grad_diagnostics):
            raise TrainerError(f"cadence {cadence.get('name')} needs grad_diagnostics {cadence.get('grad_diagnostics')} "
                               f"every {cadence.get('diag_every')}, the trainer has {grad_diagnostics} every {diag_every}")
        self.cadence = None if cadence is None else {"cadence": cadence["name"], "cadence_sha256": cadence["sha256"],
                                                     "diag_every": self.diag_every}
        self.model, self.cfg = model, cfg
        self.examples, self.val = list(examples), list(val_examples or [])
        self.manifest = manifest
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.teacher = teacher
        if cfg.arm != "S" and teacher is None:
            raise TrainerError(f"arm {cfg.arm} needs teacher scores")
        if manifest.get("arm") not in (None, cfg.arm):
            raise TrainerError(f"dataset manifest is for arm {manifest.get('arm')}, config is {cfg.arm}")
        ids = [e["example_id"] for e in self.examples]
        if ids != manifest["example_ids"]:
            raise TrainerError("examples do not match the dataset manifest order")
        if "examples_sha256" in manifest:
            from .dataset import examples_sha256
            if examples_sha256(self.examples) != manifest["examples_sha256"]:
                raise TrainerError("example contents (ids, tokens or prompt boundary) differ from the manifest hash")
        elif manifest.get("require_content_hash", False):
            raise TrainerError("manifest has no examples_sha256")
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        bad = [n for n, _ in self.params if cfg.adapter_filter not in n]
        if bad:
            raise TrainerError(f"refusing to train non-adapter parameters (base weights must stay frozen): {bad[:5]}")
        if not self.params:
            raise TrainerError("no trainable adapter parameters")
        # diagnostic_nondeterminism: ONLY kd_train.py h4diag, which measures default-mode non-determinism on purpose;
        # its runs are never checkpointed and never compared as training results
        self._diag = bool(diagnostic_nondeterminism)
        self.determinism = None if self._diag else enforce_determinism(cfg, self.params[0][1].device)
        self.opt = torch.optim.AdamW([p for _, p in self.params], lr=cfg.lr, betas=cfg.betas,
                                     weight_decay=cfg.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: _cosine(s, cfg.warmup_steps, cfg.total_steps))
        self.step, self.epoch, self.cursor = 0, 0, 0
        self.log_path = Path(log_path) if log_path else self.out / "train_log.jsonl"
        self.offload_stats = None
        self.identity = {"run_sha256": cfg.run_hash(), "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
        if self.diag_schema != DIAG_SCHEMA:              # EXPERIMENTAL: a schema-5 log can never pass as schema 3
            self.identity["diag_schema"] = self.diag_schema
        self._prev_sha = _last_line_sha(self.log_path)       # hash chain continues across processes (resume)
        self._resumed_from = None
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)

    # -- data order ------------------------------------------------------------------------------------------
    def _order(self, epoch):
        g = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + epoch)
        return torch.randperm(len(self.examples), generator=g).tolist()

    def _next_micro(self):
        mb = []
        while len(mb) < self.cfg.micro_batch and self.epoch < self.cfg.epochs:
            order = self._order(self.epoch)
            if self.cursor >= len(order):
                self.epoch += 1
                self.cursor = 0
                if self.epoch >= self.cfg.epochs:
                    break
                continue
            mb.append(self.examples[order[self.cursor]])
            self.cursor += 1
        return mb

    # -- loss ------------------------------------------------------------------------------------------------
    def _positions(self, ex):
        a, n = int(ex["score_from"]), len(ex["ids"])
        if not 1 <= a < n:
            raise TrainerError(f"{ex['example_id']}: score_from {a} outside [1, {n})")
        return a, n

    def example_loss_sums(self, ex) -> dict:
        """Sums over the example's response positions (normalised by the caller).

        With chunk_positions > 0 the decoder runs once and the LM head + losses run over position chunks under
        activation checkpointing, so at most one chunk of (positions x 248,320) logits exists at a time, in the
        forward and in the backward pass. At 12k tokens the full logits would be ~6 GiB bf16 (12 GiB fp32 inside
        the loss) on top of the NF4 27B model. The chunked and full paths give the same sums (tested)."""
        a, n = self._positions(ex)
        ids = torch.tensor([ex["ids"]]).to(self._dev())
        tgt = torch.tensor(ex["ids"][a:])           # host copy: chunks go host -> logits device (never GPU -> GPU)
        rec = None
        if self.cfg.arm != "S":
            rec = self.teacher(ex)
            pos = rec["positions"].long()
            if pos.numel() != n - a or not torch.equal(pos.cpu(), torch.arange(a - 1, n - 1)):
                raise TrainerError(f"{ex['example_id']}: teacher scores not aligned to response positions "
                                   "(the position vector must be exactly score_from-1 .. len-2, in order)")
        ctx = torch.autocast("cuda" if ids.is_cuda else "cpu", dtype=torch.bfloat16, enabled=self.cfg.autocast_bf16)
        cfg = self.cfg

        def sums(logits, sl):
            t = tgt[sl].to(logits.device)        # split2: logits on cuda:1; direct GPU-to-GPU copies are corrupt (p2p.py)
            w = torch.ones(t.numel(), device=logits.device)
            if cfg.close_weight != 1.0:
                w = torch.where(t == cfg.close_id, torch.full_like(w, cfg.close_weight), w)
            parts = [L.ce_sum(logits, t, w)]
            if rec is not None:
                dev = logits.device
                parts.append(L.kl_buckets_sum(logits, rec["topk_ids"][sl].to(dev), rec["topk_logp"][sl].to(dev),
                                              rec["p_close"][sl].to(dev), cfg.close_id, tau=cfg.tau))
                parts.append(L.close_bce_sum(logits, rec["p_close"][sl].to(dev), cfg.close_id) if cfg.close_bce
                             else logits.new_zeros((), dtype=torch.float32))
            return torch.stack([p.float() for p in parts])

        if cfg.chunk_positions <= 0:
            with ctx:
                logits = self.model(input_ids=ids).logits[0, a - 1:n - 1]
            tot = sums(logits, slice(0, n - a))
        else:
            from torch.utils.checkpoint import checkpoint
            base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            head = base.get_output_embeddings()
            off = ActivationOffload() if cfg.offload_activations and torch.is_grad_enabled() else None
            with ctx, (off if off is not None else _nullcontext()):
                h = base.get_decoder()(input_ids=ids).last_hidden_state[0, a - 1:n - 1]
            if off is not None:
                self.offload_stats = off.stats()
            tot = None
            for c0 in range(0, n - a, cfg.chunk_positions):
                sl = slice(c0, min(n - a, c0 + cfg.chunk_positions))

                def run(hc, sl=sl):
                    with ctx:
                        lg = head(hc)
                    return sums(lg, sl)
                part = checkpoint(run, h[sl], use_reentrant=False) if torch.is_grad_enabled() else run(h[sl])
                tot = part if tot is None else tot + part
        out = {"ce": tot[0], "tokens": n - a}
        if rec is not None:
            out["kd"] = tot[1]
            out["record"] = rec                      # the record this loss used (probes hash it: independent review a1946c4c B7)
            if cfg.close_bce:
                out["close_bce"] = tot[2]
        return out

    def _dev(self):
        return next(p for _, p in self.params).device

    def _combine(self, sums, tokens):
        lam = self.cfg.lam
        loss = lam * sums["ce"] / tokens
        if self.cfg.arm != "S":
            loss = loss + (1 - lam) * sums["kd"] / tokens
            if self.cfg.close_bce:
                loss = loss + self.cfg.close_bce * sums["close_bce"] / tokens
        return loss

    # -- one optimizer step -------------------------------------------------------------------------------------
    def train_step(self) -> dict | None:
        if not self._diag and not (torch.are_deterministic_algorithms_enabled()
                                   and not torch.is_deterministic_algorithms_warn_only_enabled()):
            raise TrainerError("deterministic algorithms were turned off after the trainer was built: refusing to step")
        t_step = time.time()
        micro = [self._next_micro() for _ in range(self.cfg.accum)]
        micro = [m for m in micro if m]
        if not micro:
            return None
        tokens = sum(len(e["ids"]) - int(e["score_from"]) for m in micro for e in m)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        agg = {"ce": 0.0, "kd": 0.0, "close_bce": 0.0}
        for m in micro:
            sums = {"ce": 0.0, "kd": 0.0, "close_bce": 0.0}
            for ex in m:
                s = self.example_loss_sums(ex)
                for k in sums:
                    if k in s:
                        sums[k] = sums[k] + s[k]
            loss = self._combine(sums, tokens)
            loss.backward()
            for k in agg:
                agg[k] += float(sums[k].detach()) if torch.is_tensor(sums[k]) else sums[k]
        grads = [p.grad for _, p in self.params if p.grad is not None]
        if not grads:
            raise TrainerError("no gradient reached the adapter")
        lam, c = self.cfg.lam, self.cfg.max_grad_norm
        terms = {"ce": agg["ce"] / tokens, "kd": agg["kd"] / tokens}
        terms["loss"] = lam * terms["ce"] + (1 - lam) * terms["kd"] + self.cfg.close_bce * agg["close_bce"] / tokens
        gnorm = grad_norm_host([p for _, p in self.params])
        finite = {"ce": math.isfinite(terms["ce"]), "kd": math.isfinite(terms["kd"]),
                  "loss": math.isfinite(terms["loss"]), "grad_norm": math.isfinite(gnorm)}
        base = {"step": self.step + 1, "epoch": self.epoch, "arm": self.cfg.arm, "tokens": tokens, "lam": lam,
                # realized exposures (independent review R1 R3): which examples this update actually trained on
                "example_ids": [e["example_id"] for m in micro for e in m],
                "clip_threshold": c, "grad_diagnostics": self.grad_diagnostics, **(self.cadence or {}), **self.identity}
        if not all(finite.values()):
            err = self._nonfinite_error(agg, tokens)
            # recorded BEFORE the fail-stop; nothing is stepped (non-finite values are logged as strings)
            self._log(dict(base, event="nonfinite", finite=finite, grad_norm=_num(gnorm),
                           **{k: _num(v) for k, v in terms.items()}, nonfinite_diag=_jsonable(err.diag)))
            raise err
        due = self._diag_due()
        diag = self._grad_decomposition(micro, tokens) if due else None
        bad = diag_problem(diag, self.grad_diagnostics) if diag is not None else None
        if bad:
            # unreliable or non-finite measurement: recorded, then fail-stop BEFORE the update (independent review 92b6abc9 H2)
            self._log(dict(base, event="diag_invalid", reason=bad, grad_norm=_num(gnorm),
                           **{k: _num(v) for k, v in terms.items()}, diag=diag))
            raise TrainerError(f"step {self.step + 1}: gradient diagnostics unreliable ({bad}); no update applied")
        gnorm = clip_grad_norm_host([p for _, p in self.params], c, total=gnorm)
        coef = min(1.0, c / (gnorm + 1e-6))                  # exactly the coefficient clip_grad_norm_host applied
        lr = self.sched.get_last_lr()[0]
        self.opt.step()
        self.sched.step()
        self.step += 1
        rec = dict(base, lr=lr, grad_norm=gnorm, clip_coef=coef, clipped=coef < 1.0, finite=finite, **terms)
        if diag is not None:
            rec.update(diag)
        if self._resumed_from is not None:
            rec["resumed_from"], self._resumed_from = self._resumed_from, None
        if self.cadence is not None:                 # per-step record of what was measured and checked (B12)
            rec["diag_status"] = self._diag_status(due, diag)
            rec["safety_checks"] = {"deterministic": not self._diag, "finite": True, "clip_frozen":
                                    c == FROZEN_MAX_GRAD_NORM, "diagnostics": rec["diag_status"]}
        if self.step_resources is not None:
            res = dict(self.step_resources() or {})
            res["step_s"] = round(time.time() - t_step, 3)
            rec["resources"] = res
        self._step_seconds.append(time.time() - t_step)
        self._log(rec)
        return rec

    def _diag_status(self, due: bool, diag) -> str:
        if diag is not None:
            return "verified" if diag.get("grad_diag_verified") else "measured_unverified"
        if self.cfg.arm == "S":
            return "skipped:arm_S_has_no_teacher_term"
        if self.grad_diagnostics == "off":
            return "skipped:diagnostics_off"
        if self.cfg.lam <= 0.0:
            return "skipped:lam_0"
        return f"skipped:not_on_cadence(every {self.diag_every})"

    # -- per-term gradient decomposition (diagnostics only; never changes the update) ---------------------------
    def _diag_due(self) -> bool:
        return (self.grad_diagnostics != "off" and self.cfg.arm != "S" and self.cfg.lam > 0.0
                and (self.step + 1) % self.diag_every == 0)

    def _term_grads(self, micro, tokens, which: str, scale: float = 1.0) -> list:
        """Host copies (float64) of the adapter gradient of one loss term alone, per token over the whole step:
        "ce" = CE / tokens; "teacher" = (KL_b + close_bce / (1 - lam) * BCE) / tokens. scale != 1: the loss is
        multiplied by scale and the host gradient divided by it (the round-off reference; same value in real
        arithmetic)."""
        self.opt.zero_grad(set_to_none=True)
        lam = self.cfg.lam
        for m in micro:
            sums = {"ce": 0.0, "kd": 0.0, "close_bce": 0.0}
            for ex in m:
                s = self.example_loss_sums(ex)
                for k in sums:
                    if k in s:
                        sums[k] = sums[k] + s[k]
            if which == "ce":
                loss = sums["ce"] / tokens
            else:
                loss = sums["kd"] / tokens
                if self.cfg.close_bce:
                    loss = loss + self.cfg.close_bce / (1 - lam) * sums["close_bce"] / tokens
            (loss * scale if scale != 1.0 else loss).backward()
        return [torch.zeros(p.shape, dtype=torch.float64) if p.grad is None
                else p.grad.detach().to("cpu", torch.float64) / scale for _, p in self.params]

    def _grad_decomposition(self, micro, tokens) -> dict:
        lam, mode = self.cfg.lam, self.grad_diagnostics
        saved = [None if p.grad is None else p.grad.detach().to("cpu", copy=True) for _, p in self.params]
        rng = (torch.get_rng_state(), random.getstate(),
               torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        t0 = time.time()
        try:
            g_ce = self._term_grads(micro, tokens, "ce")
            g_tot = [torch.zeros(p.shape, dtype=torch.float64) if s is None else s.to(torch.float64)
                     for s, (_, p) in zip(saved, self.params)]
            if mode == "full":
                g_t = self._term_grads(micro, tokens, "teacher")
                g_ref = self._term_grads(micro, tokens, "ce", scale=NOISE_REF_SCALE)
            else:
                g_t = [(t - lam * a) / (1 - lam) for t, a in zip(g_tot, g_ce)]
        finally:                                             # exact restore: the optimizer sees the original gradients
            for (_, p), s in zip(self.params, saved):
                p.grad = None if s is None else s.to(p.device)
            torch.set_rng_state(rng[0])
            random.setstate(rng[1])
            if rng[2] is not None:
                torch.cuda.set_rng_state_all(rng[2])
        a = math.sqrt(sum(float((x * x).sum()) for x in g_ce))
        b = math.sqrt(sum(float((x * x).sum()) for x in g_t))
        ab = sum(float((x * y).sum()) for x, y in zip(g_ce, g_t))
        out = {"grad_norm_ce": a, "grad_norm_teacher": b,
               "grad_ratio_raw": b / a if a > 0 else None,
               "grad_ratio_weighted": (1 - lam) * b / (lam * a) if a > 0 else None,
               "grad_cos": ab / (a * b) if a > 0 and b > 0 else None,
               "grad_diag_extra_passes": GRAD_DIAGNOSTICS[mode], "grad_diag_seconds": round(time.time() - t0, 4)}
        if mode == "full":
            tot = math.sqrt(sum(float((t * t).sum()) for t in g_tot))
            res = math.sqrt(sum(float(((lam * x + (1 - lam) * y - t) ** 2).sum()) for x, y, t in zip(g_ce, g_t, g_tot)))
            out["grad_selfcheck_rel"] = res / tot if tot > 0 else None
            out["grad_selfcheck_teacher_rel"] = res / ((1 - lam) * b) if b > 0 else None
            out.update(noise_reference(res, a, b, tot, lam,
                                       math.sqrt(sum(float(((r - x) ** 2).sum()) for r, x in zip(g_ref, g_ce)))))
        if mode == "full" and self.diag_schema == 5:      # EXPERIMENTAL schema 5 (BKall): extra realisations
            out.update(self._schema5(micro, tokens, saved, rng, g_ce, g_t, g_ref, g_tot, a, b, tot, res, out))
        out["grad_diag_finite"] = all(v is None or math.isfinite(v) for k, v in out.items()
                                      if k.startswith("grad_") and isinstance(v, float))
        out["grad_diag_verified"] = mode == "full" and diag_problem(out, mode) is None
        return out

    def _total_grads(self, micro, tokens, scale: float) -> list:
        """EXPERIMENTAL schema 5: host copies (float64) of the gradient of the applied total loss (train_step's
        _combine), the loss multiplied by scale and the gradient divided by it (a fresh round-off realisation)."""
        self.opt.zero_grad(set_to_none=True)
        for m in micro:
            sums = {"ce": 0.0, "kd": 0.0, "close_bce": 0.0}
            for ex in m:
                s = self.example_loss_sums(ex)
                for k in sums:
                    if k in s:
                        sums[k] = sums[k] + s[k]
            (self._combine(sums, tokens) * scale).backward()
        return [torch.zeros(p.shape, dtype=torch.float64) if p.grad is None
                else p.grad.detach().to("cpu", torch.float64) / scale for _, p in self.params]

    def _schema5(self, micro, tokens, saved, rng, g_ce, g_t, g_ref, g_tot, a, b, tot, res, base) -> dict:
        """EXPERIMENTAL (amendment B, BKall; kd/diag_schema5.py). Realisation 0 is the step's own passes (CE, teacher,
        the APPLIED total); realisation 1 reuses the round-off reference pass as its CE pass (scale 3), as G_B did;
        realisation j >= 1 runs the teacher and total passes (and, j >= 2, the CE pass) at loss scale 2j + 1. K is
        chosen BEFORE any extra pass from K = 1 quantities (lazy K). Gradients and every RNG are restored exactly
        afterwards, so the update stays bit-identical. Every input of diag_schema5.problem is logged, so the decision
        can be re-scored from the log alone."""
        raise TrainerError("diag schema 5 is not part of the portfolio export")
        S5 = None  # noqa: F841  (unreachable in the export)
        lam = self.cfg.lam
        sq = lambda g: math.sqrt(sum(float((x * x).sum()) for x in g))          # noqa: E731
        ref_diff = sq([r - x for r, x in zip(g_ref, g_ce)])
        delta = ref_diff / (math.sqrt(2.0) * a) if a > 0 else None
        ks = S5.ks_for(tokens)                             # long rows: K <= 2, as G_B measured (independent review change 1)
        out = {"grad_diag_schema": 5, "grad_s5_lam": lam, "grad_s5_a": a, "grad_s5_t": tot, "grad_s5_res1": res,
               "grad_s5_b1": b, "grad_s5_delta": delta, "grad_s5_k": None, "grad_s5_bk": None, "grad_s5_tk": None,
               "grad_s5_resk": None, "grad_s5_extra_passes": 0, "grad_s5_ks": list(ks)}
        if not (delta and delta > 0 and b > 0 and tot > 0):
            return out                                     # diag_problem fails closed on the missing inputs
        k = S5.choose_k(lam, a, b, tot, delta, ks)
        out["grad_s5_k"] = k
        out["grad_s5_rho1"] = S5.pred_k(lam, a, b, tot, delta, 1) / ((1 - lam) * b)
        if k is None:
            return out
        if k == 1:
            bk, tk, rk = b, tot, res
        else:
            def reset():
                torch.set_rng_state(rng[0])
                random.setstate(rng[1])
                if rng[2] is not None:
                    torch.cuda.set_rng_state_all(rng[2])
            acc = {"ce": [x + y for x, y in zip(g_ce, g_ref)], "te": [x.clone() for x in g_t],
                   "mx": [x.clone() for x in g_tot]}
            n = 0
            try:
                for j in range(1, k):
                    sc = float(2 * j + 1)
                    passes = (("te", "teacher"), ("mx", None)) if j == 1 else (("ce", "ce"), ("te", "teacher"),
                                                                               ("mx", None))
                    for key, which in passes:
                        reset()
                        g = (self._total_grads(micro, tokens, sc) if which is None
                             else self._term_grads(micro, tokens, which, scale=sc))
                        for x, y in zip(acc[key], g):
                            x += y
                        del g                              # one pass copy alive at a time (independent review change 2)
                        n += 1
            finally:                                       # exact restore, as the schema-3 passes do
                for (_, p), s in zip(self.params, saved):
                    p.grad = None if s is None else s.to(p.device)
                reset()
            for v in acc.values():                         # the K-means, in place (independent review change 2)
                for x in v:
                    x /= k
            bk, tk = sq(acc["te"]), sq(acc["mx"])
            rk = math.sqrt(sum(float(((lam * x + (1 - lam) * y - t) ** 2).sum())
                               for x, y, t in zip(acc["ce"], acc["te"], acc["mx"])))
            del acc
            out["grad_s5_extra_passes"] = n
        out.update(grad_s5_bk=bk, grad_s5_tk=tk, grad_s5_resk=rk,
                   grad_diag_extra_passes=base["grad_diag_extra_passes"] + out["grad_s5_extra_passes"])
        p1, pk = S5.pred_k(lam, a, b, tot, delta, 1), S5.pred_k(lam, a, bk, tot, delta, k)
        out["grad_s5_q1"] = res / p1 if p1 > 0 else None
        out["grad_s5_qk"] = rk / pk if pk > 0 else None
        out["grad_s5_q_ratio"] = (out["grad_s5_qk"] / out["grad_s5_q1"]) if out["grad_s5_q1"] else None
        inputs = schema5_inputs(out)
        out["grad_s5_util"] = S5.utilisation(*inputs) if S5.problem(*inputs) is None else None
        return out

    def _nonfinite_error(self, agg, tokens) -> TrainerError:
        """Where a non-finite gradient comes from (loss already non-finite? which device / layers?), attached to the
        error as .diag so a fail-stopped memtest records it (J-S2a <job-id>: 12k split2 step 0)."""
        bad, per_dev, n_by_dev = [], {}, {}
        for name, p in self.params:
            dev = str(p.device)
            n_by_dev[dev] = n_by_dev.get(dev, 0) + 1
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                per_dev[dev] = per_dev.get(dev, 0) + 1
                if len(bad) < 12:
                    g = p.grad.float()
                    bad.append({"param": name, "device": dev, "nan": int(torch.isnan(g).sum()),
                                "inf": int(torch.isinf(g).sum()), "numel": g.numel()})
        e = TrainerError(f"non-finite gradient norm at step {self.step}")
        e.diag = {"step": self.step, "tokens": tokens,
                  "loss_sums_finite": {k: math.isfinite(v) for k, v in agg.items()}, "loss_sums": agg,
                  "nonfinite_params_by_device": per_dev, "params_by_device": n_by_dev,
                  "n_nonfinite_params": sum(per_dev.values()), "first_nonfinite": bad}
        return e

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        tot = {"ce": 0.0, "kd": 0.0, "tokens": 0, "p_close_at_stop": []}
        by_kind = {}
        for ex in self.val:
            s = self.example_loss_sums(ex)
            tot["ce"] += float(s["ce"])
            tot["kd"] += float(s.get("kd", 0.0))
            tot["tokens"] += s["tokens"]
            if ex.get("close_pos") is not None:              # student's p(</think>) at the verified stop
                ids = torch.tensor([ex["ids"][:ex["close_pos"]]]).to(self._dev())
                lp = torch.log_softmax(self.model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1)
                tot["p_close_at_stop"].append(float(lp[self.cfg.close_id].exp()))
                by_kind.setdefault(ex.get("stop_kind", "unknown"), []).append(tot["p_close_at_stop"][-1])
        t = max(1, tot["tokens"])
        rec = {"step": self.step, "val_ce": tot["ce"] / t, "val_kd": tot["kd"] / t, "val_tokens": tot["tokens"],
               "val_p_close_at_stop_mean": (sum(tot["p_close_at_stop"]) / len(tot["p_close_at_stop"])
                                            if tot["p_close_at_stop"] else None),
               # independent review R1 L5: a budget row's close position is a synthetic closure the student never emitted, so the
               # pooled mean mixes two quantities; report per stop kind (diagnostic only, not an acceptance input)
               "val_p_close_at_stop_by_kind": {k: sum(v) / len(v) for k, v in sorted(by_kind.items())},
               **(self.cadence or {}),
               **self.identity}            # dev rows carry the run identity (independent review 480fa7d1 F7)
        self._log(rec)
        if self.fit_eval:
            self.validate_fit()
        return rec

    @torch.no_grad()
    def validate_fit(self) -> dict:
        """In-sample CE / KD per response token on fit_eval_examples (training rows; no update). Logged as an
        "event": "fit_eval" row: an engineering check that the loss moves, NOT a held-out or dev estimate."""
        self.model.eval()
        ce = kd = 0.0
        tok = 0
        for ex in self.fit_eval:
            s = self.example_loss_sums(ex)
            ce += float(s["ce"])
            kd += float(s.get("kd", 0.0))
            tok += s["tokens"]
        t = max(1, tok)
        rec = {"event": "fit_eval", "step": self.step, "fit_eval_ce": ce / t, "fit_eval_kd": kd / t,
               "fit_eval_tokens": tok, "fit_eval_examples": len(self.fit_eval), "in_sample": True,
               **(self.cadence or {}), **self.identity}
        self._log(rec)
        return rec

    def fit(self, max_steps=None, monitor=None, sentinel=None, deadline: float | None = None,
            eval_at_start: bool = False) -> list:
        """monitor (e.g. calibration.PilotMonitor): on_step(row) / on_dev(step, val_ce) return a stop reason or None;
        a reason is logged as a "calibration_stop" event and raises CalibrationStop (online stop, independent review 92b6abc9 H1).
        sentinel (kd/probes.SentinelProbe, Phase 5.2): the frozen sentinel set is probed, without an update, at its
        steps (step 0 = before the first update, once per log) after that step's dev check; each check is a
        "sentinel" log row, passed to monitor.on_sentinel. An invalid probe logs "sentinel_invalid" and fail-stops.
        deadline (Phase 5.6 C1; unix seconds): wall-time guard. Before each step, if the slowest step so far plus
        the slowest save would end after the deadline, the current state is checkpointed, a "wall_time_stop" event
        is logged and WallTimeStop is raised, so the allocation never ends mid-step without a resumable checkpoint.
        eval_at_start: the step-0 dev / in-sample check (once per log), when the run starts at step 0."""
        hist = []
        limit = self.cfg.total_steps if max_steps is None else min(self.cfg.total_steps, max_steps)
        if self.step == 0 and not self._diag:
            # Phase 5.6 defect fix: this guard applied only to sentinel (pilot D1/D2) runs. Any run at step 0 over a
            # log that already holds steps (an attempt killed before its first checkpoint) appended a second step 1
            # and failed verify_train_log only AFTER all its compute; a foreign identity's rows were inherited.
            rows = [r for _, r in _chain(self.log_path)] if self.log_path.is_file() else []
            foreign = [r for r in rows if "run_sha256" in r and (r["run_sha256"], r.get("manifest_sha256")) !=
                       (self.identity["run_sha256"], self.identity["manifest_sha256"])]
            if foreign:
                # rows of another configuration in this dir (e.g. an attempt killed after its step-0 sentinel):
                # never inherit its baseline (independent review a1946c4c B2)
                raise TrainerError(f"{self.log_path} holds rows of another run identity: use a fresh dir")
            if any("grad_norm" in r and "event" not in r for r in rows):
                # a run at step 0 over a log that already holds steps (no usable checkpoint): refuse before any
                # compute instead of failing verify_train_log at the end (independent review 527d0882 F2-5)
                raise TrainerError(f"{self.log_path} already holds step rows but the run is at step 0: use a fresh dir "
                                   "(or resume(restart=True), which sets the stale log aside)")
            if eval_at_start and not any(("val_ce" in r or r.get("event") == "fit_eval") and r.get("step") == 0
                                         for r in rows):
                if self.val:
                    v = self.validate()
                    if monitor is not None and getattr(monitor, "dev", None) is not None and 0 not in monitor.dev:
                        monitor.dev[0] = v["val_ce"]
                elif self.fit_eval:
                    self.validate_fit()
            if sentinel is not None and sentinel.due(0) and not self._logged_sentinel(0, sentinel.sha256):
                self._sentinel(sentinel, monitor)
        while self.step < limit:
            if deadline is not None and self._step_seconds:
                need = max(self._step_seconds) + (max(self._save_seconds) if self._save_seconds else 0.0)
                if time.time() + need > deadline:
                    self._wall_stop(deadline, need)
            r = self.train_step()
            if r is None:
                break
            hist.append(r)
            if monitor is not None:
                self._stop_if(monitor.on_step(r))
            if self.cfg.eval_every and self.step % self.cfg.eval_every == 0 and self.val:
                v = self.validate()
                if monitor is not None:
                    self._stop_if(monitor.on_dev(self.step, v["val_ce"]))
            elif self.cfg.eval_every and self.step % self.cfg.eval_every == 0 and self.fit_eval:
                self.validate_fit()
            if sentinel is not None and sentinel.due(self.step):
                self._sentinel(sentinel, monitor)
            if self.cfg.save_every and self.step % self.cfg.save_every == 0:
                self.save()
        return hist

    def _wall_stop(self, deadline: float, need: float):
        """Wall-time guard: checkpoint the current (already logged) state, record why, stop."""
        path = self.save()
        self._log({"event": "wall_time_stop", "step": self.step, "deadline": deadline,
                   "seconds_left": round(deadline - time.time(), 1), "next_step_needs_s": round(need, 1),
                   "checkpoint": path.name, **(self.cadence or {}), **self.identity})
        raise WallTimeStop(f"wall-time guard at step {self.step}: {round(deadline - time.time())} s left, the next "
                           f"step needs ~{round(need)} s; checkpoint {path.name} written (resume to continue)")

    def _sentinel(self, sentinel, monitor):
        try:
            row = sentinel.run(self)
        except Exception as e:  # noqa: BLE001 - ProbeError, StoreError, TeacherNumericsError...: recorded, then fail-stop
            self._log({"event": "sentinel_invalid", "step": self.step, "reason": f"{type(e).__name__}: {e}",
                       "sentinel_sha256": sentinel.sha256, "row": getattr(e, "row", None), **(self.cadence or {}),
                       **self.identity})
            raise TrainerError(f"step {self.step}: sentinel check invalid ({e})") from None
        self._log(dict(row, **(self.cadence or {}), **self.identity))
        if monitor is not None and hasattr(monitor, "on_sentinel"):
            self._stop_if(monitor.on_sentinel(self.step, row))
        return row

    def _logged_sentinel(self, step, sha256=None) -> bool:
        return self.log_path.is_file() and any(r.get("event") == "sentinel" and r.get("step") == step
                                               and (sha256 is None or r.get("sentinel_sha256") == sha256)
                                               and r.get("run_sha256") == self.identity["run_sha256"]
                                               and r.get("manifest_sha256") == self.identity["manifest_sha256"]
                                               for _, r in _chain(self.log_path))

    def _stop_if(self, reason):
        if reason:
            self._log({"event": "calibration_stop", "at_step": self.step, "reason": reason, **(self.cadence or {}),
                       **self.identity})
            raise CalibrationStop(f"calibration stop at step {self.step}: {reason}")

    # -- checkpointing -----------------------------------------------------------------------------------------
    def _log(self, rec):
        rec = _sanitize(dict(rec, time=time.time(), prev_sha256=self._prev_sha))   # NaN / inf -> strings (strict JSON)
        line = json.dumps(rec, sort_keys=True, allow_nan=False)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
        self._prev_sha = hashlib.sha256(line.encode()).hexdigest()

    def save(self, path=None) -> Path:
        """Durable checkpoint: write to a temporary file, fsync, rename, fsync the directory, record its sha256 in a
        sidecar, then atomically replace LATEST (also fsynced). Older checkpoints stay as fallbacks."""
        t_save = time.time()
        path = Path(path) if path else self.out / f"ckpt-step{self.step:06d}.pt"
        state = {"adapter": {n: p.detach().cpu().clone() for n, p in self.params},
                 "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
                 "step": self.step, "epoch": self.epoch, "cursor": self.cursor, "identity": self.identity,
                 "config": asdict(self.cfg), "log_head": self._prev_sha,     # the log line this state follows (H3)
                 "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                         "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        _fsync_file(tmp)
        os.replace(tmp, path)
        digest = _sha256(path)
        _atomic_write(path.with_suffix(".pt.sha256"), digest + "\n")
        _atomic_write(self.out / "LATEST", path.name + "\n")
        if self.cfg.export_adapter and hasattr(self.model, "peft_config"):
            self.export_adapter(self.out / f"adapter-step{self.step:06d}")
        self._save_seconds.append(time.time() - t_save)
        self.last_saved_step = self.step
        return path

    def save_final(self) -> Path:
        """The end-of-run checkpoint, written only if fit() has not already saved this step (independent review R1 L7: with
        save_every dividing total_steps the final checkpoint and adapter dir were written twice)."""
        if getattr(self, "last_saved_step", None) == self.step:
            return self.out / f"ckpt-step{self.step:06d}.pt"
        return self.save()

    def export_adapter(self, out_dir) -> Path:
        """Standard PEFT adapter directory (adapter_config.json + adapter_model.safetensors) for evaluation with
        PeftModel.from_pretrained on the same frozen base; adapter tensors only."""
        out_dir = Path(out_dir)
        self.model.save_pretrained(str(out_dir))
        (out_dir / "KD_IDENTITY.json").write_text(json.dumps({"step": self.step, "arm": self.cfg.arm,
                                                              **self.identity}, indent=1))
        return out_dir

    def _candidates(self):
        latest = self.out / "LATEST"
        names = []
        if latest.exists():
            names.append(latest.read_text().strip())
        names += sorted((p.name for p in self.out.glob("ckpt-step*.pt")), reverse=True)
        seen, out = set(), []
        for n in names:
            if n and n not in seen:
                seen.add(n)
                out.append(self.out / n)
        return out

    def resume(self, path=None, restart: bool = False) -> int:
        """Restore from `path`, else from LATEST, else from the newest checkpoint whose sha256 sidecar verifies.
        A corrupt or unverifiable newest checkpoint falls back to an older one (logged); a run-identity mismatch
        is always refused."""
        cands = [Path(path)] if path else self._candidates()
        state, used, skipped = None, None, []
        for c in cands:
            side = c.with_suffix(".pt.sha256")
            if not c.is_file() or not side.is_file() or _sha256(c) != side.read_text().strip():
                skipped.append(c.name)
                continue
            try:
                state = torch.load(c, weights_only=False)
                used = c
                break
            except Exception as e:  # noqa: BLE001 - a truncated or corrupt file: try the next one
                skipped.append(f"{c.name} ({type(e).__name__})")
        if state is None:
            if path is not None:
                raise TrainerError(f"checkpoint {path} missing, corrupt or without a matching sha256 sidecar")
            if skipped and not restart:
                # an existing run with no usable checkpoint is NOT a fresh run (review 9e1c3a35 N6)
                raise TrainerError(f"run dir {self.out} has checkpoints but none verifies ({skipped}); "
                                   "pass restart=True (--restart) to start over deliberately")
            if restart and self.log_path.is_file() and any(
                    "grad_norm" in r and "event" not in r for _, r in _chain(self.log_path)):
                # Phase 5.6 defect fix: a deliberate restart used to append a new step 1 to the old log, which could
                # never verify (found only after all the compute). The stale log is kept, renamed, never deleted.
                n = len(list(self.out.glob("train_log.abandoned-*.jsonl")))
                aside = self.out / f"train_log.abandoned-{n:02d}.jsonl"
                os.replace(self.log_path, aside)
                self._prev_sha = None
                self._log({"event": "restart_stale_log_set_aside", "abandoned_log": aside.name,
                           "abandoned_log_sha256": _sha256(aside), "skipped": skipped, **self.identity})
            elif skipped:
                self._log({"event": "resume_none_valid_restart", "skipped": skipped, **self.identity})
            return 0
        if skipped:
            self._log({"event": "resume_fallback", "used": used.name, "skipped": skipped, **self.identity})
        if state["identity"] != self.identity:
            raise TrainerError(f"resume refused: run identity differs ({state['identity']} vs {self.identity})")
        # the history this run continues must be intact (independent review 92b6abc9 H3). Only for its OWN checkpoints: a recovery
        # from another run's checkpoint (H4 phase B, h4diag restores; never training results) starts its own log.
        if self.log_path.is_file() and used.resolve().parent == self.out.resolve() and not self._diag:
            verify_train_log(self.log_path, self.identity)
            head = state.get("log_head")
            if head is not None and head not in {h for h, _ in _chain(self.log_path)}:
                raise TrainerError("resume refused: the checkpoint's log head is not in this run's train_log")
        names = {n for n, _ in self.params}
        if set(state["adapter"]) != names:
            raise TrainerError("resume refused: adapter parameter names differ")
        with torch.no_grad():
            for n, p in self.params:
                p.copy_(state["adapter"][n].to(p.device))
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        self.step, self.epoch, self.cursor = state["step"], state["epoch"], state["cursor"]
        torch.set_rng_state(state["rng"]["torch"])
        random.setstate(state["rng"]["python"])
        if state["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        self._resumed_from = self.step                       # marked on the next step row (verify_train_log)
        self.last_saved_step = self.step                     # this state is already on disk
        return self.step


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def grad_norm_host(params) -> float:
    """L2 norm of all gradients; the per-device norms are combined on the host (no GPU-to-GPU copy, kd/p2p.py)."""
    by_dev = {}
    for p in params:
        if p.grad is not None:
            by_dev.setdefault(p.grad.device, []).append(p.grad)
    sq = 0.0
    for gs in by_dev.values():
        n = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs]))
        sq += float(n) ** 2
    return math.sqrt(sq)


def clip_grad_norm_host(params, max_norm: float, total: float | None = None) -> float:
    """torch.nn.utils.clip_grad_norm_ (L2, eps 1e-6, coefficient clamped to 1), but the per-device norms are combined
    on the host, so parameters spread over two GPUs never need a GPU-to-GPU copy (split2; see kd/p2p.py). `total`:
    the norm of exactly these gradients when the caller already computed it."""
    grads = [p.grad for p in params if p.grad is not None]
    total = grad_norm_host(params) if total is None else total
    coef = min(1.0, max_norm / (total + 1e-6)) if math.isfinite(total) else 1.0
    if coef < 1.0:
        for g in grads:
            g.mul_(coef)
    return total


class ActivationOffload(torch.autograd.graph.saved_tensors_hooks):
    """Tensors autograd saves for backward are moved to (pinned) host memory and brought back on use; CPU tensors
    stay where they are. Exact: values round-trip unchanged. With reentrant gradient checkpointing the saved
    tensors of the decoder forward are the checkpointed layer inputs, so device memory no longer grows with
    layers x sequence length (64 x 12,288 x 5,120 bf16 = 7.5 GiB on the 27B student). Non-reentrant checkpointing
    keeps the inputs referenced by its recompute closure, so offload needs use_reentrant=True (kd_train.py)."""

    def __init__(self):
        self.n, self.bytes, self.moved = 0, 0, 0

        def pack(t):
            self.n += 1
            nb = t.numel() * t.element_size()
            self.bytes += nb
            if t.device.type == "cpu":
                return (None, t)
            self.moved += nb
            c = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=True)
            c.copy_(t, non_blocking=False)
            return (t.device, c)

        def unpack(p):
            dev, c = p
            # synchronous: with split2 the saved tensor may belong to cuda:1 while cuda:0 is current; the asynchronous
            # copy produced garbage there (J-S2a <job-id> non-finite grad at 12k, <job-id> device-side assert at 8k).
            return c if dev is None else c.to(dev, non_blocking=False)
        super().__init__(pack, unpack)

    def stats(self) -> dict:
        return {"saved_tensors": self.n, "saved_gib": round(self.bytes / 2**30, 4),
                "moved_to_host_gib": round(self.moved / 2**30, 4)}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fsync_file(path) -> None:
    with open(path, "rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(d) -> None:
    """Directory fsync for durable renames. Only "not supported on this file system / platform" is tolerated;
    a real I/O error propagates (review 9e1c3a35 N6)."""
    import errno
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    finally:
        os.close(fd)


def _atomic_write(path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


# ---- train_log integrity (Phase 5.1) --------------------------------------------------------------------------
def _num(x):
    """A loggable number: finite floats as they are, NaN / inf as strings (the log is strict JSON)."""
    x = float(x)
    return x if math.isfinite(x) else str(x)


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str, allow_nan=True).replace("NaN", '"nan"')
                      .replace("-Infinity", '"-inf"').replace("Infinity", '"inf"'))


def _last_line_sha(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    lines = [x for x in p.read_text().split("\n") if x.strip()]
    return hashlib.sha256(lines[-1].encode()).hexdigest() if lines else None


class LogIntegrityError(TrainerError):
    pass


class CalibrationStop(TrainerError):
    pass


class WallTimeStop(TrainerError):
    """The wall-time guard stopped the run at a step boundary after writing a resumable checkpoint."""


def _sanitize(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def noise_reference(res: float, a: float, b: float, tot: float, lam: float, ref_diff: float) -> dict:
    """The round-off reference of a full decomposition (module doc). ref_diff = ||g_ref - g_ce||, two independent
    round-off realisations of g_ce, so the per-pass relative round-off is delta = ref_diff / (sqrt(2) a) and
    independent per-pass errors predict residual ~ delta * sqrt((lam a)^2 + ((1 - lam) b)^2 + tot^2)."""
    ref = ref_diff / a if a > 0 else None
    pred = None if ref is None else ref / math.sqrt(2) * math.sqrt((lam * a) ** 2 + ((1 - lam) * b) ** 2 + tot ** 2)
    if pred is None:
        q = None
    elif pred > 0:
        q = res / pred
    else:                                  # no measurable round-off at all: only an exact split passes (None fails)
        q = 0.0 if res == 0 else None
    return {"grad_noise_ref_rel": ref, "grad_selfcheck_expected_rel": None if pred is None or tot <= 0 else pred / tot,
            "grad_selfcheck_noise_ratio": q}


def selfcheck_problem(total_rel, teacher_rel, noise_ratio, tol: dict | None = None) -> str | None:
    """The full-mode self-check rule (DIAG_TOLERANCES, schema 3), shared by the trainer and the no-update probes."""
    tol = DIAG_TOLERANCES if tol is None else tol
    if total_rel is None or not total_rel <= tol["selfcheck_total_max"]:
        return f"selfcheck residual / total {total_rel} > {tol['selfcheck_total_max']}"
    if teacher_rel is None or not teacher_rel <= tol["selfcheck_teacher_max"]:
        return f"selfcheck residual / teacher term {teacher_rel} > {tol['selfcheck_teacher_max']}"
    if noise_ratio is None or not noise_ratio <= tol["noise_ratio_max"]:
        return (f"selfcheck residual / round-off prediction {noise_ratio} > {tol['noise_ratio_max']} "
                "(the split residual is not explained by floating-point round-off)")
    return None


def diag_problem(diag: dict, mode: str) -> str | None:
    """Why a diagnosed step's measurement cannot be trusted (None = usable). ce_probe cannot verify its derived
    teacher gradient, so it is only checked for finiteness and a non-zero CE norm; full mode must also pass
    selfcheck_problem (the residual relative to the total, to the teacher component and to the measured round-off)."""
    if not diag.get("grad_diag_finite"):
        return "non-finite diagnostic value"
    if not diag.get("grad_norm_ce"):
        return "CE gradient norm is zero: ratio and cosine undefined"
    if mode == "full":
        if not diag.get("grad_norm_teacher"):
            return "teacher gradient norm is zero"
        if diag.get("grad_diag_schema") == 5:            # EXPERIMENTAL schema 5: replaces the schema-3 rule
            return "diag schema 5 is not part of the portfolio export (fail closed)"
        return selfcheck_problem(diag.get("grad_selfcheck_rel"), diag.get("grad_selfcheck_teacher_rel"),
                                 diag.get("grad_selfcheck_noise_ratio"))
    return None


def schema5_inputs(diag: dict) -> tuple:
    """EXPERIMENTAL: diag_schema5.problem / utilisation arguments from a logged schema-5 diagnostic row."""
    k = diag.get("grad_s5_k")
    ks = tuple(diag.get("grad_s5_ks") or ())
    b_by_k, res_by_k, t_by_k = {1: diag.get("grad_s5_b1")}, {}, {}
    if k is not None:
        b_by_k[k], res_by_k[k], t_by_k[k] = diag.get("grad_s5_bk"), diag.get("grad_s5_resk"), diag.get("grad_s5_tk")
    return (diag.get("grad_s5_lam"), diag.get("grad_s5_a"), diag.get("grad_s5_t"), diag.get("grad_s5_delta"),
            diag.get("grad_s5_res1"), b_by_k, res_by_k, t_by_k, ks)


def _chain(path) -> list:
    """[(sha256 of the line, parsed row)] in file order."""
    return [(hashlib.sha256(x.encode()).hexdigest(), json.loads(x))
            for x in Path(path).read_text().split("\n") if x.strip()]


def trajectory(path) -> dict:
    """The canonical step history of a (verified) train_log: for each step the LAST executed row (a resumed process
    re-executes the steps after its checkpoint, superseding the abandoned rows), plus the count of every physical
    optimizer update (abandoned ones included: they count against the update cap)."""
    rows = step_rows(path)
    last = {}
    for r in rows:
        last[r["step"]] = r
    canon = [last[k] for k in sorted(last)]
    return {"canonical": canon, "physical_updates": len(rows), "abandoned_updates": len(rows) - len(canon)}


def step_rows(path) -> list:
    """The optimizer-step rows of a train_log (what calibration.accept_run takes), in file order."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return [r for r in rows if "grad_norm" in r and "event" not in r and "val_ce" not in r]


def verify_train_log(path, identity: dict | None = None, require_diagnostics: bool = False,
                     expected_head: str | None = None, expected_last_step: int | None = None,
                     diag_every: int = 1) -> dict:
    """Checks a train_log written by this trainer: the hash chain over every line (no line edited, inserted,
    dropped or reordered; the first line starts the chain), every step row carries STEP_LOG_FIELDS, one run
    identity (equal to `identity` when given), consecutive steps (a resumed process restarts at resumed_from + 1,
    and a re-executed step must come after that resume marker), finite values unless the row is a nonfinite
    fail-stop record, and clip fields consistent with the threshold. The chain alone cannot detect a truncated tail
    or an edited final line: pass the head and last step published in a trusted report (expected_head,
    expected_last_step; kd_train train writes both to train_summary.json). require_diagnostics checks the decomposition
    on every step divisible by diag_every (the run's cadence). Raises LogIntegrityError; returns a summary
    with the event counts and the physical vs canonical update counts (trajectory)."""
    lines = [x for x in Path(path).read_text().split("\n") if x.strip()]
    if not lines:
        raise LogIntegrityError(f"{path}: empty train log")
    prev, ids, steps, last, nonfinite = None, set(), 0, 0, 0
    clipped, events, cad, row_ids = 0, {}, set(), set()
    for i, line in enumerate(lines, 1):
        r = json.loads(line)
        if r.get("prev_sha256") != prev:
            raise LogIntegrityError(f"{path}:{i}: hash chain broken (line edited, inserted, dropped or reordered)")
        prev = hashlib.sha256(line.encode()).hexdigest()
        if "run_sha256" in r:              # every row that names an identity, events and dev rows included (F7)
            row_ids.add((r["run_sha256"], r.get("manifest_sha256")))
        elif r.get("cadence_sha256") is not None or ("val_ce" in r and cad - {(None, None)}):
            raise LogIntegrityError(f"{path}:{i}: a self-describing pilot row without its run identity")
        if "event" in r:
            events[r["event"]] = events.get(r["event"], 0) + 1
            nonfinite += r["event"] == "nonfinite"
            continue
        if "grad_norm" not in r or "val_ce" in r or "event" in r:
            continue
        miss = [k for k in STEP_LOG_FIELDS if k not in r]
        if miss:
            raise LogIntegrityError(f"{path}:{i}: step row lacks {miss}")
        ids.add((r["run_sha256"], r["manifest_sha256"]))
        cad.add((r.get("cadence_sha256"), r.get("diag_every")))
        if r.get("cadence_sha256") is not None:      # a self-describing row must be consistent with itself (B12)
            measured = "grad_norm_ce" in r
            if r.get("diag_status") is None or measured != r["diag_status"].startswith(("verified", "measured")):
                raise LogIntegrityError(f"{path}:{i}: diag_status disagrees with the logged diagnostics")
            if r["arm"] != "S" and r.get("lam", 0) > 0 and measured != (r["step"] % r["diag_every"] == 0):
                raise LogIntegrityError(f"{path}:{i}: diagnostics off the logged cadence (every {r['diag_every']})")
        if "resumed_from" in r:
            if r["step"] != r["resumed_from"] + 1 or r["resumed_from"] > last:
                raise LogIntegrityError(f"{path}:{i}: resume marker inconsistent (step {r['step']}, from "
                                        f"{r['resumed_from']}, last logged {last})")
        elif r["step"] != last + 1:
            raise LogIntegrityError(f"{path}:{i}: step {r['step']} follows {last} without a resume marker")
        last = r["step"]
        vals = [r[k] for k in ("ce", "kd", "loss", "grad_norm", "clip_coef")]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals) or not all(r["finite"].values()):
            raise LogIntegrityError(f"{path}:{i}: non-finite value in a completed step row")
        want = min(1.0, r["clip_threshold"] / (r["grad_norm"] + 1e-6))
        if abs(r["clip_coef"] - want) > 1e-12 or r["clipped"] != (want < 1.0):
            raise LogIntegrityError(f"{path}:{i}: clip fields disagree with grad_norm and the threshold")
        if (require_diagnostics and r["arm"] != "S" and r.get("lam", 0) > 0 and r["step"] % diag_every == 0
                and "grad_norm_ce" not in r):
            raise LogIntegrityError(f"{path}:{i}: per-term gradient diagnostics missing")
        steps += 1
        clipped += bool(r["clipped"])
    if len(ids) > 1:
        raise LogIntegrityError(f"{path}: more than one run identity in one log: {sorted(ids)}")
    if ids and row_ids - ids:
        raise LogIntegrityError(f"{path}: event or dev rows of another run identity: {sorted(row_ids - ids)[:2]}")
    if identity is not None and row_ids and row_ids != {(identity["run_sha256"], identity["manifest_sha256"])}:
        raise LogIntegrityError(f"{path}: event or dev rows belong to another run identity")
    if len(cad) > 1:
        raise LogIntegrityError(f"{path}: step rows disagree on the cadence (or only some record it): {sorted(cad, key=str)}")
    if identity is not None and ids and ids != {(identity["run_sha256"], identity["manifest_sha256"])}:
        raise LogIntegrityError(f"{path}: log belongs to another run identity")
    if expected_head is not None and prev != expected_head:
        raise LogIntegrityError(f"{path}: head {prev} is not the published head {expected_head} (tail cut or edited)")
    if expected_last_step is not None and last != expected_last_step:
        raise LogIntegrityError(f"{path}: last step {last}, published {expected_last_step}")
    tr = trajectory(path)
    return {"lines": len(lines), "step_rows": steps, "last_step": last, "clipped_steps": clipped,
            "nonfinite_events": nonfinite, "events": events, "physical_updates": tr["physical_updates"],
            "canonical_steps": len(tr["canonical"]), "abandoned_updates": tr["abandoned_updates"], "head_sha256": prev,
            "logged_cadence_sha256": next(iter(cad))[0] if len(cad) == 1 else None,
            "logged_diag_every": next(iter(cad))[1] if len(cad) == 1 else None}
