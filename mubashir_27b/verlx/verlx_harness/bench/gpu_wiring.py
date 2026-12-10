"""GPU wiring for the SWE-bench Pro agent (docs/SWEPRO_QUALIFICATION.md §12.B): the frozen C4096 inference
configuration, unchanged, behind the agent's generate(prompt) interface.

Everything model-side is ULTRON-Core's HFBackend (environment lock, integrity check, model load, tokenizer and
chat-template checks) and VERL-X's hf_continue.Continuer (prefix generation, chunked prefill, KV carry, memory
ceiling). This module adds only checks and the glue the agent needs:

  * frozen_config(): p3conf/FROZEN_CONFIG_C4096.json must hash to FROZEN_SHA and the model config it names to
    MODEL_CFG_SHA;
  * gen_cfg(): the HFBackend generation config built from the frozen `generation` block (thinking on, xhigh);
  * check_backend(): the loaded backend's template hash, template kwargs, system prompt, stop ids and sampling
    settings must equal the frozen values;
  * Encoder: encode(prompt) renders ONE user turn with the frozen chat template (backend.fmt.format) and checks the
    assistant prefix opens a thinking block; count_tokens(text) uses the real tokenizer;
  * seed_fn(): seeds from (manifest seed, instance, step, phase), the hf_continue derive_seed convention;
  * build_generator(): ForcedCloseGenerator on a Continuer with the frozen inference block.

No torch import at module level: tests run on the CPU with fakes. The model is only ever loaded inside a Slurm GPU
job (HFBackend refuses otherwise).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .agent import AgentConfig, ForcedCloseGenerator
from .common import BenchError

FROZEN_SHA = "REDACTED-IN-PORTFOLIO-EXPORT"      # frozen-config digest withheld (see PROVENANCE.md)
MODEL_CFG_SHA = "REDACTED-IN-PORTFOLIO-EXPORT"   # model-config digest withheld (see PROVENANCE.md)
ARM = "ultron-27b"
SAMPLING = ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def frozen_config(repo_root) -> tuple[dict, dict]:
    """(frozen C4096 config, model config), both hash-checked."""
    root = Path(repo_root)
    fp = root / "p3conf" / "FROZEN_CONFIG_C4096.json"
    raw = fp.read_bytes()
    if _sha(raw) != FROZEN_SHA:
        raise BenchError(f"{fp}: sha256 {_sha(raw)} != frozen {FROZEN_SHA}")
    fz = json.loads(raw)
    mp = root / fz["context"]["model_cfg"]
    mraw = mp.read_bytes()
    if _sha(mraw) != fz["context"]["model_cfg_sha256"] or _sha(mraw) != MODEL_CFG_SHA:
        raise BenchError(f"{mp}: sha256 {_sha(mraw)} differs from the frozen model config hash")
    mc = json.loads(mraw)
    if mc["chat"]["template_sha256"] != fz["model"]["chat_template_sha256"]:
        raise BenchError("model config chat template hash differs from the frozen configuration")
    if mc["max_context_tokens"] != fz["context"]["max_context_tokens"]:
        raise BenchError("model config context differs from the frozen configuration")
    return fz, mc


def gen_cfg(fz: dict, *, seed: int, max_new_tokens: int, timeout_s: int = 1800, name: str = "verlx-swepro-agent") -> dict:
    """HFBackend generation config = the frozen sampling block, thinking on (GEN_KEYS of ultron_eval.backends.hf)."""
    g = fz["generation"]
    if not (g["enable_thinking"] and g["do_sample"] and g["reasoning_effort"] == "xhigh" and g["system_prompt"] is None):
        raise BenchError("frozen generation block must be sampled, thinking on, xhigh, no system prompt")
    return {"name": name, "version": 1, "arm": ARM, "seed": int(seed), "max_new_tokens": int(max_new_tokens),
            "timeout_s": int(timeout_s), **{k: g[k] for k in ("enable_thinking", "reasoning_effort", "do_sample",
                                                             "temperature", "top_p", "top_k", "min_p",
                                                             "repetition_penalty", "system_prompt")}}


def inference_block(fz: dict) -> dict:
    inf = fz["inference"]
    return {"prefill_chunk": inf["prefill_chunk"], "kv_carry": inf["kv_carry"],
            "memory_ceiling_gib": inf["memory_ceiling_gib"], "memory_fit": None}


def check_backend(backend, fz: dict, mc: dict) -> None:
    """The loaded backend must render and sample exactly as frozen."""
    fmt = backend.fmt
    if fmt.template_sha256 != fz["model"]["chat_template_sha256"]:
        raise BenchError(f"chat template sha256 {fmt.template_sha256} != frozen")
    want_kw = {"enable_thinking": True, "reasoning_effort": fz["generation"]["reasoning_effort"]}
    if dict(fmt.kwargs) != want_kw:
        raise BenchError(f"template kwargs {fmt.kwargs} != {want_kw}")
    if getattr(fmt, "system", None) is not None:
        raise BenchError("a system prompt is set; the frozen configuration has none")
    stops = [mc["special_tokens"][t] for t in fz["policy"]["stop_tokens"]]
    if list(backend.stop_ids) != stops:
        raise BenchError(f"stop ids {list(backend.stop_ids)} != frozen {stops}")
    s = backend.settings
    for k in SAMPLING:
        if k == "do_sample":
            ok = s.get(k) is True
        elif fz["generation"][k] is None:
            ok = s.get(k) is None
        else:
            ok = s.get(k) == fz["generation"][k]
        if not ok:
            raise BenchError(f"sampling setting {k}={s.get(k)!r} != frozen {fz['generation'][k]!r}")


class Encoder:
    """encode(prompt) -> ids with the frozen chat template (one user turn, thinking on); count_tokens(text)."""

    def __init__(self, backend, fz: dict, mc: dict):
        check_backend(backend, fz, mc)
        self.b, self.fz = backend, fz
        self.think_open = "<think>"

    def encode(self, prompt: str) -> list:
        f = self.b.fmt.format(prompt)
        if self.think_open not in f.assistant_prefix:
            raise BenchError(f"assistant prefix {f.assistant_prefix!r} does not open a thinking block")
        return list(f.ids)

    def count_tokens(self, text: str) -> int:
        return len(self.b.tok.encode(text, add_special_tokens=False))

    def decode(self, ids) -> str:
        return self.b.tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def seed_fn(derive_seed, manifest_seed: int, instance_id: str):
    """seed(step, phase) = derive_seed(manifest seed, instance, arm, f"s{step}-{phase}")."""
    if not isinstance(manifest_seed, int) or not isinstance(instance_id, str) or not instance_id:
        raise BenchError("seed_fn needs an integer manifest seed and an instance id")

    def f(step: int, phase: str) -> int:
        if phase not in ("think", "answer"):
            raise BenchError(f"bad phase {phase}")
        return derive_seed(manifest_seed, instance_id, ARM, f"s{int(step)}-{phase}")
    return f


class StepScoped:
    """One Continuer row per agent step, as hf_continue does per attempt: begin_row() builds the chunked-prefill /
    KV-carry cache (frozen inference block) so the think and answer phases of a step share it; end_row() frees it.
    Without this the Continuer would fall back to the single-pass path, which is not the frozen configuration."""

    def __init__(self, gen, continuer):
        self.gen, self.c, self.row_stats = gen, continuer, []

    def __call__(self, prompt: str):
        self.c.begin_row()
        try:
            return self.gen(prompt)
        finally:
            self.row_stats.append(self.c.end_row())


def build_generator(backend, continuer, fz: dict, mc: dict, *, derive_seed, manifest_seed: int, instance_id: str,
                    cfg: AgentConfig = AgentConfig()):
    """(ForcedCloseGenerator, Encoder) wired to the frozen configuration and the agent's per-step budgets."""
    enc = Encoder(backend, fz, mc)
    if cfg.max_context_tokens != fz["context"]["max_context_tokens"]:
        raise BenchError("agent context differs from the frozen max_context_tokens")
    if continuer.inf != inference_block(fz):
        raise BenchError(f"continuer inference block {continuer.inf} != frozen {inference_block(fz)}")
    gen = ForcedCloseGenerator(continuer, enc.encode, enc.decode, list(backend.stop_ids),
                               think_budget=cfg.think_budget, answer_budget=cfg.answer_budget,
                               seed_fn=seed_fn(derive_seed, manifest_seed, instance_id))
    return StepScoped(gen, continuer), enc


__all__ = ["FROZEN_SHA", "MODEL_CFG_SHA", "frozen_config", "gen_cfg", "inference_block", "check_backend", "Encoder",
           "seed_fn", "StepScoped", "build_generator"]
