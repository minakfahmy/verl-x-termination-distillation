"""Batched self-distillation generation primitives (docs/SDGEN_BENCH_PLAN.md).

Not part of the frozen C4096 configuration. These are the pieces that let one HF `generate` call carry several
sampled rows of the 27B student at once, which ULTRON-Core refuses for sampling (hf.py validate_gen_cfg: one
random stream per batch cannot honour per-item seeds):

* SDGenProcessor  one LogitsProcessor that owns token choice for every row:
    - per-row seeded sampling: each row has its own torch.Generator, and a token is drawn by inverse CDF
      from one uniform per row, after the same HF warpers (temperature, top-k, top-p, min-p) that sampled
      `generate` applies. A row's draws therefore do not depend on the other rows in the batch. The tokens can
      still differ across batch sizes, because batched bf16 matmuls do not give bit-identical logits.
    - inline budget forcing (the C4096 policy, in the same pass): after `think_budget` thinking tokens
      without `</think>`, the cue token ids are forced one per step. The answer is then capped at
      `answer_budget` tokens by forcing the first stop id. One pass therefore yields the unforced outcome
      (did the row close before the budget?) and the forced-closure answer.
    - per-row accounting (summary()): thinking tokens, natural close or forced, answer tokens, finish.
  `generate` must run with do_sample=False. The processor returns -inf everywhere except the chosen token, so
  greedy selection picks exactly that token.
* CpuEmbedding / offload_input_embeddings  keep the untied 248,320 x 5,120 bf16 input-embedding table
  (2.37 GiB) in host memory. A lookup is exact, so the hidden states are bit-identical; only the
  B x hidden result crosses PCIe each step. The weight is a plain attribute, not a parameter or buffer, so
  `model.device`, which is the first parameter's device, stays on the GPU.
"""
from __future__ import annotations

import gc

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor
from transformers.generation.logits_process import (MinPLogitsWarper, TemperatureLogitsWarper,
                                                    TopKLogitsWarper, TopPLogitsWarper)

THINK, CUE, ANSWER, DONE = "think", "cue", "answer", "done"


class SDGenError(ValueError):
    pass


def build_warpers(temperature, top_k, top_p, min_p) -> list:
    """The sampling warpers GenerationMixin adds for these four settings, in its order."""
    w = []
    if temperature is not None and temperature != 1.0:
        if temperature <= 0:
            raise SDGenError("temperature must be > 0 for sampling")
        w.append(TemperatureLogitsWarper(float(temperature)))
    if top_k is not None and top_k != 0:
        w.append(TopKLogitsWarper(top_k=int(top_k), min_tokens_to_keep=1))
    if top_p is not None and top_p < 1.0:
        w.append(TopPLogitsWarper(top_p=float(top_p), min_tokens_to_keep=1))
    if min_p is not None:
        w.append(MinPLogitsWarper(min_p=float(min_p), min_tokens_to_keep=1))
    return w


def cue_token_ids(tokenizer, cue: str, think_close_id: int) -> list:
    ids = list(tokenizer.encode(cue, add_special_tokens=False))
    if think_close_id not in ids:
        raise SDGenError(f"cue does not tokenize to a sequence containing the think-close id {think_close_id}")
    return ids


def max_new_tokens_for(think_budget: int, cue_len: int, answer_budget: int) -> int:
    """Length cap that never binds before the budgets: thinking, cue, answer, one stop token."""
    return int(think_budget) + int(cue_len) + int(answer_budget) + 1


class SDGenProcessor(LogitsProcessor):
    def __init__(self, seeds, *, think_close_id: int, cue_ids, think_budget: int, answer_budget: int, stop_ids,
                 temperature=None, top_k=None, top_p=None, min_p=None, sample: bool = True):
        if not seeds:
            raise SDGenError("at least one row")
        if think_budget < 1 or answer_budget < 1:
            raise SDGenError("budgets must be >= 1")
        cue_ids = list(cue_ids)
        if think_close_id not in cue_ids:
            raise SDGenError("the cue must contain the think-close id")
        if not stop_ids:
            raise SDGenError("at least one stop id")
        self.seeds = [int(s) for s in seeds]
        self.n = len(self.seeds)
        self.close_id, self.cue = int(think_close_id), cue_ids
        self.think_budget, self.answer_budget = int(think_budget), int(answer_budget)
        self.stop_ids = [int(s) for s in stop_ids]
        self.sample = bool(sample)
        self.warpers = build_warpers(temperature, top_k, top_p, min_p) if sample else []
        self.gens = None
        self.phase = [THINK] * self.n
        self.think_n = [0] * self.n
        self.cue_pos = [0] * self.n
        self.ans_n = [0] * self.n
        self.natural = [False] * self.n
        self.forced = [False] * self.n
        self.answer_capped = [False] * self.n
        self.stopped_in_think = [False] * self.n
        self.steps = 0

    # -- state machine (pure python; unit-tested without a model) ------------------------------------------
    def forced_token(self, i: int):
        """The token row i must emit this step, or None when the model chooses."""
        ph = self.phase[i]
        if ph == THINK and self.think_n[i] >= self.think_budget:
            self.phase[i], self.forced[i] = CUE, True
            ph = CUE
        if ph == CUE:
            return self.cue[self.cue_pos[i]]
        if ph == ANSWER and self.ans_n[i] >= self.answer_budget:
            self.answer_capped[i] = True
            return self.stop_ids[0]
        if ph == DONE:
            return self.stop_ids[0]
        return None

    def observe(self, i: int, tok: int) -> None:
        """Advance row i's state with the token it emitted this step."""
        ph = self.phase[i]
        if ph == THINK:
            if tok == self.close_id:
                self.phase[i], self.natural[i] = ANSWER, True
            elif tok in self.stop_ids:          # ended the turn without closing its thinking
                self.phase[i], self.stopped_in_think[i] = DONE, True
            else:
                self.think_n[i] += 1
        elif ph == CUE:
            self.cue_pos[i] += 1
            if self.cue_pos[i] == len(self.cue):
                self.phase[i] = ANSWER
        elif ph == ANSWER:
            if tok in self.stop_ids:
                self.phase[i] = DONE
            else:
                self.ans_n[i] += 1

    def summary(self) -> list:
        out = []
        for i in range(self.n):
            if self.phase[i] == DONE:
                finish = ("stop_in_think" if self.stopped_in_think[i]
                          else "answer_cap" if self.answer_capped[i] else "stop")
            else:
                finish = "length"
            out.append({"row": i, "seed": self.seeds[i], "think_tokens": self.think_n[i],
                        "closed_naturally": self.natural[i], "forced": self.forced[i],
                        "cue_tokens": len(self.cue) if self.forced[i] else 0, "answer_tokens": self.ans_n[i],
                        "answer_capped": self.answer_capped[i], "finish": finish})
        return out

    def all_done(self) -> bool:
        return all(p == DONE for p in self.phase)

    # -- token choice -----------------------------------------------------------------------------------------
    def _generators(self, device):
        if self.gens is None:
            self.gens = [torch.Generator(device=device).manual_seed(s) for s in self.seeds]
        return self.gens

    def __call__(self, input_ids, scores):
        if scores.shape[0] != self.n:
            raise SDGenError(f"batch has {scores.shape[0]} rows, processor was built for {self.n}")
        self.steps += 1
        choice = [self.forced_token(i) for i in range(self.n)]
        free = [i for i in range(self.n) if choice[i] is None]
        if free:
            idx = torch.tensor(free, device=scores.device)
            s = scores.index_select(0, idx).float()
            if self.sample:
                ids = input_ids.index_select(0, idx)
                for w in self.warpers:
                    s = w(ids, s)
                probs = torch.softmax(s, dim=-1)
                gens = self._generators(scores.device)
                u = torch.cat([torch.rand(1, generator=gens[i], device=scores.device) for i in free])
                cdf = torch.cumsum(probs, dim=-1)
                u = u * cdf[:, -1]
                picked = torch.searchsorted(cdf, u.unsqueeze(1), right=True).squeeze(1)
                picked = torch.clamp(picked, max=probs.shape[-1] - 1)
            else:
                picked = torch.argmax(s, dim=-1)
            for j, tok in zip(free, picked.tolist()):
                choice[j] = int(tok)
        out = torch.full_like(scores, float("-inf"))
        rows = torch.arange(self.n, device=scores.device)
        out[rows, torch.tensor(choice, device=scores.device)] = 0.0
        for i, tok in enumerate(choice):
            self.observe(i, tok)
        return out


class CpuEmbedding(torch.nn.Module):
    def __init__(self, emb: torch.nn.Embedding, out_device):
        super().__init__()
        w = emb.weight.detach().to("cpu")
        try:
            w = w.pin_memory()
        except RuntimeError:  # no CUDA in this process (CPU tests): pinning is an optimisation only
            pass
        self._w = w           # plain attribute: not a parameter or buffer (see module docstring)
        self.padding_idx = emb.padding_idx
        self.num_embeddings, self.embedding_dim = w.shape
        self.out_device = torch.device(out_device)

    @property
    def weight(self):
        return self._w

    def forward(self, ids):
        return F.embedding(ids.to("cpu"), self._w, self.padding_idx).to(self.out_device, non_blocking=True)


def offload_input_embeddings(model, out_device) -> int:
    """Move the input-embedding table to host memory; returns the bytes it held on the device."""
    emb = model.get_input_embeddings()
    if isinstance(emb, CpuEmbedding):
        raise SDGenError("input embeddings are already offloaded")
    if getattr(model.config, "tie_word_embeddings", False) or getattr(
            model.config.get_text_config(decoder=True), "tie_word_embeddings", False):
        raise SDGenError("tied embeddings: the output head shares this table, so it cannot leave the GPU")
    n = emb.weight.numel() * emb.weight.element_size()
    model.set_input_embeddings(CpuEmbedding(emb, out_device))
    del emb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return int(n)


def left_pad(rows: list, pad_id: int) -> tuple[list, list]:
    """Left-pad token rows to one length; returns (ids, attention_mask)."""
    width = max(len(r) for r in rows)
    ids = [[pad_id] * (width - len(r)) + list(r) for r in rows]
    mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
    return ids, mask


def padded_prefill(model, cache, ids: list, mask: list, chunk: int, device) -> tuple:
    """Chunked prefill of ids[:, :-1] for LEFT-padded rows into `cache` (the last column is left for
    `generate`, as in tools/gpuperf_bench.batched_prefill_fn). Position ids follow generate's own rule
    (cumsum of the mask - 1, padding at 1), and every chunk gets the mask up to its end. transformers' qwen3_5
    trims that 2D mask to the chunk for the linear-attention layers (masking_utils.create_recurrent_attention_mask),
    and zeroed padding states leave the Gated DeltaNet state at zero. tests/test_sdgen.py checks equality with
    unpadded single-row generation on a tiny model. Returns (ids tensor, mask tensor, number of chunks)."""
    B, L = len(ids), len(ids[0])
    if any(len(r) != L for r in ids) or any(len(m) != L for m in mask):
        raise SDGenError("rows must already be padded to one length")
    if chunk < 1:
        raise SDGenError("chunk must be >= 1")
    x = torch.tensor(ids, dtype=torch.long, device=device)
    m = torch.tensor(mask, dtype=torch.long, device=device)
    pos = (m.cumsum(-1) - 1).masked_fill(m == 0, 1)
    s, n = 0, 0
    with torch.inference_mode():
        while s < L - 1:
            e = min(s + chunk, L - 1)
            model(input_ids=x[:, s:e], attention_mask=m[:, :e], position_ids=pos[:, s:e],
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
            n += 1
            s = e
    return x, m, n


def static_batch_efficiency(row_new_tokens: list) -> float:
    """Useful tokens / row-steps in one static batch (every row occupies a slot until the longest finishes)."""
    if not row_new_tokens or max(row_new_tokens) == 0:
        return 0.0
    return sum(row_new_tokens) / (len(row_new_tokens) * max(row_new_tokens))
