"""Layer-streamed teacher forward for Qwen3.8-Flash-Next-FP8 and the scoring outputs D1/D2 need.

Why streaming: the FP8 checkpoint is 172.8 GiB and an A30 has 24 GiB. A teacher-forced scoring pass needs no
KV cache, so the forward can run LAYER-MAJOR over a super-batch of sequences: materialise decoder layer i
(about 2.5 GiB FP8 -> about 5 GiB BF16), run every micro-batch through it, release it, go to layer i+1. Each
layer's weights cross PCIe once per super-batch, so their cost is amortised over all its tokens.

Exactness: the pre-layer work (embeddings, masks, 4-D mrope positions, PLE ids, rotary) is done by
transformers' own Qwen4ExpTextModel.forward. A capture module stands in for the decoder stack, records the
exact inputs layer 0 would receive, and stops the forward. Real decoder layers are then called with those
inputs, so the streamed forward is the reference forward with only the weight residency changed. Tests check
equality against a fully resident model on a tiny random qwen4_exp.

The layer-1 n-gram table (48 GiB FP8 in the real checkpoint) never goes to the GPU: a CPU lookup gathers the
rows, rescales them (transformers' FP8Embedding order) and returns them to the execution device, which is
the device-placement contract Qwen4ExpTextNGramEmbedding.forward already has.

Outputs per scored position p (the teacher's distribution over token p+1 given ids[0..p]):
    topk_ids, topk_logp (k = 64), p_close = p_T(</think>), target_logp = log p_T(ids[p+1]), topk_mass.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ckpt as C


class TeacherNumericsError(RuntimeError):
    pass


def load_text_config(root, attn_impl: str = "sdpa"):
    from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig
    p = Path(root)
    d = json.loads((p if p.is_file() else p / "config.json").read_text())
    if d.get("model_type") == "qwen4_exp":
        cfg = Qwen4ExpConfig(**{k: v for k, v in d.items() if k != "quantization_config"}).text_config
    elif d.get("model_type") == "qwen4_exp_text":
        cfg = Qwen4ExpTextConfig(**d)
    else:
        raise C.CheckpointError(f"config model_type {d.get('model_type')!r} is not qwen4_exp")
    cfg._attn_implementation = attn_impl
    return cfg


def expected_ngram_buffers(cfg, ple_layer_index: int) -> dict:
    """The n-gram hashing buffers transformers computes from the config. The checkpoint stores them too; a
    mismatch (wrong seed, vocab, base) would silently scramble every n-gram lookup, so they are compared."""
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes, offs, tot = [], [], 0
    for h in range(heads):
        s = M._find_nth_prime_after(cfg.ngram_vocab_size_base - 1, ple_layer_index * heads + h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    return {"layer_multipliers": M._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed),
            "ngram_heads_vocab_sizes": torch.tensor(sizes, dtype=torch.long),
            "ngram_heads_offsets": torch.tensor(offs, dtype=torch.long)}


def build_skeleton(cfg):
    """Qwen4ExpForCausalLM with every parameter and buffer on `meta` (no memory), except the rotary
    embedding, which is rebuilt for real because its inv_freq is computed, never stored."""
    from transformers import Qwen4ExpForCausalLM
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding
    with torch.device("meta"):
        m = Qwen4ExpForCausalLM(cfg)
    m.model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=cfg)
    return m.eval()


class CpuNgramLookup(nn.Module):
    """Replaces ple.ple_embedding.ngram_embedding. `weight` only tells the caller where to send the ids (CPU);
    Qwen4ExpTextNGramEmbedding.forward moves the gathered rows back to the activations' device."""

    def __init__(self, rows, dtype):
        super().__init__()
        self.rows, self.dtype = rows, dtype
        self.weight = torch.empty(0)                     # plain attribute on CPU (not a parameter)

    def forward(self, ids):
        return self.rows.lookup(ids.cpu(), out_dtype=self.dtype)


class _Stop(Exception):
    def __init__(self, hidden, kwargs):
        super().__init__("layer-0 inputs captured")
        self.hidden, self.kwargs = hidden, kwargs


class _Capture(nn.Module):
    def forward(self, hidden_states, **kwargs):
        raise _Stop(hidden_states, kwargs)


def _to(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_to(o, device) for o in obj)
    if isinstance(obj, list):
        return [_to(o, device) for o in obj]
    if isinstance(obj, dict):
        return {k: _to(v, device) for k, v in obj.items()}
    return obj


@dataclass
class LayerStats:
    layer: int
    load_s: float
    compute_s: float
    rms: list = field(default_factory=list)


class StreamedTeacher:
    def __init__(self, root, device="cpu", dtype=torch.bfloat16, attn_impl: str = "sdpa", pin: dict | None = None,
                 student_root=None, offload_hidden: bool = False, check_layers: bool = True,
                 ngram_resident: bool = True):
        self.root, self.device, self.dtype = Path(root), torch.device(device), dtype
        self.offload_hidden, self.check_layers = offload_hidden, check_layers
        # The n-gram table (47.7 GiB FP8 in the real checkpoint) is read at random rows for every token. Left as an
        # mmap it would page-fault against Ceph whenever the page cache evicts it (A30 nodes have 238.4 GiB, less
        # than weights + cache headroom), so by default it is copied once into resident host RAM and kept across
        # passes. The other layers stream from the page cache / Ceph.
        self.ngram_resident = ngram_resident
        self._ngram_cache = {}
        self.prefetch = True
        self.ck = C.CheckpointIndex(self.root)
        self.cfg = load_text_config(self.root, attn_impl)
        self.model = build_skeleton(self.cfg)
        extra = C.unexpected_text_tensors(self.ck, self.model)
        if extra:
            raise C.CheckpointError(f"checkpoint text tensors with no mapping: {extra[:8]}")
        res = C.resident_state(self.ck, self.model, dtype, self.device)
        self.model.load_state_dict(res, strict=False, assign=True)
        self.model.model.rotary_emb.to(self.device)
        left = [n for n, p in self.model.named_parameters() if p.is_meta and not n.startswith("model.layers.")]
        if left:
            raise C.CheckpointError(f"resident tensors not loaded: {left}")
        self.layers = self.model.model.layers
        self.stats: list = []
        self.provenance = C.provenance(self.root, pin, student_root)
        self.provenance["dtype"] = str(dtype)
        self.provenance["attn_impl"] = attn_impl

    # -- pre-layer inputs, computed by transformers itself ---------------------------------------------------
    @torch.inference_mode()
    def capture(self, ids: torch.Tensor, mask: torch.Tensor):
        real = self.model.model.layers
        self.model.model.layers = nn.ModuleList([_Capture()])
        try:
            self.model.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), use_cache=False)
        except _Stop as s:
            return s.hidden, s.kwargs
        finally:
            self.model.model.layers = real
        raise RuntimeError("decoder stack was not reached")

    # -- one decoder layer resident at a time --------------------------------------------------------------
    def materialise(self, i: int):
        t0 = time.time()
        layer = self.layers[i]
        sd, rows = C.layer_state(self.ck, i, layer, self.cfg.num_experts, self.dtype, device=self.device)
        if rows is not None and self.ngram_resident:
            if i not in self._ngram_cache:
                from .fp8 import ShardedFP8Rows
                self._ngram_cache[i] = ShardedFP8Rows([sh.clone() for sh in rows.shards], rows.scale.clone())
            rows = self._ngram_cache[i]
        layer.load_state_dict(sd, strict=False, assign=True)
        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            want = expected_ngram_buffers(self.cfg, pe.ple_layer_index)
            for k, v in want.items():
                if not torch.equal(getattr(pe, k).cpu(), v):
                    raise C.CheckpointError(f"layer {i}: stored {k} differs from the config-derived value "
                                            f"(seed/vocab/base mismatch)")
            if rows is None:
                raise C.CheckpointError(f"layer {i} has a PLE block but no n-gram shards")
            pe.ngram_embedding = CpuNgramLookup(rows, self.dtype)
        left = [n for n, p in list(layer.named_parameters()) + list(layer.named_buffers()) if p.is_meta]
        if left:
            raise C.CheckpointError(f"layer {i}: tensors still unloaded: {left[:8]}")
        return time.time() - t0

    def release(self, i: int):
        layer = self.layers[i]
        if layer.ple is not None:
            pe = layer.ple.ple_embedding
            if isinstance(pe.ngram_embedding, CpuNgramLookup):  # drop the lookup; restore the meta placeholder
                r = pe.ngram_embedding.rows                      # with the true shape so the next pass validates
                with torch.device("meta"):
                    pe.ngram_embedding = nn.Embedding(r.rows, r.dim)
        layer.to("meta")

    # -- layer-major forward over a super-batch -------------------------------------------------------------
    @torch.inference_mode()
    def final_hidden(self, batches) -> list:
        """batches: list of (ids (B, T) long, mask (B, T) long). Returns hidden states after the hyper-connection
        mixer, (B, T, hidden), one per micro-batch."""
        caps = []
        for ids, mask in batches:
            if int(ids.max()) >= self.cfg.vocab_size or int(ids.min()) < 0:
                raise ValueError(f"token id outside the teacher vocabulary [0, {self.cfg.vocab_size})")
            h, kw = self.capture(ids, mask)
            caps.append([h.cpu() if self.offload_hidden else h,
                         _to(kw, "cpu") if self.offload_hidden else kw])
        for i in range(self.cfg.num_hidden_layers):
            try:                                          # release in finally: a failure never leaves a layer resident
                load_s = self.materialise(i)
                if self.prefetch and i + 1 < self.cfg.num_hidden_layers and hasattr(self.ck, "prefetch_layer"):
                    self.ck.prefetch_layer(i + 1)          # overlap the next layer's reads with this layer's compute
                t0 = time.time()
                st = LayerStats(i, load_s, 0.0)
                layer = self.layers[i]
                for c in caps:
                    h = layer(c[0].to(self.device), **_to(c[1], self.device))
                    if self.check_layers:
                        if not torch.isfinite(h).all():
                            raise TeacherNumericsError(f"non-finite hidden state after layer {i}")
                        st.rms.append(float(h.float().pow(2).mean().sqrt()))
                    c[0] = h.cpu() if self.offload_hidden else h
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                st.compute_s = time.time() - t0
                self.stats.append(st)
            finally:
                self.release(i)
        mixer = self.model.model.hyper_connection_mixer
        return [mixer(c[0].to(self.device)) for c in caps]

    # -- scoring ---------------------------------------------------------------------------------------------
    @staticmethod
    def plan_groups(seqs, micro_batch_tokens: int = 16384) -> list:
        """The micro-batches score() forms: sequence indices sorted by length, packed while max_len * rows fits."""
        order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]["ids"]))
        groups, cur, cur_max = [], [], 0
        for j in order:
            n = len(seqs[j]["ids"])
            if cur and max(cur_max, n) * (len(cur) + 1) > micro_batch_tokens:
                groups.append(cur)
                cur, cur_max = [], 0
            cur.append(j)
            cur_max = max(cur_max, n)
        if cur:
            groups.append(cur)
        return groups

    def pad_id(self, pad_id: int | None = None) -> int:
        pad = self.cfg.eos_token_id if pad_id is None else pad_id
        return pad[0] if isinstance(pad, list) else pad

    @staticmethod
    def make_batches(seqs, groups, pad: int) -> list:
        """(ids, mask) per micro-batch, right-padded with `pad`."""
        batches = []
        for g in groups:
            T = max(len(seqs[j]["ids"]) for j in g)
            ids = torch.full((len(g), T), pad, dtype=torch.long)
            mask = torch.zeros((len(g), T), dtype=torch.long)
            for r, j in enumerate(g):
                s = seqs[j]["ids"]
                ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[r, :len(s)] = 1
            batches.append((ids, mask))
        return batches

    @torch.inference_mode()
    def records(self, seqs, groups, hidden, close_id: int, k: int = 64, chunk: int = 256) -> list:
        """Stored-score records from final hidden states (one (B, T, hidden) tensor per micro-batch)."""
        out = [None] * len(seqs)
        head = self.model.lm_head
        for g, h in zip(groups, hidden):
            for r, j in enumerate(g):
                s = seqs[j]
                n, a = len(s["ids"]), int(s["score_from"])
                if not 1 <= a < n:
                    raise ValueError(f"{s['id']}: score_from {a} outside [1, {n})")
                pos = torch.arange(a - 1, n - 1)
                tgt = torch.tensor(s["ids"][a:], dtype=torch.long)
                parts = {"topk_ids": [], "topk_logp": [], "p_close": [], "target_logp": [], "topk_mass": []}
                for c0 in range(0, pos.numel(), chunk):
                    p = pos[c0:c0 + chunk].to(self.device)
                    lp = F.log_softmax(head(h[r, p.to(h.device)].to(self.device)).float(), dim=-1)
                    v, i_ = lp.topk(k, dim=-1)
                    parts["topk_ids"].append(i_.int().cpu())
                    parts["topk_logp"].append(v.cpu())
                    parts["p_close"].append(lp[:, close_id].exp().cpu())
                    parts["target_logp"].append(lp.gather(-1, tgt[c0:c0 + chunk].to(self.device)[:, None])[:, 0].cpu())
                    parts["topk_mass"].append(v.exp().sum(-1).cpu())
                rec = {key: torch.cat(v) for key, v in parts.items()}
                rec["positions"] = pos.int()
                validate_scores(rec, self.cfg.vocab_size, k, close_id=close_id, target_ids=tgt)
                out[j] = rec
        return out

    @torch.inference_mode()
    def score(self, seqs, close_id: int, k: int = 64, micro_batch_tokens: int = 16384, chunk: int = 256,
              pad_id: int | None = None) -> list:
        """seqs: list of {"id", "ids": list[int], "score_from": int}. Scores positions p in
        [score_from - 1, len(ids) - 2], i.e. the teacher's prediction of every token from ids[score_from] on.
        Returns one dict of tensors per sequence, in input order."""
        groups = self.plan_groups(seqs, micro_batch_tokens)
        # Which sequences shared a micro-batch (and its padded length T) changes stored scores at the bf16 rounding
        # level (grouped expert GEMM, J-T1-L <job-id>; independent review b2cd9e5d S8), so the score store records it per sequence.
        self.last_batch_context = {}
        for gi, g in enumerate(groups):
            T_ = max(len(seqs[j]["ids"]) for j in g)
            for r, j in enumerate(g):
                self.last_batch_context[str(seqs[j]["id"])] = {
                    "micro_batch": gi, "row": r, "padded_len": T_, "dtype": str(self.dtype),
                    "mates": [str(seqs[m]["id"]) for m in g if m != j], "micro_batch_tokens": int(micro_batch_tokens)}
        hidden = self.final_hidden(self.make_batches(seqs, groups, self.pad_id(pad_id)))
        return self.records(seqs, groups, hidden, close_id, k, chunk)


def validate_scores(rec: dict, vocab: int, k: int, tol: float = 1e-4, close_id: int | None = None,
                    target_ids=None) -> None:
    """Shape, dtype and numerical invariants of one sequence's teacher scores; raises TeacherNumericsError.
    With close_id: p_close equals the close entry when the close id is in the top-k, and p_close + top-k mass <= 1
    otherwise. With target_ids (the scored tokens, ids[positions + 1]): target_logp equals the target's top-k entry
    when it is in the top-k, and is at most the k-th value otherwise (independent review c4d61a00 schema gaps)."""
    n = rec["positions"].numel()
    shapes = {"topk_ids": (n, k), "topk_logp": (n, k), "p_close": (n,), "target_logp": (n,), "topk_mass": (n,)}
    for key, shp in shapes.items():
        if tuple(rec[key].shape) != shp:
            raise TeacherNumericsError(f"{key} shape {tuple(rec[key].shape)} != {shp}")
    if rec["topk_ids"].is_floating_point() or rec["positions"].is_floating_point():
        raise TeacherNumericsError("topk_ids and positions must be integer tensors")
    for key in ("topk_logp", "p_close", "target_logp", "topk_mass"):
        if rec[key].dtype != torch.float32:
            raise TeacherNumericsError(f"{key} dtype {rec[key].dtype} != float32")
    for key in ("topk_logp", "p_close", "target_logp", "topk_mass"):
        if not torch.isfinite(rec[key]).all():
            raise TeacherNumericsError(f"non-finite {key}")
    if (rec["topk_logp"] > tol).any():
        raise TeacherNumericsError("positive log-probability")
    if n and (rec["topk_logp"][:, 1:] > rec["topk_logp"][:, :-1] + tol).any():
        raise TeacherNumericsError("top-k not sorted")
    if ((rec["topk_mass"] > 1 + tol) | (rec["topk_mass"] <= 0)).any():
        raise TeacherNumericsError("top-k mass outside (0, 1]")
    if ((rec["p_close"] < 0) | (rec["p_close"] > 1 + tol)).any():
        raise TeacherNumericsError("p_close outside [0, 1]")
    if n and ((rec["topk_ids"] < 0) | (rec["topk_ids"] >= vocab)).any():
        raise TeacherNumericsError("top-k id outside the vocabulary")
    if n and (rec["topk_ids"].sort(-1).values[:, 1:] == rec["topk_ids"].sort(-1).values[:, :-1]).any():
        raise TeacherNumericsError("duplicate ids in a top-k row")
    # the target token's log-prob can be below the k-th value, never above the max
    if n and (rec["target_logp"] > rec["topk_logp"][:, 0] + tol).any():
        raise TeacherNumericsError("target log-prob above the top-1 log-prob")
    if n and ((rec["topk_logp"].exp().sum(-1) - rec["topk_mass"]).abs() > tol).any():
        raise TeacherNumericsError("top-k mass differs from the sum of the top-k probabilities")
    ids, lp = rec["topk_ids"].long(), rec["topk_logp"]
    if n and close_id is not None:
        hit = ids == int(close_id)
        inside = hit.any(-1)
        entry = torch.where(hit, lp, torch.full_like(lp, -float("inf"))).max(-1).values.exp()
        if (inside & ((rec["p_close"] - entry).abs() > tol)).any():
            raise TeacherNumericsError("p_close differs from the close id's top-k entry")
        if (~inside & (rec["p_close"] + rec["topk_mass"] > 1 + tol)).any():
            raise TeacherNumericsError("p_close + top-k mass exceeds 1 with the close id outside the top-k")
    if n and target_ids is not None:
        tgt = torch.as_tensor(target_ids).long().reshape(-1)
        if tgt.numel() != n:
            raise TeacherNumericsError(f"{tgt.numel()} target ids for {n} scored positions")
        hit = ids == tgt[:, None]
        inside = hit.any(-1)
        entry = torch.where(hit, lp, torch.full_like(lp, -float("inf"))).max(-1).values
        if (inside & ((rec["target_logp"] - entry).abs() > tol)).any():
            raise TeacherNumericsError("target_logp differs from the target's top-k entry")
        if (~inside & (rec["target_logp"] > lp[:, -1] + tol)).any():
            raise TeacherNumericsError("target outside the top-k but its log-prob exceeds the k-th value")


def reference_scores(model, seqs, close_id: int, k: int = 64) -> list:
    """Same outputs from an ordinary resident HF model, one sequence at a time (the test oracle)."""
    out = []
    with torch.inference_mode():
        for s in seqs:
            ids = torch.tensor([s["ids"]])
            lp = F.log_softmax(model(input_ids=ids).logits[0].float(), -1)
            a, n = int(s["score_from"]), len(s["ids"])
            sl = lp[a - 1:n - 1]
            v, i_ = sl.topk(k, -1)
            tgt = torch.tensor(s["ids"][a:])
            out.append({"positions": torch.arange(a - 1, n - 1).int(), "topk_ids": i_.int(), "topk_logp": v,
                        "p_close": sl[:, close_id].exp(), "target_logp": sl.gather(-1, tgt[:, None])[:, 0],
                        "topk_mass": v.exp().sum(-1)})
    return out


def memory_plan(cfg_or_root, seq_tokens: int, dtype_bytes: int = 2) -> dict:
    """Projected device memory for one streamed layer and one micro-batch (PROJECTED; checked by job J-T1)."""
    cfg = load_text_config(cfg_or_root) if not hasattr(cfg_or_root, "hidden_size") else cfg_or_root
    H, E, I = cfg.hidden_size, cfg.num_experts, cfg.moe_intermediate_size
    experts = E * 3 * I * H
    hc = cfg.hc_count * H
    attn = cfg.num_attention_heads * cfg.head_dim * H * 2 + 2 * cfg.num_key_value_heads * cfg.head_dim * H
    layer_bf16 = (experts + attn + 4 * hc * cfg.hc_lowrank + 3 * cfg.shared_expert_intermediate_size * H) * dtype_bytes
    hidden = seq_tokens * hc * dtype_bytes
    logits_chunk = 256 * cfg.vocab_size * 4 * 2
    return {"layer_bf16_GiB": layer_bf16 / 2**30, "layer_fp8_GiB": experts / 2**30,
            "hidden_per_microbatch_GiB": hidden / 2**30, "logits_chunk_GiB": logits_chunk / 2**30,
            "lm_head_plus_embed_GiB": 2 * cfg.vocab_size * H * dtype_bytes / 2**30,
            "attn_mask_per_seq_GiB": seq_tokens ** 2 / 2**30, "seq_tokens": seq_tokens,
            "note": "plus activation workspace inside a layer (MoE routing, GDN chunks); measured by J-T1"}
