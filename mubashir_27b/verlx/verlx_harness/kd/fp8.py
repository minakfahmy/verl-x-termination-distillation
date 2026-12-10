"""FP8 handling for the Qwen3.8-Flash-Next-FP8 checkpoint (rev 236dfdf285).

What the header inventory shows (teacher-distillation-20261024/evidence/fp8_inventory.json):
* routed experts only: F8_E4M3 weight + BF16 `weight_scale_inv` on a 128 x 128 block grid,
  e.g. gate_proj (640, 2560) with scale (5, 20). Every other linear is BF16 (quantization_config
  modules_to_not_convert).
* the layer-1 n-gram table: 128 F8_E4M3 row shards (2,500,012 x 160) and ONE per-tensor BF16
  `weight_scale` of shape (1,).

Conventions are the ones transformers 5.17 applies (integrations/finegrained_fp8.py):
    dequant(W) = W_fp8 * scale_inv      broadcast per block (Fp8Dequantize._dequantize_one)
    row(i)     = E_fp8[i] * weight_scale                     (FP8Embedding.forward)
Both are multiplications; a division would silently give wrong teacher distributions, so the tests pin it.

The A30 (sm_80) has no FP8 matmul, so the runner dequantises one layer at a time into BF16.
"""
from __future__ import annotations

import math

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
BLOCK = 128


class FP8FormatError(ValueError):
    pass


def scale_grid(shape, block: int = BLOCK) -> tuple:
    rows, cols = shape[-2:]
    return (math.ceil(rows / block), math.ceil(cols / block))


def dequant_block(w: torch.Tensor, scale_inv: torch.Tensor, block: int = BLOCK,
                  out_dtype=torch.bfloat16) -> torch.Tensor:
    """W_fp8 (..., R, C) * scale_inv (..., ceil(R/b), ceil(C/b)) expanded over b x b blocks.

    Edge blocks may be partial (R or C not a multiple of b); the scale is expanded then cropped, which is
    the DeepSeek-V3 `weight_dequant` convention. Raises on a grid mismatch instead of guessing."""
    if w.dtype != FP8:
        raise FP8FormatError(f"expected float8_e4m3fn weight, got {w.dtype}")
    want = scale_grid(w.shape, block)
    if tuple(scale_inv.shape[-2:]) != want or scale_inv.shape[:-2] != w.shape[:-2]:
        raise FP8FormatError(f"scale grid {tuple(scale_inv.shape)} does not match weight {tuple(w.shape)} "
                             f"(want {w.shape[:-2] + want})")
    rows, cols = w.shape[-2:]
    s = scale_inv.float().repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    s = s[..., :rows, :cols]
    return (w.float() * s).to(out_dtype)


def quant_block(w: torch.Tensor, block: int = BLOCK) -> tuple:
    """Synthetic quantiser used only to build test checkpoints: per-block absmax -> E4M3, BF16 scale_inv.
    Mirrors how block-FP8 checkpoints are produced, so dequant_block(quant_block(W)) ~= W."""
    rows, cols = w.shape[-2:]
    gr, gc = scale_grid(w.shape, block)
    pad = torch.zeros(*w.shape[:-2], gr * block, gc * block, dtype=torch.float32)
    pad[..., :rows, :cols] = w.float()
    blocks = pad.unflatten(-2, (gr, block)).unflatten(-1, (gc, block))       # (..., gr, b, gc, b)
    amax = blocks.abs().amax(dim=(-3, -1)).clamp_min(1e-12)                   # (..., gr, gc)
    scale_inv = (amax / FP8_MAX).to(torch.bfloat16)
    s = scale_inv.float().repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    q = (pad / s).clamp(-FP8_MAX, FP8_MAX).to(FP8)[..., :rows, :cols].contiguous()
    return q, scale_inv


def quant_tensor(w: torch.Tensor) -> tuple:
    """Per-tensor E4M3 quantisation (the n-gram table format): returns (fp8 table, (1,) BF16 weight_scale)."""
    scale = (w.float().abs().amax().clamp_min(1e-12) / FP8_MAX).to(torch.bfloat16).reshape(1)
    q = (w.float() / scale.float()).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale


def gather_fp8_rows(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """index_select on an FP8 table via a uint8 view (CPU kernels for float8 gather are not guaranteed)."""
    if table.dtype != FP8:
        raise FP8FormatError(f"expected float8_e4m3fn table, got {table.dtype}")
    flat = ids.reshape(-1).long()
    if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= table.shape[0]):
        raise IndexError(f"row id out of range [0, {table.shape[0]})")
    rows = table.view(torch.uint8).index_select(0, flat).view(FP8)
    return rows.reshape(*ids.shape, table.shape[1])


class ShardedFP8Rows:
    """The n-gram table as the checkpoint stores it: equal-height FP8 row shards plus one per-tensor scale.

    Shards can be memory-mapped safetensors slices, so the 48 GiB table is never copied into a single
    buffer; only the gathered rows are materialised. Equivalent to Concatenate(dim=0) followed by
    FP8Embedding.forward (transformers' path), which tests check on small tables."""

    def __init__(self, shards, weight_scale: torch.Tensor):
        if not shards:
            raise FP8FormatError("no n-gram shards")
        h = shards[0].shape[0]
        for i, s in enumerate(shards):
            if s.dtype != FP8:
                raise FP8FormatError(f"shard {i} dtype {s.dtype}")
            if s.shape[1] != shards[0].shape[1]:
                raise FP8FormatError(f"shard {i} width {s.shape[1]} != {shards[0].shape[1]}")
            if i < len(shards) - 1 and s.shape[0] != h:
                raise FP8FormatError(f"shard {i} height {s.shape[0]} != {h} (only the last may differ)")
        if weight_scale.numel() != 1:
            raise FP8FormatError(f"n-gram weight_scale must be per-tensor (1,), got {tuple(weight_scale.shape)}")
        self.shards, self.h = list(shards), h
        self.rows = h * (len(shards) - 1) + shards[-1].shape[0]
        self.dim = shards[0].shape[1]
        self.scale = weight_scale.reshape(1)

    def lookup(self, ids: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
        flat = ids.reshape(-1).long()
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.rows):
            raise IndexError(f"n-gram id out of range [0, {self.rows})")
        out = torch.empty(flat.numel(), self.dim, dtype=torch.uint8)   # uint8 view: FP8 index_put is not portable
        shard_of = torch.div(flat, self.h, rounding_mode="floor")
        for s in torch.unique(shard_of).tolist():
            sel = (shard_of == s).nonzero(as_tuple=True)[0]
            out[sel] = gather_fp8_rows(self.shards[s], flat[sel] - s * self.h).view(torch.uint8)
        rows = out.view(FP8).to(self.scale.dtype) * self.scale        # transformers' FP8Embedding order
        return rows.to(out_dtype).reshape(*ids.shape, self.dim)
