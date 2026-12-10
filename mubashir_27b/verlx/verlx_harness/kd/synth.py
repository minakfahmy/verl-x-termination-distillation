"""Tiny synthetic Qwen4-Exp checkpoints in the REAL Flash-Next-FP8 on-disk layout, for CPU tests and dry runs.

Same naming (model.language_model.*, per-expert gate/up/down, n-gram shard_K + one weight_scale, lm_head,
ignored model.visual.* and mtp.*), same formats (block-FP8 experts with BF16 weight_scale_inv, FP8 n-gram rows,
BF16 everything else), sharded across several safetensors files with an index. Dimensions are chosen so the
expert matrices span several 128 x 128 blocks including partial edge blocks.

Random weights only: this is not a Qwen model and running it is not Qwen inference.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import fp8 as F8


def tiny_text_config(**over):
    from transformers import Qwen4ExpTextConfig
    kw = dict(vocab_size=160, hidden_size=192, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
              head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
              linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=160,
              shared_expert_intermediate_size=64, num_experts_per_tok=2, num_experts=8,
              layer_types=["linear_attention"] * 3 + ["full_attention"], hc_count=4, hc_lowrank=8,
              ple_layer_ids=[2], ple_embed_dim=64, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50,
              make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1,
              indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4, output_gate_type="sigmoid",
              rope_parameters={"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                               "rope_theta": 10000000, "rope_type": "default"},
              max_position_embeddings=4096, eos_token_id=2, bos_token_id=1, pad_token_id=0, dtype="float32",
              full_attention_interval=4, tie_word_embeddings=False)
    kw.update(over)
    cfg = Qwen4ExpTextConfig(**kw)
    cfg._attn_implementation = "eager"
    return cfg


def reference_model(cfg, seed: int = 0, sharpen: float = 4.0):
    """A randomly initialised fp32 Qwen4ExpForCausalLM. lm_head is sharpened so distributions are peaked
    enough for top-k truncation and closure probabilities to be informative."""
    from transformers import Qwen4ExpForCausalLM
    torch.manual_seed(seed)
    m = Qwen4ExpForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(sharpen)
        for n, p in m.named_parameters():          # random init leaves some norms at exactly 1/0; perturb so a
            if n.endswith("norm.weight") or n.endswith("layernorm.weight"):   # wrong mapping is detectable
                p.add_(0.05 * torch.randn_like(p))
    return m


def write_checkpoint(model, root, files: int = 3, with_noise_tensors: bool = True) -> dict:
    """Write `model` in the Flash-Next-FP8 layout. Returns {"dequantised": state dict the streamed teacher must
    reproduce exactly (experts and n-gram passed through FP8), "names": checkpoint tensor names}."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    sd = model.state_dict()
    out, deq = {}, {}
    for k, v in sd.items():
        if k.endswith("inv_freq"):
            continue
        if ".mlp.experts.gate_up_proj" in k:
            L = k.split(".")[2]
            I = cfg.moe_intermediate_size
            for e in range(v.shape[0]):
                for kind, w in (("gate", v[e, :I]), ("up", v[e, I:])):
                    q, s = F8.quant_block(w)
                    out[f"model.language_model.layers.{L}.mlp.experts.{e}.{kind}_proj.weight"] = q
                    out[f"model.language_model.layers.{L}.mlp.experts.{e}.{kind}_proj.weight_scale_inv"] = s
            deq[k] = torch.stack([torch.cat([F8.dequant_block(out[f"model.language_model.layers.{L}.mlp.experts.{e}.{kd}_proj.weight"],
                                                              out[f"model.language_model.layers.{L}.mlp.experts.{e}.{kd}_proj.weight_scale_inv"],
                                                              out_dtype=torch.float32) for kd in ("gate", "up")])
                                  for e in range(v.shape[0])])
            continue
        if ".mlp.experts.down_proj" in k:
            L = k.split(".")[2]
            ws = []
            for e in range(v.shape[0]):
                q, s = F8.quant_block(v[e])
                out[f"model.language_model.layers.{L}.mlp.experts.{e}.down_proj.weight"] = q
                out[f"model.language_model.layers.{L}.mlp.experts.{e}.down_proj.weight_scale_inv"] = s
                ws.append(F8.dequant_block(q, s, out_dtype=torch.float32))
            deq[k] = torch.stack(ws)
            continue
        if k.endswith("ngram_embedding.weight"):
            pre = "model.language_model." + k[len("model."):-len(".weight")]
            q, s = F8.quant_tensor(v)
            parts = cfg.split_ngram_parts
            if v.shape[0] % parts:
                raise ValueError("tiny n-gram table must split evenly")
            for i, chunk in enumerate(q.view(torch.uint8).chunk(parts, dim=0)):
                out[f"{pre}.shard_{i}.weight"] = chunk.contiguous().view(F8.FP8)
            out[f"{pre}.weight_scale"] = s
            deq[k] = (q.to(torch.bfloat16) * s).float()
            continue
        name = k if k.startswith("lm_head.") else "model.language_model." + k[len("model."):]
        t = v if not v.is_floating_point() else v.to(torch.bfloat16)
        out[name] = t.contiguous()
        deq[k] = t.float() if t.is_floating_point() else t
    if with_noise_tensors:                               # present in the real checkpoint, ignored for text scoring
        out["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 3, dtype=torch.bfloat16)
        out["mtp.fc_hidden.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    names = sorted(out)
    weight_map = {}
    for j in range(files):
        part = {n: out[n] for n in names[j::files]}
        fname = f"model-{j + 1:05d}-of-{files:05d}.safetensors"
        save_file(part, str(root / fname))
        weight_map.update({n: fname for n in part})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    from transformers import Qwen4ExpConfig
    full = Qwen4ExpConfig(text_config=cfg.to_dict(), vision_config={"depth": 1, "hidden_size": 8, "intermediate_size": 8,
                                                                    "num_heads": 1, "out_hidden_size": cfg.hidden_size})
    d = full.to_dict()
    d["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    (root / "config.json").write_text(json.dumps(d, indent=1))
    for f in ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "chat_template.jinja"):
        (root / f).write_text(f"synthetic {f}\n")
    return {"dequantised": deq, "names": names}


def dequantised_reference(model, deq: dict):
    """A copy of `model` carrying exactly the weights the checkpoint encodes (BF16/FP8 round trip), in fp32."""
    import copy
    ref = copy.deepcopy(model)
    with torch.no_grad():
        missing, unexpected = ref.load_state_dict({k: v for k, v in deq.items()}, strict=False)
    if unexpected or [m for m in missing if not m.endswith("inv_freq")]:
        raise RuntimeError(f"reference load mismatch: missing {missing} unexpected {unexpected}")
    return ref
