"""Shared CPU fixtures for the tests/test_kd_*.py suites: one tiny synthetic Flash-Next-layout teacher checkpoint
per process, a tiny Qwen3.5 student with the same 160-token vocabulary, and structured synthetic rollouts.

Token ids (synthetic vocabulary): 0 pad, 1 bos, 2 eos, 3 <|im_end|>, 4 <think>, 5 </think>, 6 newline."""
import atexit
import shutil
import tempfile

import torch

PAD, BOS, EOS, IM_END, THINK, CLOSE, NL = 0, 1, 2, 3, 4, 5, 6
VOCAB = 160
_CACHE = {}


def teacher_ckpt():
    """(root, fp32 reference model with the dequantised weights, original model)."""
    if "teacher" not in _CACHE:
        from verlx_harness.kd import synth
        cfg = synth.tiny_text_config()
        m = synth.reference_model(cfg, seed=0)
        root = tempfile.mkdtemp(prefix="kd-teacher-")
        atexit.register(shutil.rmtree, root, True)
        info = synth.write_checkpoint(m, root)
        ref = synth.dequantised_reference(m, info["dequantised"])
        ref.config._attn_implementation = "sdpa"
        _CACHE["teacher"] = (root, ref, m)
    return _CACHE["teacher"]


def tiny_student(seed=0):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, full_attention_interval=4, max_position_embeddings=4096,
        layer_types=["linear_attention"] * 3 + ["full_attention"], dtype="float32",
        bos_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD)
    cfg._attn_implementation = "sdpa"
    m = Qwen3_5ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)
    return m


def with_lora(model, r=4):
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules="all-linear",
                                            init_lora_weights=True))


def rollout(seed, prompt_len=12, reasoning_len=60, answer_len=10, nl_every=7):
    """prompt + <think> + reasoning (a newline every nl_every tokens) + </think> NL + answer + <|im_end|>."""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda n: torch.randint(10, VOCAB, (n,), generator=g).tolist()  # noqa: E731
    prompt = [BOS] + rnd(prompt_len - 1)
    reasoning = rnd(reasoning_len)
    for i in range(nl_every - 1, reasoning_len, nl_every):
        reasoning[i] = NL
    answer = rnd(answer_len)
    ids = prompt + [THINK] + reasoning + [CLOSE, NL] + answer + [IM_END]
    close = len(prompt) + 1 + reasoning_len
    return {"example_id": f"ex{seed}", "problem_id": f"p{seed // 2}", "ids": ids, "prompt_len": len(prompt),
            "score_from": len(prompt) + 1, "think_start": len(prompt), "verified_stop": close,
            "stop_kind": "natural", "close_pos": close, "answer_ids": answer + [IM_END], "split": "train"}


def decode(ids):
    return " ".join(f"t{int(i)}" for i in ids)
