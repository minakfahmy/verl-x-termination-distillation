"""PROTOTYPE batched evaluation generation (Phase 5.6). NOT PART OF THE FROZEN PROTOCOL: the frozen evaluation path is
kd/drivers.generate (one row at a time through hf_continue). This module is reachable only through
`tools/kd_drive.py eval --batched-prototype N`, which writes development-mode rows labelled PROTOTYPE_LABEL and can
never produce confirmatory rows, until the owner approves it and the pre-registration names it.

What it does: B prompts left-padded into one HF `generate` call; bench/sdgen.SDGenProcessor applies the same C4096
policy inline (think until </think> or the think budget; then the cue; answer up to the answer budget; stop). Prefill
uses sdgen.padded_prefill (chunked, generate's position rule). Greedy only (sample=False): sampled rows would need the
per-row seeded streams of sdgen and are not claimed equal to the frozen sampler.

Equivalence (tests/test_kd_batched_eval.py, tiny fp32 CPU model, greedy): every row's output tokens and its accounting
(closed naturally / forced / think / answer tokens / finish) equal the frozen per-row path's. Why it cannot be claimed
bit-identical on the GPU: a padded batch changes matmul shapes, and bf16 reductions are not associative, so logits can
differ in the last bits and an argmax near-tie can flip; the per-row path also re-prefills after the cue, while the
batched path forces the cue token by token in one cache. Equality must therefore be MEASURED on the real model
(dev items, both paths, same adapter) before any use; this module does not establish it.
"""
from __future__ import annotations

PROTOTYPE_LABEL = "PROTOTYPE batched generation: NOT part of the frozen protocol (owner approval required)"


def generate_greedy(backend, prompts: list, policy, *, batch_size: int, prefill_chunk: int | None = None) -> list:
    """[{"item_id", "output_token_ids", "sdgen"}] in prompt order. backend: the HFBackend interface (tok, fmt,
    model, stop_ids, pad_id)."""
    import torch
    from transformers import GenerationConfig, LogitsProcessorList
    from ..backends import hf_prefill as hp
    from ..bench import sdgen as sg
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    tok = backend.tok
    close = tok.convert_tokens_to_ids(policy.think_close)
    cue = sg.cue_token_ids(tok, policy.cue, close)
    stops = list(backend.stop_ids)
    pad = int(getattr(backend, "pad_id", 0))
    dev = next(backend.model.parameters()).device
    out = []
    for b0 in range(0, len(prompts), batch_size):
        batch = prompts[b0:b0 + batch_size]
        rows = [backend.fmt.format(p["prompt"]).ids for p in batch]
        p = sg.SDGenProcessor([0] * len(batch), think_close_id=close, cue_ids=cue, think_budget=policy.think_budget,
                              answer_budget=policy.answer_budget, stop_ids=stops, sample=False)
        ids, mask = sg.left_pad(rows, pad)
        cache = hp.new_cache(backend.model)
        x, m, _ = sg.padded_prefill(backend.model, cache, ids, mask, prefill_chunk or policy.prefill_chunk, dev)
        backend.model.generation_config = GenerationConfig(
            do_sample=False, max_new_tokens=sg.max_new_tokens_for(policy.think_budget, len(cue), policy.answer_budget),
            eos_token_id=stops, pad_token_id=pad, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            o = backend.model.generate(input_ids=x, attention_mask=m, past_key_values=cache,
                                       logits_processor=LogitsProcessorList([p]))
        for i, (pr, s) in enumerate(zip(batch, p.summary())):
            seq = o[i, x.shape[1]:].tolist()
            first = next((j for j, t in enumerate(seq) if t in stops), None)
            seq = seq[:first + 1] if first is not None else seq
            if s["answer_capped"] and seq and seq[-1] in stops:
                seq = seq[:-1]           # the processor forces a stop at the answer cap; the frozen row ends without it
            out.append({"item_id": pr["item_id"], "output_token_ids": seq, "sdgen": s, "label": PROTOTYPE_LABEL,
                        "batch_size": len(batch)})
    return out
