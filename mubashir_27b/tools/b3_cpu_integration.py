"""B3 CPU integration check: the real libraries, the real tokenizer and template, no real weights.

Runs inside a CPU-only Slurm job (no GPU) with the locked transformers/torch environment:
  1. environment drift guard against configs/env.lock.json;
  2. the real Qwen3.8 tokenizer + chat template through ULTRON's ChatFormatter, for every dev
     prompt and both arms: template hash, special ids, assistant prefixes, round trip, token
     counts against the context budget;
  3. the real model *configuration* instantiated on the meta device (no memory, no weights):
     class resolution, exact parameter counts by kind, NF4 footprint and KV/state estimates;
  4. a tiny randomly initialised model of the SAME architecture class (Qwen3_5ForCausalLM,
     3 Gated DeltaNet + 1 gated attention layer, real vocabulary) saved locally, then driven
     through HFBackend + TorchRuntime on CPU: real transformers generate(), stop / length /
     timeout classification, left-padding equivalence, full runner + evaluate round trip.
Only bitsandbytes NF4 kernels and CUDA remain untested; they need the GPU pilot.

    python -B -s tools/b3_cpu_integration.py --model-dir DIR --suite SUITE --out OUT_DIR
Model files are only read (tokenizer/config files); weight shards are never opened.
"""
import argparse
import copy
import json
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultron_eval.backends import Request                                  # noqa: E402
from ultron_eval.backends.hf import ChatFormatter, HFBackend, decode       # noqa: E402
from ultron_eval.envcheck import check                                    # noqa: E402
from ultron_eval.suite import Suite                                       # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "chat_template.jinja")
RESULTS = {"checks": [], "facts": {}}


def cfg(kind, name):
    with open(os.path.join(REPO, "configs", kind, f"{name}.json")) as f:
        return json.load(f)


def ok(name, cond, detail=None):
    RESULTS["checks"].append({"check": name, "pass": bool(cond), "detail": detail})
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail is not None else ""), flush=True)
    return cond


def fact(key, value):
    RESULTS["facts"][key] = value
    print(f"  fact {key} = {json.dumps(value)[:300]}", flush=True)


def step_env():
    env = check(os.path.join(REPO, "configs", "env.lock.json"))
    ok("env: critical packages and python match the lock", env["ok"], env["problems"])
    ok("env: full package set identical to the lock",
       env["installed_packages_sha256"] == env["lock_packages_sha256"], env["non_critical_diffs"])


def step_tokenizer(model_dir, suite_dir, qwen):
    from ultron_eval.backends.hf_torch import TorchRuntime
    tok = TorchRuntime().load_tokenizer(model_dir)
    fact("tokenizer_class", type(tok).__name__)
    fact("tokenizer_len", len(tok))
    ids = {t: tok.convert_tokens_to_ids(t) for t in qwen["special_tokens"]}
    ok("tokenizer: special token ids match the model config", ids == qwen["special_tokens"], ids)
    ok("tokenizer: '<think>' encodes to one token", tok.encode("<think>", add_special_tokens=False) == [248068])
    ok("tokenizer: no BOS is added", tok.encode("hi", add_special_tokens=True) == tok.encode("hi", add_special_tokens=False))
    suite = Suite(suite_dir)
    items = suite.items("dev", suite.tasks, True)
    budget = qwen["max_context_tokens"]
    for arm, want_prefix in (("N", "<think>\n\n</think>\n\n"), ("T", "<think>\n")):
        gen = cfg("gen", arm)
        fmt = ChatFormatter(tok, qwen, gen)
        ok(f"arm {arm}: chat template SHA-256 matches", fmt.template_sha256 == qwen["chat"]["template_sha256"])
        lens, prefixes = [], set()
        for it in items:
            f = fmt.format(it["prompt"])
            lens.append(len(f.ids))
            prefixes.add(f.assistant_prefix)
        ok(f"arm {arm}: assistant prefix", prefixes == {want_prefix}, sorted(prefixes))
        ok(f"arm {arm}: every dev prompt + max_new_tokens fits {budget}",
           max(lens) + gen["max_new_tokens"] <= budget, {"max_prompt": max(lens), "max_new": gen["max_new_tokens"]})
        fact(f"prompt_tokens_dev_arm_{arm}", {"n": len(lens), "min": min(lens), "max": max(lens),
                                              "mean": round(sum(lens) / len(lens), 1)})
        sample = fmt.format(items[0]["prompt"]).text
        fact(f"rendered_example_arm_{arm}", {"head": sample[:260], "tail": sample[-160:]})
        if arm == "T":
            ok("arm T: system turn carries the low-effort instruction",
               "Reasoning effort is set to low" in sample.split("<|im_start|>user", 1)[0])
        else:
            ok("arm N: no system turn (system_prompt null, thinking off)", "<|im_start|>system" not in sample)
    return tok


def step_meta_model(model_dir):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    conf = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(conf)
    ok("meta: AutoModelForCausalLM resolves to Qwen3_5ForCausalLM", type(m).__name__ == "Qwen3_5ForCausalLM",
       type(m).__name__)
    tc = m.config
    kinds = {"decoder_linear": 0, "embed_tokens": 0, "lm_head": 0, "other": 0}
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":
            kinds["decoder_linear"] += mod.weight.numel()
    for name, p in m.named_parameters():
        if "embed_tokens" in name:
            kinds["embed_tokens"] += p.numel()
        elif name.startswith("lm_head"):
            kinds["lm_head"] += p.numel()
    total = sum(p.numel() for p in m.parameters())
    kinds["other"] = total - kinds["decoder_linear"] - kinds["embed_tokens"] - kinds["lm_head"]
    fact("text_model_parameters", total)
    fact("parameters_by_kind", kinds)
    # NF4: 4 bits per weight + double-quantized absmax (8-bit per 64-block + fp32 per 256 blocks)
    nf4 = kinds["decoder_linear"] * (0.5 + (8 / 64 + 32 / (64 * 256)) / 8)
    bf16 = 2 * (total - kinds["decoder_linear"])
    fact("estimated_nf4_weight_bytes", {"quantized_linear": int(nf4), "bf16_rest": int(bf16),
                                        "total_GiB": round((nf4 + bf16) / 2 ** 30, 2)})
    n_full = sum(1 for t in tc.layer_types if t == "full_attention")
    kv_per_token = n_full * 2 * tc.num_key_value_heads * tc.head_dim * 2
    lin = len(tc.layer_types) - n_full
    state = lin * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4
    conv_dim = 2 * tc.linear_num_key_heads * tc.linear_key_head_dim + tc.linear_num_value_heads * tc.linear_value_head_dim
    conv = lin * conv_dim * tc.linear_conv_kernel_dim * 2
    fact("kv_cache_bytes_per_token_bf16", kv_per_token)
    fact("linear_attention_state_bytes_per_sequence", {"recurrent_fp32": state, "conv_bf16": conv})
    del m


def tiny_model(model_dir, out):
    """Same class and wiring as the real model, tiny widths, real vocabulary; random weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    tc = copy.deepcopy(AutoConfig.from_pretrained(model_dir, local_files_only=True).text_config)
    tc.update(dict(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                   layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2,
                   num_key_value_heads=1, linear_num_key_heads=1, linear_num_value_heads=2,
                   mtp_num_hidden_layers=0))
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(tc, dtype=torch.float32)
    path = os.path.join(out, "tiny-qwen3_5")
    m.save_pretrained(path)
    for name in TOKENIZER_FILES:
        shutil.copyfile(os.path.join(model_dir, name), os.path.join(path, name))
    return path, type(m).__name__


def step_tiny(model_dir, suite_dir, out, qwen):
    import torch
    path, cls = tiny_model(model_dir, out)
    ok("tiny: random model of the real architecture class built and saved", cls == qwen["architecture"], cls)
    spec = dict(qwen, path=path, integrity_manifest=None, device="cpu",
                quantization={"method": "none", "dtype": "float32"}, max_context_tokens=8192)
    gen = dict(cfg("gen", "N"), max_new_tokens=6, timeout_s=600)
    suite = Suite(suite_dir)
    items = suite.items("dev", ["logic.knights", "planning.blocksworld"], False)[:3]
    t0 = time.monotonic()
    b = HFBackend(spec, gen, {"items": items, "batch_size": 3})
    fact("tiny_backend_init_s", round(time.monotonic() - t0, 2))
    d = b.describe()
    ok("tiny: load metrics recorded (CPU: no GPU memory fields invented)",
       d["load"]["architecture"] == cls and "allocated_after_load_bytes" not in d["load"], d["load"])
    fact("runtime_environment", d["runtime"])
    reqs = [Request(i["item_id"], i["task"], i["prompt"], 1, 1) for i in items]

    single = [b.generate([r])[0] for r in reqs]
    ok("tiny: bs=1 rows finish by length with 6 tokens",
       all(g.finish_reason == "length" and g.n_output_tokens == 6 for g in single),
       [(g.finish_reason, g.n_output_tokens) for g in single])
    ok("tiny: text = template prefix + decoded continuation",
       all(g.text == "<think>\n\n</think>\n\n" + decode(b.tok, g.meta["output_token_ids"]) for g in single))
    batch = b.generate(reqs)
    lens = [g.n_prompt_tokens for g in batch]
    ok("tiny: batch has different prompt lengths (left padding exercised)", len(set(lens)) > 1, lens)
    same = [s.meta["output_token_ids"] == g.meta["output_token_ids"] for s, g in zip(single, batch)]
    fact("tiny_greedy_bs1_vs_bs3_identical_rows", same)

    # Padding leakage probe: last-position logits of a prompt alone vs. left-padded in a batch.
    f0, f1 = b.fmt.format(items[0]["prompt"]), b.fmt.format(items[1]["prompt"])
    short, long_ = sorted([list(f0.ids), list(f1.ids)], key=len)
    pad = len(long_) - len(short)
    with torch.inference_mode():
        alone = b.model(input_ids=torch.tensor([short])).logits[0, -1]
        both = b.model(input_ids=torch.tensor([[b.pad_id] * pad + short, long_]),
                       attention_mask=torch.tensor([[0] * pad + [1] * len(short), [1] * len(long_)])).logits[0, -1]
    diff = (alone - both).abs().max().item()
    fact("left_padding_max_abs_logit_diff_fp32", diff)
    ok("tiny: left padding does not leak into a row (fp32 logits within 1e-3)", diff < 1e-3, diff)

    # Stop path through the real generate(): force <|im_end|> on row 0 from its 3rd step.
    calls = {"n": 0}

    def force_stop(_mod, _inp, logits):
        calls["n"] += 1
        if calls["n"] >= 3:
            logits[0, -1, 248046] += 1e4
        return logits
    h = b.model.lm_head.register_forward_hook(force_stop)
    try:
        mixed = b.generate(reqs)
    finally:
        h.remove()
    ok("tiny: row 0 stops on <|im_end|> after 2 tokens; stop token counted, not in text",
       mixed[0].finish_reason == "stop" and mixed[0].n_output_tokens == 3
       and mixed[0].meta["stop_token_id"] == 248046 and "<|im_end|>" not in mixed[0].text,
       (mixed[0].finish_reason, mixed[0].n_output_tokens, mixed[0].text[-40:]))
    ok("tiny: other rows of the same batch still finish by length (padding after a stop ignored)",
       all(g.finish_reason == "length" for g in mixed[1:]), [g.finish_reason for g in mixed[1:]])
    b.close()

    tb = HFBackend(spec, dict(gen, timeout_s=1e-4, max_new_tokens=50), {"items": items, "batch_size": 1})
    g = tb.generate(reqs[:1])[0]
    ok("tiny: MaxTimeCriteria stop is classified as timeout (partial text kept)",
       g.finish_reason == "timeout" and 0 < g.n_output_tokens < 50, (g.finish_reason, g.n_output_tokens))
    tb.close()

    # Full B2 round trip with the real backend class (CPU, inside Slurm).
    from ultron_eval.evaluate import evaluate
    from ultron_eval.runner import run
    run_dir = os.path.join(out, "runs", "tiny-e2e")
    s = run(suite_dir, run_dir, spec, gen, "dev", tasks=["logic.knights"], variants=False,
            batch_size=4, log=print)
    ok("tiny: runner completes with the hf backend", s["status"] == "complete", s)
    q, perf, scored = evaluate(run_dir, suite_dir)
    sess = q["provenance"]["sessions"][0]
    ok("tiny: provenance records backend identity, tokenizer and settings",
       sess["backend"]["backend_version"] == "hf-1"
       and sess["backend"]["tokenizer"]["chat_template_sha256"] == qwen["chat"]["template_sha256"], sess["backend"]["load"])
    ok("tiny: every item scored (random model: wrong answers, never errors)",
       len(scored) == s["planned_in_shard"] and all(r["category"] != "error" for r in scored),
       sorted({r["category"] for r in scored}))
    fact("tiny_perf_output_tokens_per_s_cpu", perf["output_tokens_per_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    qwen = cfg("models", "qwen3.8-27b-nf4")
    steps = [("env", lambda: step_env()),
             ("tokenizer", lambda: step_tokenizer(a.model_dir, a.suite, qwen)),
             ("meta_model", lambda: step_meta_model(a.model_dir)),
             ("tiny_model", lambda: step_tiny(a.model_dir, a.suite, a.out, qwen))]
    for name, fn in steps:
        print(f"== {name}", flush=True)
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one failing step must not hide the others
            traceback.print_exc()
            ok(f"{name}: step raised", False, f"{type(e).__name__}: {e}"[:500])
    failed = [c for c in RESULTS["checks"] if not c["pass"]]
    RESULTS["summary"] = {"checks": len(RESULTS["checks"]), "failed": len(failed)}
    with open(os.path.join(a.out, "b3_cpu_integration.json"), "x") as f:
        json.dump(RESULTS, f, indent=2, sort_keys=True, default=str)
    print(json.dumps(RESULTS["summary"]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
