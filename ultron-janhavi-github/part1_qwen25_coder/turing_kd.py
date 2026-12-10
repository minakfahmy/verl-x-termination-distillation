"""
ULTRON individual track on Turing: Qwen2.5-Coder-1.5B student, Qwen2.5-Coder-7B teacher, S vs D1 on MBPP.
Same code as ultron_kd_colab.ipynb. Run it through Slurm with run_kd.sbatch, never on the login node.

Settings you can change from the sbatch line (no code edits needed):
  OUT_DIR           folder for results (default: ultron_kd)
  N_EVAL_PROBLEMS   evaluation problems from the MBPP test split (default: 100)
  N_TRAIN_PROBLEMS  training problems (default: all of train + validation)
  STOP_AFTER        last stage to run: 5 = stop before training (default), 8 = run everything
"""


# ======================================================================
# ULTRON individual track: S vs D1 distillation on a small Qwen coder (Colab)
# ======================================================================


# ======================================================================
# Stage 1 · Setup
# ======================================================================

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for deterministic training
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json, re, sys, time, random, subprocess, tempfile, gc
from collections import defaultdict
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel

# ---- where results go (Google Drive survives disconnects) ----
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/ultron_kd"
except ImportError:
    OUT = os.environ.get("OUT_DIR", "ultron_kd")
os.makedirs(OUT, exist_ok=True)

# ---- models ----
STUDENT = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-Coder-7B-Instruct"

# ---- data ----
TRAIN_SPLITS = ["train", "validation"]   # used ONLY to build training rows
N_TRAIN_PROBLEMS = int(os.environ["N_TRAIN_PROBLEMS"]) if os.environ.get("N_TRAIN_PROBLEMS") else None
TRAIN_SAMPLES = 4                         # attempts per training problem
EVAL_SPLIT = "test"                       # used ONLY for evaluation
N_EVAL_PROBLEMS = int(os.environ.get("N_EVAL_PROBLEMS", "100"))
EVAL_SAMPLES = 2                          # attempts per evaluation problem

# ---- generation (identical for T0, S and D1) ----
MAX_NEW = 512          # token limit per answer
TEMPERATURE, TOP_P = 0.7, 0.95
BATCH = 8              # problems per generate() call; lower to 4 if "out of memory"

# ---- distillation and training ----
TOP_K = 16             # teacher words stored per position (the team study uses 64)
LAMBDA = 0.75          # D1 = LAMBDA * CE + (1 - LAMBDA) * KL
LR = 1e-4              # practice value; the team's learning rate is not yet signed
LORA_R, LORA_ALPHA = 16, 32
SEED = 0
STOP_AFTER = int(os.environ.get("STOP_AFTER", "5"))

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
DEVICE = "cuda"
# T4 and V100 GPUs (compute capability below 8) do not support bfloat16 well, so use float16 there
DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
GPU_NAME = torch.cuda.get_device_name(0)
print("GPU:", GPU_NAME, "| dtype:", DTYPE, "| saving to:", OUT)

tok = AutoTokenizer.from_pretrained(STUDENT)
tok.padding_side = "left"                       # needed for batched generation
END_ID = tok.convert_tokens_to_ids("<|im_end|>")  # Qwen's "end of answer" token: our stop signal
STOP_IDS = [END_ID, tok.convert_tokens_to_ids("<|endoftext|>")]
PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else STOP_IDS[1]

def load_mbpp(splits, n=None):
    splits = [splits] if isinstance(splits, str) else splits
    probs = [p for s in splits for p in load_dataset("google-research-datasets/mbpp", "sanitized", split=s)]
    return probs[:n] if n else probs

def make_prompt(p):
    q = (p["prompt"].strip() + "\n\nYour code must pass this test:\n" + p["test_list"][0]
         + "\n\nWrite the Python function in one ```python code block.")
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True)

def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None

def run_tests(code, p, timeout=10):
    if code is None:
        return False
    src = "\n".join(p["test_imports"]) + "\n" + code + "\n\n" + "\n".join(p["test_list"]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(src)
        try:
            return subprocess.run([sys.executable, path], cwd=d, capture_output=True,
                                  timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False

def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

@torch.no_grad()
def rollouts(model, problems, samples, out_path, seed=SEED):
    # Generate `samples` answers per problem, grade them, append one JSON line per attempt.
    done = {r["task_id"] for r in load_rows(out_path)} if os.path.exists(out_path) else set()
    todo = [p for p in problems if p["task_id"] not in done]
    print(f"{len(done)} problems already saved, {len(todo)} to do -> {out_path}")
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with open(out_path, "a") as f:
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            enc = tok([make_prompt(p) for p in batch], return_tensors="pt", padding=True).to(DEVICE)
            torch.manual_seed(seed * 100003 + batch[0]["task_id"])   # same randomness for every model
            t0 = time.time()
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE,
                                 top_p=TOP_P, num_return_sequences=samples,
                                 eos_token_id=STOP_IDS, pad_token_id=PAD_ID)
            secs = time.time() - t0
            gen = out[:, enc["input_ids"].shape[1]:].tolist()
            for i, ids in enumerate(gen):
                j = i // samples                                  # which problem this answer belongs to
                p = batch[j]
                stop = next((k for k, t in enumerate(ids) if t in STOP_IDS), None)
                finished = stop is not None
                ids = ids[:stop + 1] if finished else ids          # keep the stop token itself
                text = tok.decode(ids, skip_special_tokens=True)
                code = extract_code(text)
                passed = run_tests(code, p)
                mask = enc["attention_mask"][j].bool()
                f.write(json.dumps({
                    "task_id": p["task_id"], "sample": i % samples,
                    "finished": finished, "has_code": code is not None,
                    "completed": finished and code is not None, "passed": passed,
                    "n_tokens": len(ids), "batch_key": batch[0]["task_id"], "batch_secs": secs,
                    "prompt_ids": enc["input_ids"][j][mask].tolist(), "completion_ids": ids,
                }) + "\n")
            f.flush()
            print(f"  {b + len(batch)}/{len(todo)} problems, {secs:.0f}s for this batch")
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = out_path + ".meta.json"
    if todo:
        json.dump({"gpu": GPU_NAME, "peak_gib": round(peak, 2), "max_new": MAX_NEW,
                   "temperature": TEMPERATURE, "top_p": TOP_P, "seed": seed}, open(meta, "w"))

def summary(path, name):
    rows = load_rows(path)
    n = len(rows)
    c = lambda k: sum(r[k] for r in rows)
    probs = defaultdict(list)
    for r in rows:
        probs[r["task_id"]].append(r["passed"])
    pass1 = sum(sum(v) / len(v) for v in probs.values()) / len(probs)
    secs = {r["batch_key"]: r["batch_secs"] for r in rows}
    print(f"{name}: {len(probs)} problems, {n} attempts")
    print(f"  pass@1 = {pass1:.3f}   (passed {c('passed')}/{n} attempts)")
    print(f"  task completion = {c('completed')}/{n}   truncated at limit = {n - c('finished')}/{n}")
    print(f"  mean answer length = {c('n_tokens') / n:.0f} tokens   speed = {c('n_tokens') / sum(secs.values()):.0f} tokens/s")

def free(*objs):
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()

print("helpers ready; stop token id:", END_ID)

def bucketed_kl(logp_s, top_ids, top_logp_t, end_logp_t, end_id, eps=1e-12):
    # KL(teacher || student) over buckets: teacher's top-k words, the stop token on its own, and "everything else".
    keep = (top_ids != end_id).float()                 # the stop token always gets its own bucket
    pt_top = top_logp_t.exp() * keep
    pt_end = end_logp_t.exp()
    pt_tail = (1 - pt_top.sum(-1) - pt_end).clamp_min(eps)
    ps_top = logp_s.gather(-1, top_ids).exp() * keep
    ps_end = logp_s[:, end_id].exp()
    ps_tail = (1 - ps_top.sum(-1) - ps_end).clamp_min(eps)
    kl = (pt_top * ((pt_top + eps).log() - (ps_top + eps).log())).sum(-1)
    kl = kl + pt_end * ((pt_end + eps).log() - (ps_end + eps).log())
    kl = kl + pt_tail * (pt_tail.log() - ps_tail.log())
    return kl.mean()                                   # average over answer positions

g = torch.Generator().manual_seed(0)
a = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
b = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
top = a.topk(8, -1)
same = bucketed_kl(a, top.indices, top.values, a[:, 7], 7).item()
diff = bucketed_kl(b, top.indices, top.values, a[:, 7], 7).item()
print(f"KL(same) = {same:.6f} (should be ~0)   KL(different) = {diff:.4f} (should be > 0)")
assert abs(same) < 1e-5 and diff > 0


# ======================================================================
# Stage 2 · Baseline T0 (untrained student on the test split)
# ======================================================================

eval_problems = load_mbpp(EVAL_SPLIT, N_EVAL_PROBLEMS)
train_problems = load_mbpp(TRAIN_SPLITS, N_TRAIN_PROBLEMS)
overlap = {p["task_id"] for p in eval_problems} & {p["task_id"] for p in train_problems}
assert not overlap, f"train/test overlap: {overlap}"      # contamination check: must be empty
print(len(train_problems), "training problems |", len(eval_problems), "evaluation problems | overlap: 0")

student = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=DTYPE, device_map={"": 0})
rollouts(student, eval_problems, EVAL_SAMPLES, f"{OUT}/eval_T0.jsonl")
summary(f"{OUT}/eval_T0.jsonl", "T0 (untrained)")


# ======================================================================
# Stage 3 · Student attempts on the training problems
# ======================================================================

rollouts(student, train_problems, TRAIN_SAMPLES, f"{OUT}/rollouts_train.jsonl", seed=SEED + 1)
summary(f"{OUT}/rollouts_train.jsonl", "training attempts")
free(student); student = None


# ======================================================================
# Stage 4 · Verified rows
# ======================================================================

rows_path = f"{OUT}/train_rows.jsonl"
if not os.path.exists(rows_path):
    rows = [r for r in load_rows(f"{OUT}/rollouts_train.jsonl") if r["passed"]]
    for r in rows:
        if not r["finished"]:
            r["completion_ids"] = r["completion_ids"] + [END_ID]
    random.Random(SEED).shuffle(rows)
    with open(rows_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
rows = load_rows(rows_path)
print(f"{len(rows)} verified rows from {len({r['task_id'] for r in rows})} problems "
      f"({sum(r['finished'] for r in rows)} stopped by themselves, {sum(not r['finished'] for r in rows)} cut at the limit)")
if len(rows) < 40:
    print("WARNING: fewer than 40 rows. Training will barely change the model; add problems or attempts.")


# ======================================================================
# Stage 5 · Teacher scoring (7B teacher: full bf16 on GPUs over 20 GB, 4-bit on a 16 GB T4)
# ======================================================================

scores_path = f"{OUT}/teacher_scores.pt"
V_S = AutoConfig.from_pretrained(STUDENT).vocab_size     # student's output width
V_T = AutoConfig.from_pretrained(TEACHER).vocab_size
assert AutoTokenizer.from_pretrained(TEACHER).get_vocab() == tok.get_vocab(), "tokenizers differ: stop"
print(f"same tokenizer: yes | output widths: student {V_S}, teacher {V_T} (extra teacher slots are unused padding)")

if not os.path.exists(scores_path):
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gpu_gib > 20 and DTYPE == torch.bfloat16:
        # big GPU (A30, L40S, A100...): full-precision teacher loaded straight onto the GPU, little CPU memory
        teacher = AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=DTYPE, device_map={"": 0},
                                                       low_cpu_mem_usage=True).eval()
        print(f"teacher loaded in bf16 on a {gpu_gib:.0f} GB GPU")
    else:
        # small GPU (Colab T4): 4-bit teacher so it fits in 16 GB
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=DTYPE)
        teacher = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=bnb, device_map={"": 0},
                                                       low_cpu_mem_usage=True).eval()
        print(f"teacher loaded in 4-bit on a {gpu_gib:.0f} GB GPU")
    scores = []
    with torch.no_grad():
        for k, r in enumerate(rows):
            ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
            P = len(r["prompt_ids"])
            logp = torch.log_softmax(teacher(ids).logits[0, P - 1:-1].float(), -1)  # position t predicts token t+1
            logp = logp[:, :V_S]                         # keep only token ids the student also has
            top = logp.topk(TOP_K, -1)
            scores.append({"top_ids": top.indices.to(torch.int32).cpu(), "top_logp": top.values.cpu(),
                           "end_logp": logp[:, END_ID].cpu()})
            if (k + 1) % 25 == 0:
                print(f"  scored {k + 1}/{len(rows)}")
    torch.save(scores, scores_path)
    free(teacher); teacher = None
scores = torch.load(scores_path)
assert len(scores) == len(rows)
mass = torch.cat([s["top_logp"].exp().sum(-1) for s in scores])
print(f"teacher scores ready: {len(scores)} rows | median share of probability inside the top-{TOP_K}: {mass.median():.3f}")

# ---- approval gate: training only runs when STOP_AFTER is 8 ----
if STOP_AFTER < 6:
    print(f"STOP_AFTER={STOP_AFTER}: stopping before training (stages 6-8). "
          "Resubmit with STOP_AFTER=8 once training is approved.")
    sys.exit(0)


# ======================================================================
# Stage 6 · Train S and D1
# ======================================================================

def train_arm(arm, lam):
    path = f"{OUT}/adapter_{arm}"
    if os.path.exists(f"{path}/adapter_config.json"):
        print(f"{arm}: already trained, skipping"); return
    random.seed(SEED); torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=torch.float32, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    log, t0 = [], time.time()
    model.train()
    for step, r in enumerate(rows):
        ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
        P = len(r["prompt_ids"])
        logp = torch.log_softmax(model(ids).logits[0, P - 1:-1].float(), -1)
        ce = -logp.gather(-1, ids[0, P:, None]).squeeze(-1).mean()        # prompt tokens are not trained on
        if lam < 1:
            s = scores[step]
            kl = bucketed_kl(logp, s["top_ids"].long().to(DEVICE), s["top_logp"].to(DEVICE),
                             s["end_logp"].to(DEVICE), END_ID)
            loss = lam * ce + (1 - lam) * kl
        else:
            kl = torch.zeros((), device=DEVICE); loss = ce
        if not torch.isfinite(loss):
            raise RuntimeError(f"{arm}: non-finite loss at step {step}; stopping")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        log.append({"step": step, "loss": loss.item(), "ce": ce.item(), "kl": kl.item()})
        if (step + 1) % 25 == 0:
            print(f"  {arm} step {step + 1}/{len(rows)}  loss {loss.item():.4f}  ce {ce.item():.4f}  kl {kl.item():.4f}")
    model.save_pretrained(path)
    json.dump({"arm": arm, "lambda": lam, "lr": LR, "rows": len(rows), "seconds": round(time.time() - t0),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": GPU_NAME, "log": log},
              open(f"{OUT}/train_log_{arm}.json", "w"))
    print(f"{arm}: saved to {path}")
    free(model, opt)

train_arm("S", 1.0)
train_arm("D1", LAMBDA)

for arm in ["S", "D1"]:
    L = json.load(open(f"{OUT}/train_log_{arm}.json"))["log"]
    q = max(1, len(L) // 4)
    avg = lambda part, k: sum(x[k] for x in part) / len(part)
    print(f"{arm}: CE first quarter {avg(L[:q], 'ce'):.4f} -> last quarter {avg(L[-q:], 'ce'):.4f}"
          + (f" | KL {avg(L[:q], 'kl'):.4f} -> {avg(L[-q:], 'kl'):.4f}" if arm == "D1" else ""))


# ======================================================================
# Stage 7 · Evaluate S and D1 (same problems, settings and seeds as T0)
# ======================================================================

for arm in ["S", "D1"]:
    base = AutoModelForCausalLM.from_pretrained(STUDENT, torch_dtype=DTYPE, device_map={"": 0})
    model = PeftModel.from_pretrained(base, f"{OUT}/adapter_{arm}").merge_and_unload()
    rollouts(model, eval_problems, EVAL_SAMPLES, f"{OUT}/eval_{arm}.jsonl")
    summary(f"{OUT}/eval_{arm}.jsonl", arm)
    free(model, base)
summary(f"{OUT}/eval_T0.jsonl", "T0 (for reference)")


# ======================================================================
# Stage 8 · Compare with a paired bootstrap
# ======================================================================

def per_problem(path, key):
    d = defaultdict(list)
    for r in load_rows(path):
        d[r["task_id"]].append(float(r[key]))
    return {k: sum(v) / len(v) for k, v in d.items()}

def paired_bootstrap(a, b, n_resamples=10_000, seed=0):
    ids = sorted(set(a) & set(b))
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_resamples))
    return sum(diffs) / len(diffs), means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1], len(ids)

results = []
for a, b in [("T0", "S"), ("T0", "D1"), ("S", "D1")]:
    for key in ["passed", "completed", "finished", "n_tokens"]:
        est, lo, hi, n = paired_bootstrap(per_problem(f"{OUT}/eval_{a}.jsonl", key),
                                          per_problem(f"{OUT}/eval_{b}.jsonl", key))
        verdict = "real difference" if (lo > 0 or hi < 0) else "could be luck"
        results.append({"comparison": f"{b} - {a}", "metric": key, "estimate": est, "ci95": [lo, hi],
                        "problems": n, "verdict": verdict})
        print(f"{b:>2} - {a:<2} {key:<10} {est:+8.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   n={n}   {verdict}")
json.dump(results, open(f"{OUT}/comparison.json", "w"), indent=1)
print("\nmetric names: passed = pass@1, completed = task completion, finished = stopped before the limit, n_tokens = answer length")


# ======================================================================
# What to report
# ======================================================================

print('finished')
