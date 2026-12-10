"""
ULTRON individual track, part 2: termination-aware distillation with a thinking model (Qwen3).

Each attempt thinks inside <think> ... </think> with a thinking budget. If the model has not written
</think> by the budget, a closing cue forces it to stop and answer (like the team's C4096 policy).
Measures per attempt: closed naturally, passed, U (closed AND passed), F (passed), premature (closed but failed).
S and D1 are trained on the same verified rows; D1 adds the teacher's bucketed KL, with </think> as its own bucket.

Run only through Slurm (run_term.sbatch), never on the login node.
Settings come from environment variables, so the same file runs the small and the big model pair:
  STUDENT, TEACHER        model names        (default Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B)
  OUT_DIR                 results folder     (default term_small)
  N_EVAL_PROBLEMS         MBPP test problems (default 100)
  N_TRAIN_PROBLEMS        MBPP train+validation problems (default: all 163)
  EVAL_SAMPLES, TRAIN_SAMPLES   attempts per problem (default 2 and 4)
  THINK_BUDGET            max thinking tokens before a forced close (default 2048)
  ANSWER_BUDGET           max answer tokens after </think> (default 1024)
  MAX_SEQS                sequences generated at once; lower if out of GPU memory (default 16)
  STUDENT_4BIT            1 = train the student in 4-bit (QLoRA), for big students (default 0)
  STOP_AFTER              5 = stop before training (default), 8 = run everything
  PROTOCOL                "shared" = the team's shared evaluation (teammate's settings, 25 Nov 2026):
                          512 thinking + 512 answer tokens, greedy, 1 attempt per problem, cue "\\n</think>\\n\\n",
                          name-hint prompt, first fenced block graded, 3-second test timeout,
                          a turn that ends without </think> counts as a failed, non-natural attempt.
                          Training rollouts keep sampling (4 attempts) under the same budgets and prompt.
  EVAL_TASKS_FILE         JSON list of MBPP rows to evaluate on (e.g. final_tasks.json); replaces N_EVAL_PROBLEMS
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import json, re, sys, time, random, subprocess, tempfile, gc
from collections import defaultdict
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel

env = os.environ.get
PROTOCOL = env("PROTOCOL", "default")
assert PROTOCOL in ("default", "shared"), "PROTOCOL must be default or shared"
SHARED = PROTOCOL == "shared"
STUDENT = env("STUDENT", "Qwen/Qwen3-0.6B")
TEACHER = env("TEACHER", "Qwen/Qwen3-1.7B")
OUT = env("OUT_DIR", "term_small")
EVAL_TASKS_FILE = env("EVAL_TASKS_FILE")
N_EVAL_PROBLEMS = int(env("N_EVAL_PROBLEMS", "100"))
N_TRAIN_PROBLEMS = int(env("N_TRAIN_PROBLEMS")) if env("N_TRAIN_PROBLEMS") else None
EVAL_SAMPLES = int(env("EVAL_SAMPLES", "1" if SHARED else "2"))
TRAIN_SAMPLES = int(env("TRAIN_SAMPLES", "4"))
THINK_BUDGET = int(env("THINK_BUDGET", "512" if SHARED else "2048"))
ANSWER_BUDGET = int(env("ANSWER_BUDGET", "512" if SHARED else "1024"))
EVAL_GREEDY = SHARED                 # shared protocol: greedy decoding for evaluation
TEST_TIMEOUT = 3 if SHARED else 10   # seconds per answer when running the tests
FIRST_BLOCK = SHARED                 # shared: grade the first complete fenced block; default: the last
EMPTY_IF_TURN_ENDS = SHARED          # shared: ending the turn without </think> = failed attempt, no answer
MAX_SEQS = int(env("MAX_SEQS", "16"))
STUDENT_4BIT = env("STUDENT_4BIT", "0") == "1"
STOP_AFTER = int(env("STOP_AFTER", "5"))
TEMPERATURE, TOP_P, TOP_K_SAMPLING = 0.6, 0.95, 20     # Qwen3's recommended thinking-mode sampling (training rollouts)
TOP_K = 16                 # teacher tokens stored per position (the team study uses 64)
LAMBDA = 0.75              # D1 = LAMBDA * CE + (1 - LAMBDA) * KL
LR = 1e-4                  # practice value; the team's learning rate is not yet signed
LORA_R, LORA_ALPHA = 16, 32
SEED = 0
CLOSE_CUE = "\n</think>\n\n" if SHARED else "\n\nI have to stop thinking now and give the final solution.\n</think>\n\n"

assert torch.cuda.is_available(), "no GPU: run this through sbatch, not on the login node"
DEVICE = "cuda"
BF16_OK = torch.cuda.get_device_capability()[0] >= 8
DTYPE = torch.bfloat16 if BF16_OK else torch.float16
TRAIN_DTYPE = torch.bfloat16 if BF16_OK else torch.float32
GPU_NAME = torch.cuda.get_device_name(0)
GPU_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30
os.makedirs(OUT, exist_ok=True)

# ---- refuse to mix results from different settings in one folder ----
import hashlib
EVAL_FILE_SHA = hashlib.sha256(open(EVAL_TASKS_FILE, "rb").read()).hexdigest() if EVAL_TASKS_FILE else None
CONFIG = {"protocol": PROTOCOL, "eval_tasks_sha256": EVAL_FILE_SHA,
          "student": STUDENT, "teacher": TEACHER, "think_budget": THINK_BUDGET, "answer_budget": ANSWER_BUDGET,
          "eval_samples": EVAL_SAMPLES, "train_samples": TRAIN_SAMPLES,
          "n_eval": None if EVAL_TASKS_FILE else N_EVAL_PROBLEMS,
          "n_train": N_TRAIN_PROBLEMS, "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K_SAMPLING,
          "teacher_top_k": TOP_K, "lambda": LAMBDA, "lr": LR, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
          "seed": SEED, "student_4bit": STUDENT_4BIT}
cfg_path = f"{OUT}/config.json"
if os.path.exists(cfg_path):
    old = json.load(open(cfg_path))
    diff = {k: (old.get(k), v) for k, v in CONFIG.items() if old.get(k) != v}
    assert not diff, f"{OUT} was made with different settings {diff}; use a new OUT_DIR"
else:
    json.dump(CONFIG, open(cfg_path, "w"), indent=1)
print(f"GPU: {GPU_NAME} ({GPU_GIB:.0f} GB) | student {STUDENT} | teacher {TEACHER} | out {OUT}")
print(f"protocol {PROTOCOL} | think budget {THINK_BUDGET}, answer budget {ANSWER_BUDGET} | "
      f"eval {'greedy' if EVAL_GREEDY else 'sampled'} x{EVAL_SAMPLES} | STOP_AFTER={STOP_AFTER}")

# =====================================================================
# Helpers
# =====================================================================
tok = AutoTokenizer.from_pretrained(STUDENT)
END_THINK = tok.convert_tokens_to_ids("</think>")
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOT = tok.convert_tokens_to_ids("<|endoftext|>")
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOT
CUE_IDS = tok(CLOSE_CUE, add_special_tokens=False).input_ids
NL_IDS = tok("\n\n", add_special_tokens=False).input_ids
assert END_THINK != tok.unk_token_id and END_THINK is not None, "this model has no </think> token"
assert END_THINK in CUE_IDS, "closing cue must contain the </think> token"

def load_mbpp(splits, n=None):
    splits = [splits] if isinstance(splits, str) else splits
    probs = [p for s in splits for p in load_dataset("google-research-datasets/mbpp", "sanitized", split=s)]
    return probs[:n] if n else probs

import ast

def shared_prompt(p):
    # teammate's prompt: MBPP description, a hint naming the tested function(s), then the format instruction
    tested = {node.id for test in p["test_list"] for node in ast.walk(ast.parse(test)) if isinstance(node, ast.Name)}
    names = [node.name for node in ast.parse(p["code"]).body
             if isinstance(node, ast.FunctionDef) and node.name in tested]
    hint = f'Use the function name(s) {", ".join(names)}. ' if names else ""
    return f'{p["prompt"]}\n{hint}Return only Python code in one fenced code block.'

def prompt_ids(p):
    if SHARED:
        q = shared_prompt(p)
    else:
        q = (p["prompt"].strip() + "\n\nYour code must pass this test:\n" + p["test_list"][0]
             + "\n\nWrite the Python function in one ```python code block.")
    text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    return tok(text, add_special_tokens=False).input_ids

def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)   # complete blocks only
    if not blocks:
        return None
    return blocks[0] if FIRST_BLOCK else blocks[-1]

def run_tests(code, p, timeout=TEST_TIMEOUT):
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

def left_pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    return ids.to(DEVICE), mask.to(DEVICE)

def cut_at(ids, stops):
    # return (ids up to and including the first stop token, which stop token or None)
    for k, t in enumerate(ids):
        if t in stops:
            return ids[:k + 1], t
    return ids, None

@torch.no_grad()
def generate(model, seqs, max_new, stops, seed, greedy=False):
    ids, mask = left_pad(seqs)
    torch.manual_seed(seed)
    sampling = {} if greedy else {"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K_SAMPLING}
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=not greedy,
                         eos_token_id=stops, pad_token_id=PAD, **sampling)
    return out[:, ids.shape[1]:].tolist()

def split_think(think_ids):
    # phase-1 output -> (thinking tokens, closed naturally?, ended the turn without </think>?)
    think_ids, stop = cut_at(think_ids, [END_THINK, IM_END, EOT])
    ended_turn = stop in (IM_END, EOT)
    if ended_turn:                                # ended the turn without </think>: not a natural close
        think_ids = think_ids[:-1]
    return think_ids, stop == END_THINK, ended_turn

@torch.no_grad()
def rollouts(model, problems, samples, out_path, seed=SEED, greedy=False):
    """Think (budget) -> forced close if needed -> answer (budget) -> grade. One JSON line per attempt."""
    done = {r["task_id"] for r in load_rows(out_path)} if os.path.exists(out_path) else set()
    todo = [p for p in problems if p["task_id"] not in done]
    print(f"{len(done)} problems already saved, {len(todo)} to do -> {out_path}", flush=True)
    per_call = max(1, MAX_SEQS // samples)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with open(out_path, "a") as f:
        for b in range(0, len(todo), per_call):
            batch = todo[b:b + per_call]
            pids = [prompt_ids(p) for p in batch for _ in range(samples)]   # each problem repeated
            t0 = time.time()
            s = seed * 100003 + batch[0]["task_id"]
            phase1 = generate(model, pids, THINK_BUDGET, [END_THINK, IM_END, EOT], s, greedy)
            thinks = [split_think(x) for x in phase1]
            phase2_in = [pi + th + ([] if closed else CUE_IDS) for pi, (th, closed, _) in zip(pids, thinks)]
            phase2 = generate(model, phase2_in, ANSWER_BUDGET, [IM_END, EOT], s + 1, greedy)
            secs = time.time() - t0
            for i, (pi, (th, closed, ended_turn), ans) in enumerate(zip(pids, thinks, phase2)):
                p = batch[i // samples]
                if ended_turn and EMPTY_IF_TURN_ENDS:
                    ans = []                              # shared protocol: no answer, counts as a failure
                ans, stop = cut_at(ans, [IM_END, EOT])
                text = tok.decode(ans, skip_special_tokens=True)
                passed = run_tests(extract_code(text), p) if ans else False
                # training text: a forced attempt gets a plain </think> instead of the cue (as in the team study)
                completion = (th + ([] if closed else [END_THINK] + NL_IDS)
                              + (ans if stop is not None else ans + [IM_END]))
                f.write(json.dumps({
                    "task_id": p["task_id"], "sample": i % samples,
                    "closed": closed, "passed": passed,
                    "U": closed and passed, "F": passed, "premature": closed and not passed,
                    "think_tokens": len(th), "answer_tokens": len(ans), "answer_finished": stop is not None,
                    "ended_turn_without_close": ended_turn, "answer_text": text,
                    "batch_key": batch[0]["task_id"], "batch_secs": secs,
                    "prompt_ids": pi, "completion_ids": completion,
                }) + "\n")
            f.flush()
            print(f"  {b + len(batch)}/{len(todo)} problems, {secs:.0f}s for this batch", flush=True)
    if todo:
        json.dump({"gpu": GPU_NAME, "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)},
                  open(out_path + ".meta.json", "w"))

def summary(path, name):
    rows = load_rows(path)
    n = len(rows)
    c = lambda k: sum(r[k] for r in rows)
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ("U", "F"):
            per[k][r["task_id"]].append(r[k])
    avg = lambda k: sum(sum(v) / len(v) for v in per[k].values()) / len(per[k])
    U, F = avg("U"), avg("F")
    secs = {r["batch_key"]: r["batch_secs"] for r in rows}
    toks = sum(r["think_tokens"] + r["answer_tokens"] for r in rows)
    closed = [r["think_tokens"] for r in rows if r["closed"]]
    print(f"{name}: {len(per['F'])} problems, {n} attempts")
    print(f"  U (closed by itself AND passed) = {U:.3f}   F (passed, forced or not) = {F:.3f}   closure gap F-U = {F - U:.3f}")
    print(f"  closed naturally = {c('closed')}/{n}   forced at the budget = {n - c('closed')}/{n}   "
          f"premature closure = {c('premature')}/{n}")
    print(f"  median thinking tokens when closed naturally = {sorted(closed)[len(closed) // 2] if closed else 'n/a'}"
          f"   speed = {toks / sum(secs.values()):.0f} tokens/s", flush=True)

def free(*objs):
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()

def load_model(name, dtype, four_bit=False):
    if four_bit:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=DTYPE)
        return AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0},
                                                    low_cpu_mem_usage=True)
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True)

def bucketed_kl(logp_s, top_ids, top_logp_t, end_logp_t, end_id, eps=1e-12):
    # KL(teacher || student) over buckets: teacher's top-k tokens, </think> on its own, and "everything else"
    keep = (top_ids != end_id).float()
    pt_top = top_logp_t.exp() * keep
    pt_end = end_logp_t.exp()
    pt_tail = (1 - pt_top.sum(-1) - pt_end).clamp_min(eps)
    ps_top = logp_s.gather(-1, top_ids).exp() * keep
    ps_end = logp_s[:, end_id].exp()
    ps_tail = (1 - ps_top.sum(-1) - ps_end).clamp_min(eps)
    kl = (pt_top * ((pt_top + eps).log() - (ps_top + eps).log())).sum(-1)
    kl = kl + pt_end * ((pt_end + eps).log() - (ps_end + eps).log())
    kl = kl + pt_tail * (pt_tail.log() - ps_tail.log())
    return kl.mean()

# =====================================================================
# Stage 1: self-test of the maths (CPU, a second)
# =====================================================================
g = torch.Generator().manual_seed(0)
a = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
b = torch.log_softmax(torch.randn(5, 50, generator=g), -1)
top = a.topk(8, -1)
same = bucketed_kl(a, top.indices, top.values, a[:, 7], 7).item()
diff = bucketed_kl(b, top.indices, top.values, a[:, 7], 7).item()
print(f"KL self-test: same = {same:.6f} (must be ~0), different = {diff:.4f} (must be > 0)")
assert abs(same) < 1e-5 and diff > 0

# =====================================================================
# Stage 2: baseline T0 on the test split
# =====================================================================
if EVAL_TASKS_FILE:
    eval_problems = json.load(open(EVAL_TASKS_FILE))     # exact saved rows, shared with the team
    print(f"evaluation tasks from {EVAL_TASKS_FILE} (sha256 {EVAL_FILE_SHA[:12]}): "
          f"{len(eval_problems)} problems, ids {eval_problems[0]['task_id']}..{eval_problems[-1]['task_id']}")
else:
    eval_problems = load_mbpp("test", N_EVAL_PROBLEMS)
train_problems = load_mbpp(["train", "validation"], N_TRAIN_PROBLEMS)
overlap = {p["task_id"] for p in eval_problems} & {p["task_id"] for p in train_problems}
assert not overlap, f"train/test overlap: {overlap}"
print(f"{len(train_problems)} training problems | {len(eval_problems)} evaluation problems | overlap: 0")

student = load_model(STUDENT, DTYPE)
rollouts(student, eval_problems, EVAL_SAMPLES, f"{OUT}/eval_T0.jsonl", greedy=EVAL_GREEDY)
summary(f"{OUT}/eval_T0.jsonl", "T0 (untrained)")

# =====================================================================
# Stage 3: student attempts on the training problems
# =====================================================================
rollouts(student, train_problems, TRAIN_SAMPLES, f"{OUT}/rollouts_train.jsonl", seed=SEED + 1)
summary(f"{OUT}/rollouts_train.jsonl", "training attempts")
free(student); student = None

# =====================================================================
# Stage 4: verified rows (passed, whether closed naturally or forced)
# =====================================================================
rows_path = f"{OUT}/train_rows.jsonl"
if not os.path.exists(rows_path):
    rows = [r for r in load_rows(f"{OUT}/rollouts_train.jsonl") if r["passed"]]
    random.Random(SEED).shuffle(rows)                 # one fixed order shared by S and D1
    with open(rows_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
rows = load_rows(rows_path)
nat = sum(r["closed"] for r in rows)
print(f"{len(rows)} verified rows from {len({r['task_id'] for r in rows})} problems "
      f"({nat} closed naturally, {len(rows) - nat} forced at the budget)")
if len(rows) < 40:
    print("WARNING: fewer than 40 rows; training will barely change the model")

# =====================================================================
# Stage 5: teacher scoring (top-k + exact </think> probability at every position)
# =====================================================================
scores_path = f"{OUT}/teacher_scores.pt"
V_S = AutoConfig.from_pretrained(STUDENT).vocab_size
assert AutoTokenizer.from_pretrained(TEACHER).get_vocab() == tok.get_vocab(), "tokenizers differ: stop"
print(f"same tokenizer: yes | output widths: student {V_S}, teacher {AutoConfig.from_pretrained(TEACHER).vocab_size}")
if not os.path.exists(scores_path):
    four = not (BF16_OK and GPU_GIB > 20)          # small GPU (Colab T4): 4-bit teacher
    teacher = load_model(TEACHER, DTYPE, four_bit=four).eval()
    print(f"teacher loaded in {'4-bit' if four else 'bf16'} on a {GPU_GIB:.0f} GB GPU", flush=True)
    scores = []
    with torch.no_grad():
        for k, r in enumerate(rows):
            ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
            P = len(r["prompt_ids"])
            logp = torch.log_softmax(teacher(ids).logits[0, P - 1:-1].float(), -1)[:, :V_S]
            topv = logp.topk(TOP_K, -1)
            close_pos = r["completion_ids"].index(END_THINK)    # where this row writes </think>
            scores.append({"top_ids": topv.indices.to(torch.int32).cpu(), "top_logp": topv.values.cpu(),
                           "end_logp": logp[:, END_THINK].cpu(),
                           "close_logp": logp[close_pos, END_THINK].item()})
            if (k + 1) % 25 == 0:
                print(f"  scored {k + 1}/{len(rows)}", flush=True)
            del logp
    torch.save(scores, scores_path)
    free(teacher); teacher = None
scores = torch.load(scores_path)
assert len(scores) == len(rows)
mass = torch.cat([s["top_logp"].exp().sum(-1) for s in scores])
print(f"teacher scores ready: {len(scores)} rows | median share of probability inside the top-{TOP_K}: {mass.median():.3f}")
for label, want in (("natural closes", True), ("forced closes", False)):
    q = sorted(torch.tensor(s["close_logp"]).exp().item() for s, r in zip(scores, rows) if r["closed"] == want)
    if q:
        print(f"  teacher p(</think>) at the stop of {label}: median {q[len(q) // 2]:.3g} (n={len(q)})")

# =====================================================================
# Approval gate: training only runs with STOP_AFTER=8
# =====================================================================
if STOP_AFTER < 6:
    print(f"STOP_AFTER={STOP_AFTER}: stopping before training. Resubmit with STOP_AFTER=8 once training is approved.")
    print("finished")
    sys.exit(0)

# =====================================================================
# Stage 6: train S and D1 (same rows, order, seed; only the loss differs)
# =====================================================================
def train_arm(arm, lam):
    path = f"{OUT}/adapter_{arm}"
    if os.path.exists(f"{path}/adapter_config.json"):
        print(f"{arm}: already trained, skipping"); return
    random.seed(SEED); torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.reset_peak_memory_stats()
    model = load_model(STUDENT, TRAIN_DTYPE, four_bit=STUDENT_4BIT)
    model.config.use_cache = False
    if STUDENT_4BIT:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    log, t0 = [], time.time()
    model.train()
    for step, r in enumerate(rows):
        ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
        P = len(r["prompt_ids"])
        logp = torch.log_softmax(model(ids).logits[0, P - 1:-1].float(), -1)
        ce = -logp.gather(-1, ids[0, P:, None]).squeeze(-1).mean()
        if lam < 1:
            s = scores[step]
            kl = bucketed_kl(logp, s["top_ids"].long().to(DEVICE), s["top_logp"].to(DEVICE),
                             s["end_logp"].to(DEVICE), END_THINK)
            loss = lam * ce + (1 - lam) * kl
        else:
            kl = torch.zeros((), device=DEVICE); loss = ce
        if not torch.isfinite(loss):
            raise RuntimeError(f"{arm}: non-finite loss at step {step}; stopping")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        log.append({"step": step, "loss": loss.item(), "ce": ce.item(), "kl": kl.item(), "tokens": ids.shape[1]})
        if (step + 1) % 25 == 0:
            print(f"  {arm} step {step + 1}/{len(rows)}  loss {loss.item():.4f}  ce {ce.item():.4f}  kl {kl.item():.4f}",
                  flush=True)
        del logp, loss, ce, kl
    model.save_pretrained(path)
    json.dump({"arm": arm, "lambda": lam, "rows": len(rows), "seconds": round(time.time() - t0),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": GPU_NAME, "log": log},
              open(f"{OUT}/train_log_{arm}.json", "w"))
    print(f"{arm}: saved to {path} | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    free(model, opt)

train_arm("S", 1.0)
train_arm("D1", LAMBDA)
for arm in ["S", "D1"]:
    L = json.load(open(f"{OUT}/train_log_{arm}.json"))["log"]
    q = max(1, len(L) // 4)
    avg = lambda part, k: sum(x[k] for x in part) / len(part)
    print(f"{arm}: CE first quarter {avg(L[:q], 'ce'):.4f} -> last quarter {avg(L[-q:], 'ce'):.4f}"
          + (f" | KL {avg(L[:q], 'kl'):.4f} -> {avg(L[-q:], 'kl'):.4f}" if arm == "D1" else ""))

# =====================================================================
# Stage 7: evaluate S and D1 exactly like T0
# =====================================================================
for arm in ["S", "D1"]:
    base = load_model(STUDENT, DTYPE)
    model = PeftModel.from_pretrained(base, f"{OUT}/adapter_{arm}").merge_and_unload()
    rollouts(model, eval_problems, EVAL_SAMPLES, f"{OUT}/eval_{arm}.jsonl", greedy=EVAL_GREEDY)
    summary(f"{OUT}/eval_{arm}.jsonl", arm)
    free(model, base)
summary(f"{OUT}/eval_T0.jsonl", "T0 (for reference)")

# =====================================================================
# Stage 8: paired bootstrap comparison
# =====================================================================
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
for a_, b_ in [("T0", "S"), ("T0", "D1"), ("S", "D1")]:
    pa = {k: per_problem(f"{OUT}/eval_{a_}.jsonl", k) for k in ("U", "F", "premature", "closed")}
    pb = {k: per_problem(f"{OUT}/eval_{b_}.jsonl", k) for k in ("U", "F", "premature", "closed")}
    pa["gap"] = {i: pa["F"][i] - pa["U"][i] for i in pa["F"]}
    pb["gap"] = {i: pb["F"][i] - pb["U"][i] for i in pb["F"]}
    for key in ("U", "F", "gap", "premature", "closed"):
        est, lo, hi, n = paired_bootstrap(pa[key], pb[key])
        verdict = "real difference" if (lo > 0 or hi < 0) else "could be luck"
        results.append({"comparison": f"{b_} - {a_}", "metric": key, "estimate": est, "ci95": [lo, hi],
                        "problems": n, "verdict": verdict})
        print(f"{b_:>2} - {a_:<2} {key:<10} {est:+8.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   n={n}   {verdict}")
json.dump(results, open(f"{OUT}/comparison.json", "w"), indent=1)
print("metric names: U = closed by itself and passed, F = passed (forced or not), gap = F - U (smaller is better),")
print("              premature = closed by itself but failed, closed = closed by itself")
print("finished")
