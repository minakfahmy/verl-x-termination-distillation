"""
Exploratory D2 (post-diagnostic, NOT the registered D2) for one student folder made by turing_term.py.

Why a variant: the registered D2 needs >= 4 candidate stops spaced 256 tokens apart, which a 512-token
thinking span cannot provide, so every row would stay equal to its D1 row.

This variant, decided 27 Nov 2026 (verification-only selection, no teacher ranking):
  1. Candidates = line ends inside the thinking, at least SPACING (64) tokens apart, at least MIN_FIRST (64)
     tokens in, and at least MIN_GAP (32) tokens before the row's own </think>.
  2. Probe: the frozen untrained student is forced to stop at each candidate (same cue as evaluation) and writes a
     greedy answer; the answer is graded with the training problem's tests.
  3. The earliest passing candidate becomes the new stop: row = thinking up to it + cue + that answer.
     Rows with no passing candidate stay identical to their D1 rows.
  4. Shortened rows are re-scored by the teacher; D2 is trained with the D1 loss on the same row order and seed,
     evaluated exactly like T0/S/D1, and compared with D1, S and T0.

Run through Slurm (run_d2.sbatch) with the same OUT_DIR and EVAL_TASKS_FILE as the turing_term.py run.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import ast, gc, hashlib, json, random, re, subprocess, sys, tempfile, time
from collections import defaultdict
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import LoraConfig, get_peft_model, PeftModel

env = os.environ.get
OUT = env("OUT_DIR")
EVAL_TASKS_FILE = env("EVAL_TASKS_FILE")
SPACING = int(env("SPACING", "64"))
MIN_FIRST = int(env("MIN_FIRST", "64"))
MIN_GAP = int(env("MIN_GAP", "32"))
MAX_SEQS = int(env("MAX_SEQS", "16"))
assert OUT and os.path.isdir(OUT), "set OUT_DIR to an existing turing_term.py results folder"
cfg = json.load(open(f"{OUT}/config.json"))
assert cfg["protocol"] == "shared", "D2 variant is defined for the shared protocol only"
assert EVAL_TASKS_FILE, "set EVAL_TASKS_FILE (same file as the T0/S/D1 run)"
assert hashlib.sha256(open(EVAL_TASKS_FILE, "rb").read()).hexdigest() == cfg["eval_tasks_sha256"], \
    "evaluation file differs from the one used for T0/S/D1"
for need in ["train_rows.jsonl", "teacher_scores.pt", "eval_T0.jsonl", "eval_S.jsonl", "eval_D1.jsonl"]:
    assert os.path.exists(f"{OUT}/{need}"), f"missing {OUT}/{need}: run turing_term.py with STOP_AFTER=8 first"

STUDENT, TEACHER = cfg["student"], cfg["teacher"]
THINK_BUDGET, ANSWER_BUDGET = cfg["think_budget"], cfg["answer_budget"]
TOP_K, LAMBDA, LR, SEED = cfg["teacher_top_k"], cfg["lambda"], cfg["lr"], cfg["seed"]
LORA_R, LORA_ALPHA = cfg["lora_r"], cfg["lora_alpha"]
EVAL_SAMPLES = cfg["eval_samples"]
TEST_TIMEOUT = 3                     # shared protocol
CLOSE_CUE = "\n</think>\n\n"          # shared protocol
D2_CFG = {"variant": "exploratory D2, verification-only (no teacher ranking)", "spacing": SPACING,
          "min_first": MIN_FIRST, "min_gap": MIN_GAP, "decided": "2026-11-27"}
d2_cfg_path = f"{OUT}/d2_config.json"
if os.path.exists(d2_cfg_path):
    assert json.load(open(d2_cfg_path)) == D2_CFG, f"{OUT} has D2 results made with different D2 settings"
else:
    json.dump(D2_CFG, open(d2_cfg_path, "w"), indent=1)

assert torch.cuda.is_available(), "no GPU: run through sbatch"
DEVICE = "cuda"
BF16_OK = torch.cuda.get_device_capability()[0] >= 8
DTYPE = torch.bfloat16 if BF16_OK else torch.float16
TRAIN_DTYPE = torch.bfloat16 if BF16_OK else torch.float32
GPU_NAME = torch.cuda.get_device_name(0)
GPU_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"GPU: {GPU_NAME} | student {STUDENT} | teacher {TEACHER} | out {OUT}")
print(f"exploratory D2: candidates every >= {SPACING} tokens, first >= {MIN_FIRST}, >= {MIN_GAP} before the stop")

# ---------------- helpers (copied from turing_term.py, shared protocol) ----------------
tok = AutoTokenizer.from_pretrained(STUDENT)
END_THINK = tok.convert_tokens_to_ids("</think>")
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOT = tok.convert_tokens_to_ids("<|endoftext|>")
PAD = tok.pad_token_id if tok.pad_token_id is not None else EOT
CUE_IDS = tok(CLOSE_CUE, add_special_tokens=False).input_ids

def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

def shared_prompt(p):
    tested = {node.id for test in p["test_list"] for node in ast.walk(ast.parse(test)) if isinstance(node, ast.Name)}
    names = [node.name for node in ast.parse(p["code"]).body
             if isinstance(node, ast.FunctionDef) and node.name in tested]
    hint = f'Use the function name(s) {", ".join(names)}. ' if names else ""
    return f'{p["prompt"]}\n{hint}Return only Python code in one fenced code block.'

def prompt_ids(p):
    text = tok.apply_chat_template([{"role": "user", "content": shared_prompt(p)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    return tok(text, add_special_tokens=False).input_ids

def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return blocks[0] if blocks else None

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

def left_pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        mask[i, L - len(s):] = 1
    return ids.to(DEVICE), mask.to(DEVICE)

def cut_at(ids, stops):
    for k, t in enumerate(ids):
        if t in stops:
            return ids[:k + 1], t
    return ids, None

@torch.no_grad()
def generate_greedy(model, seqs, max_new, stops):
    ids, mask = left_pad(seqs)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=stops, pad_token_id=PAD)
    return out[:, ids.shape[1]:].tolist()

def split_think(think_ids):
    think_ids, stop = cut_at(think_ids, [END_THINK, IM_END, EOT])
    ended_turn = stop in (IM_END, EOT)
    if ended_turn:
        think_ids = think_ids[:-1]
    return think_ids, stop == END_THINK, ended_turn

@torch.no_grad()
def evaluate(model, problems, out_path):
    """Shared-protocol evaluation, identical to turing_term.py's rollouts() with greedy decoding."""
    done = {r["task_id"] for r in load_rows(out_path)} if os.path.exists(out_path) else set()
    todo = [p for p in problems if p["task_id"] not in done]
    print(f"{len(done)} problems already saved, {len(todo)} to do -> {out_path}", flush=True)
    per_call = max(1, MAX_SEQS // EVAL_SAMPLES)
    model.eval()
    with open(out_path, "a") as f:
        for b in range(0, len(todo), per_call):
            batch = todo[b:b + per_call]
            pids = [prompt_ids(p) for p in batch for _ in range(EVAL_SAMPLES)]
            t0 = time.time()
            phase1 = generate_greedy(model, pids, THINK_BUDGET, [END_THINK, IM_END, EOT])
            thinks = [split_think(x) for x in phase1]
            phase2_in = [pi + th + ([] if closed else CUE_IDS) for pi, (th, closed, _) in zip(pids, thinks)]
            phase2 = generate_greedy(model, phase2_in, ANSWER_BUDGET, [IM_END, EOT])
            secs = time.time() - t0
            for i, (pi, (th, closed, ended_turn), ans) in enumerate(zip(pids, thinks, phase2)):
                p = batch[i // EVAL_SAMPLES]
                if ended_turn:
                    ans = []
                ans, stop = cut_at(ans, [IM_END, EOT])
                text = tok.decode(ans, skip_special_tokens=True)
                passed = run_tests(extract_code(text), p) if ans else False
                f.write(json.dumps({
                    "task_id": p["task_id"], "sample": i % EVAL_SAMPLES, "closed": closed, "passed": passed,
                    "U": closed and passed, "F": passed, "premature": closed and not passed,
                    "think_tokens": len(th), "answer_tokens": len(ans), "answer_finished": stop is not None,
                    "ended_turn_without_close": ended_turn, "answer_text": text,
                    "batch_key": batch[0]["task_id"], "batch_secs": secs}) + "\n")
            f.flush()
            print(f"  {b + len(batch)}/{len(todo)} problems, {secs:.0f}s for this batch", flush=True)

def summary(path, name):
    rows = load_rows(path)
    n = len(rows)
    c = lambda k: sum(r[k] for r in rows)
    print(f"{name}: {n} attempts | U = {c('U')}/{n}  F = {c('F')}/{n}  gap = {c('F') - c('U')}  "
          f"closed naturally = {c('closed')}/{n}  premature = {c('premature')}/{n}", flush=True)

def free(*objs):
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()

def load_model(name, dtype):
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True)

def bucketed_kl(logp_s, top_ids, top_logp_t, end_logp_t, end_id, eps=1e-12):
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

# ---------------- data ----------------
rows = load_rows(f"{OUT}/train_rows.jsonl")                 # D1 rows, in the fixed training order
scores = torch.load(f"{OUT}/teacher_scores.pt")
assert len(scores) == len(rows)
eval_problems = json.load(open(EVAL_TASKS_FILE))
train_problems = {p["task_id"]: p for s in ["train", "validation"]
                  for p in load_dataset("google-research-datasets/mbpp", "sanitized", split=s)}
assert not ({p["task_id"] for p in eval_problems} & {r["task_id"] for r in rows}), "train/test overlap"
print(f"{len(rows)} D1 rows | {len(eval_problems)} evaluation problems | overlap: 0", flush=True)

newline_cache = {}
def is_newline(t):
    if t not in newline_cache:
        newline_cache[t] = "\n" in tok.decode([t])
    return newline_cache[t]

def candidates(completion):
    stop = completion.index(END_THINK)                         # thinking tokens before </think>
    cands, last = [], -SPACING
    for k in range(stop):
        t = k + 1                                              # keep tokens [0, t): cut right after a line end
        if is_newline(completion[k]) and t >= MIN_FIRST and t <= stop - MIN_GAP and t - last >= SPACING:
            cands.append(t); last = t
    return cands, stop

# =====================================================================
# D2 stage A: probes with the frozen untrained student
# =====================================================================
probe_path = f"{OUT}/d2_probes.jsonl"
done = {r["row"] for r in load_rows(probe_path)} if os.path.exists(probe_path) else set()
todo = [i for i in range(len(rows)) if i not in done]
print(f"probes: {len(done)} rows already done, {len(todo)} to do", flush=True)
if todo:
    student = load_model(STUDENT, DTYPE).eval()
    group = []                                                 # rows whose probes run together
    def flush_group(group, f):
        jobs = [(ri, t) for ri in group for t in candidates(rows[ri]["completion_ids"])[0]]
        results = {}
        for b in range(0, len(jobs), MAX_SEQS):
            chunk = jobs[b:b + MAX_SEQS]
            ins = [rows[ri]["prompt_ids"] + rows[ri]["completion_ids"][:t] + CUE_IDS for ri, t in chunk]
            outs = generate_greedy(student, ins, ANSWER_BUDGET, [IM_END, EOT])
            for (ri, t), ans in zip(chunk, outs):
                ans, stop = cut_at(ans, [IM_END, EOT])
                ok = run_tests(extract_code(tok.decode(ans, skip_special_tokens=True)),
                               train_problems[rows[ri]["task_id"]])
                results[(ri, t)] = (ok, ans, stop is not None)
        for ri in group:
            cands, stop = candidates(rows[ri]["completion_ids"])
            f.write(json.dumps({"row": ri, "task_id": rows[ri]["task_id"], "stop": stop, "candidates": cands,
                                "passed": [results[(ri, t)][0] for t in cands],
                                "answers": [results[(ri, t)][1] for t in cands],
                                "answer_finished": [results[(ri, t)][2] for t in cands]}) + "\n")
        f.flush()
    t0 = time.time()
    with open(probe_path, "a") as f:
        n_jobs = 0
        for k, ri in enumerate(todo):
            group.append(ri); n_jobs += len(candidates(rows[ri]["completion_ids"])[0])
            if n_jobs >= 4 * MAX_SEQS or k == len(todo) - 1:
                flush_group(group, f)
                print(f"  probed rows {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
                group, n_jobs = [], 0
    free(student); student = None

probes = {r["row"]: r for r in load_rows(probe_path)}
assert len(probes) == len(rows)

# =====================================================================
# D2 stage B: build D2 rows (earliest passing candidate; otherwise the D1 row)
# =====================================================================
d2_rows, changed = [], []
for i, r in enumerate(rows):
    p = probes[i]
    first = next((j for j, ok in enumerate(p["passed"]) if ok), None)
    r2 = dict(r)
    if first is None:
        r2["d2_shortened"] = False
    else:
        t = p["candidates"][first]
        ans = p["answers"][first] + ([] if p["answer_finished"][first] else [IM_END])
        r2["completion_ids"] = r["completion_ids"][:t] + CUE_IDS + ans
        r2.update({"d2_shortened": True, "d2_cut": t, "d2_removed_think_tokens": p["stop"] - t})
        changed.append(i)
    d2_rows.append(r2)
n_cand = [len(p["candidates"]) for p in probes.values()]
print(f"D2 rows: {len(changed)}/{len(rows)} shortened "
      f"({sum(rows[i]['closed'] for i in changed)} of them from natural closes, "
      f"{sum(not rows[i]['closed'] for i in changed)} from forced closes) | "
      f"candidates per row: median {sorted(n_cand)[len(n_cand) // 2]}, rows with none {sum(c == 0 for c in n_cand)}")
if changed:
    rem = sorted(d2_rows[i]["d2_removed_think_tokens"] for i in changed)
    print(f"  thinking tokens removed per shortened row: median {rem[len(rem) // 2]}, mean {sum(rem) / len(rem):.0f}")
with open(f"{OUT}/train_rows_D2.jsonl", "w") as f:
    for r in d2_rows:
        f.write(json.dumps(r) + "\n")

# =====================================================================
# D2 stage C: teacher re-scoring of shortened rows (others reuse their D1 scores)
# =====================================================================
d2_scores_path = f"{OUT}/teacher_scores_D2.pt"
V_S = AutoConfig.from_pretrained(STUDENT).vocab_size
if not os.path.exists(d2_scores_path):
    d2_scores = list(scores)
    if changed:
        teacher = load_model(TEACHER, DTYPE).eval()
        with torch.no_grad():
            for k, i in enumerate(changed):
                r = d2_rows[i]
                ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
                P = len(r["prompt_ids"])
                logp = torch.log_softmax(teacher(ids).logits[0, P - 1:-1].float(), -1)[:, :V_S]
                topv = logp.topk(TOP_K, -1)
                close_pos = r["completion_ids"].index(END_THINK)
                d2_scores[i] = {"top_ids": topv.indices.to(torch.int32).cpu(), "top_logp": topv.values.cpu(),
                                "end_logp": logp[:, END_THINK].cpu(),
                                "close_logp": logp[close_pos, END_THINK].item()}
                if (k + 1) % 25 == 0:
                    print(f"  re-scored {k + 1}/{len(changed)}", flush=True)
                del logp
        free(teacher); teacher = None
    torch.save(d2_scores, d2_scores_path)
d2_scores = torch.load(d2_scores_path)
if changed:
    q = sorted(torch.tensor(d2_scores[i]["close_logp"]).exp().item() for i in changed)
    print(f"teacher p(</think>) at the new D2 stops: median {q[len(q) // 2]:.3g} (n={len(q)})", flush=True)

# =====================================================================
# D2 stage D: train D2 with the D1 loss, same order and seed
# =====================================================================
path = f"{OUT}/adapter_D2"
if not os.path.exists(f"{path}/adapter_config.json"):
    random.seed(SEED); torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.reset_peak_memory_stats()
    model = load_model(STUDENT, TRAIN_DTYPE)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    log, t0 = [], time.time()
    model.train()
    for step, r in enumerate(d2_rows):
        ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=DEVICE)
        P = len(r["prompt_ids"])
        logp = torch.log_softmax(model(ids).logits[0, P - 1:-1].float(), -1)
        ce = -logp.gather(-1, ids[0, P:, None]).squeeze(-1).mean()
        s = d2_scores[step]
        kl = bucketed_kl(logp, s["top_ids"].long().to(DEVICE), s["top_logp"].to(DEVICE),
                         s["end_logp"].to(DEVICE), END_THINK)
        loss = LAMBDA * ce + (1 - LAMBDA) * kl
        if not torch.isfinite(loss):
            raise RuntimeError(f"D2: non-finite loss at step {step}; stopping")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        log.append({"step": step, "loss": loss.item(), "ce": ce.item(), "kl": kl.item(), "tokens": ids.shape[1]})
        if (step + 1) % 25 == 0:
            print(f"  D2 step {step + 1}/{len(d2_rows)}  loss {loss.item():.4f}  ce {ce.item():.4f}  kl {kl.item():.4f}",
                  flush=True)
        del logp, loss, ce, kl
    model.save_pretrained(path)
    json.dump({"arm": "D2 (exploratory)", "lambda": LAMBDA, "rows": len(d2_rows), "shortened": len(changed),
               "seconds": round(time.time() - t0), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "gpu": GPU_NAME, "d2_config": D2_CFG, "log": log}, open(f"{OUT}/train_log_D2.json", "w"))
    print(f"D2: saved to {path} | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    free(model, opt)

# =====================================================================
# D2 stage E: evaluate exactly like T0/S/D1, then compare
# =====================================================================
base = load_model(STUDENT, DTYPE)
model = PeftModel.from_pretrained(base, path).merge_and_unload()
evaluate(model, eval_problems, f"{OUT}/eval_D2.jsonl")
free(model, base)
for arm in ["T0", "S", "D1", "D2"]:
    summary(f"{OUT}/eval_{arm}.jsonl", arm)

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
for a_, b_ in [("D1", "D2"), ("S", "D2"), ("T0", "D2")]:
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
json.dump(results, open(f"{OUT}/comparison_D2.json", "w"), indent=1)
print("D2 here is an exploratory, post-diagnostic variant; the registered H1 (registered D2 vs D1) remains untested.")
print("finished")
