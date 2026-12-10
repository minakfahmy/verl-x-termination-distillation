# ULTRON Stage 1 · Milestone B5A: Inference Repeatability and GPU Memory Validation, 2026-10-09

**Status:** implemented and CPU-validated. **No GPU job has been submitted.** The GPU experiment (§8) needs explicit approval.

**Commits (local, not pushed):**
- `2f1fca1`: B4 preservation (report + progress record).
- `ddf5b55`: B5A experiment.
- `1966c71`: fix found by the Turing dry run.

**Deployed (read-only):** `turing:~/scratch/ultron/code-1966c71`, 73/73 files hash-identical to `git archive 1966c71`. The older `code-ddf5b55` deploy is superseded; do not launch from it.

**Scope warning.** All GPU work planned here uses the 8 + 4 B4 **dev** items. Every rate in this milestone has n ≤ 8. It can falsify determinism hypotheses and certify memory limits. It cannot certify agreement rates or capability.

---

## 1. Phase A: forensic review of B4 (job <job-id>)

Every number below was recomputed from raw artifacts: CRC-sealed generation records with token IDs, `probe.json`, `gpu-usage.csv`, `model-hashes.json`, and the job log. Elapsed time and MaxRSS were confirmed with `sacct` on Turing.

### 1.1 Verified (MEASURED)

| Claim | Raw evidence | Status |
|---|---|---|
| Model `Qwen/Qwen3.8-27B` @ `1d4bf0f…` | run.json `model.revision`; in-job hash 32/32 vs upstream tree (28.4 s) | ✔ |
| Tokenizer / template | chat-template sha256 `c3cf9e34…`; special-token IDs 248044–248069 checked at load | ✔ |
| Quantization | bnb NF4, double quant, bf16 compute, uint8 storage, sdpa, single device `cuda:0` | ✔ |
| Prompts | per-task `*-prompt-1`; identical `prompt_ids_sha256` per item in bs1 and bs4 | ✔ |
| Thinking | N: `enable_thinking=false`, prefix `<think>\n\n</think>\n\n`; T: effort `low` | ✔ |
| Generation | N greedy (all sampling fields null), 2048, timeout 900 s; T T=1.0/top-p 0.95/top-k 20, 8192 | ✔ |
| Batching | bs4 = 2 static batches in item-ID order (padded widths 508 / 477; up to 315 pad tokens) | ✔ |
| Runtime | 35:11 elapsed (`sacct`), 1 GPU → 0.59 GPU-h; MaxRSS 38.1 GiB (39,994,856 KiB) | ✔ |
| Throughput | bs1 9,044 tok / 934.6 s = **9.68**; bs4 10,142 tok / 396.8 s = **25.56** tok/s | ✔ |
| Memory | per-batch torch peaks 16.80–17.89 GiB (runs), 16.87–19.69 GiB (probe); nvidia-smi max 20,905 MiB | ✔ |
| Truncation | exactly one: `logic.zebra/dev/L3/001`, `finish=length` at 2048 in **both** bs1 and bs4 | ✔ |
| Scores | N bs1 7/8, N bs4 7/8 (same 7 items), T 4/4 | ✔ |
| bs1 vs bs4 | 0/8 token-identical; first divergence at 35, 43, 74, 136, 173, 205, 556, 652; 8/8 parsed answers and scores agree; divergence also in 2 zero-padding rows | ✔ (re-derived by the new `ultron_eval.repeat`) |

### 1.2 Discrepancies and corrections

| # | Reported | Raw artifacts show | Consequence |
|---|---|---|---|
| D1 | Arm T thinking share "≈ 50%" (ESTIMATE, chars/4) | **71.2%** measured exactly from token IDs (position of `</think>` = id 248069): 67 / 60 / 78 / 81% per item | Thinking tokens dominate arm-T cost; the B4 heuristic underestimated it |
| D2 | bs4 "2.6×" speed-up | 2.6× is a tok/s ratio over **different work**: bs4 produced 12% more tokens (10,142 vs 9,044) because the paraphrase divergence changed output lengths. Wall-clock time for the same 8 items: 935 s → 397 s = **2.36×** | Batch size changes output length, so cost models must not assume equal token counts across bs |
| D3 | bs8 × 4096 peak "≈ 21.6 GiB" | The formula adds end-of-decode KV growth to the probe's peak, but the probe's peak is a **prefill** peak (§4.2). About 1.4 GiB of prefill activations are freed before decoding, so they are double-counted. The formula also omits the allocator reserve and non-torch memory. Re-derived: ≈ 20.4 GiB allocated, ≈ 20.8 reserved, ≈ 21.1 on the device (§4) | 21.6 is a conservative bound for *allocated* memory, but it was not a correct model. B5A measures the value directly |
| D4 | Summary "non-thinking 4/4" | Arm N scored 7/8. 4/4 holds only on the 4 items shared with arm T | The B4 report is correct; the summary framing is not |
| D5 | "probe bs1 8.31 < 9.68 because of warm-up" | Unmeasured explanation. The probe's 256 tokens also carry a 594-token prefill. The in-run per-batch decode rate is 9.59–9.71 steps/s (CV 0.4%) | Treat it as a hypothesis, not a finding |
| D6 | `hf_probe.py` docstring offered `--prompt-tokens-target` | The option did not exist | Fixed: `--pad-to` is now implemented and documented |

### 1.3 Hidden methodological defects found (none affected B4's results)

- **H1. Wall-clock timeout would nearly bind at bs8 × 4096.** `timeout_s=900` applies per *batch*. A bs8 batch running to 4096 steps at ≈ 6 steps/s takes ≈ 685–760 s. A slow node, throttling, or longer contexts could make the clock rather than the token budget end the generation. That would make truncation depend on machine speed (non-reproducible) and zero all 8 rows of the batch. → **N v2: `timeout_s` 2400** (≥ 3× expected), so the token budget binds deterministically.
- **H2. Resume changes numerics.** After an interruption, the runner re-sends only the unfinished members of a batch. Since the GPU numerics depend on batch shape, a resumed item is generated under different numerics than planned. → `repeat` flags such items as *rebatched*, using the recorded `batch.size`, and excludes them from exact-repeat verdicts.
- **H3. OOM is retried at the same shape.** With the default `--max-attempts 3`, a deterministic bs8 OOM late in a 4096-step batch would be retried twice more, wasting up to ≈ 35 GPU-min. → B5A uses `--max-attempts 1` (an OOM is a finding). B5B policy: §7.
- **H4. Straggler cost.** A static batch runs until its longest row stops. In B4, one truncated item kept bs4 batch 1 running for 2048 steps. At 4096 tokens this effect doubles. → The cost model in §8.3 uses batch-max lengths, not mean lengths.

---

## 2. Concepts

**1. Deterministic vs stochastic decoding.** At step *t* the model outputs logits *z* ∈ ℝ^V, with V = 248,320.
- *Greedy* decoding picks `argmax_i z_i`. The procedure is deterministic, but its output is only as reproducible as *z* itself.
- *Sampling* (arm T) draws from `softmax(z/T)`, restricted by top-k = 20 and top-p = 0.95, using a pseudo-random generator seeded per item (`derive_seed(seed, item_id, arm)`). With the same seed, the same logits and the same sequence of RNG calls, it reproduces the same draw. A seed fixes the *random numbers*, not the *logits*.
- Hence the B5A question for both arms is whether the logits are bitwise reproducible.

**2. Why GPU computation can be nondeterministic.** Floating-point addition is not associative.
- Example: (1e8 + 1) − 1e8 = 0 in fp32, but 1e8 − 1e8 + 1 = 1. In bf16, with an 8-bit mantissa, rounding is coarse: 256 + 1 = 256.
- A matrix product is a large sum, and kernels split it across threads (split-K, warp reductions).
- If the *order* of partial sums varies from run to run (atomics, or a scheduler-dependent split), the result varies in the last bits.
- Most cuBLAS GEMMs and SDPA forward kernels use a fixed order for a fixed shape and are run-to-run deterministic. Ops with atomic accumulation are not.
- B5A records the PyTorch determinism switches (`deterministic_algorithms`, cuDNN flags, TF32/bf16 reduction, SDPA backends, `CUBLAS_WORKSPACE_CONFIG`) without changing them, so it measures the production configuration.

**3. Why batching changes numerics.** A different batch size gives a different GEMM shape (M = rows), so the kernel launcher may choose a different tiling, split-K factor, or kernel (e.g. bitsandbytes uses a fused 4-bit GEMV at one token per step but dequantize + GEMM at bs > 1). The reduction order changes, and so do the last bits of *z*.
- Greedy decoding amplifies this at near-ties. If the top two logits differ by less than the perturbation (for bf16 noise, often 10⁻² to 10⁻³ in logit units), argmax can flip.
- From then on the sequences are different texts: autoregressive divergence.
- B4 saw exactly this, at near-tie paraphrases (" Case A" / " Scenario A"), even in rows with zero padding.

**4. KV-cache growth.** Each full-attention layer stores K and V for every past token. Per token:
- 16 attention layers × 2 (K, V) × 4 KV heads × 256 dims × 2 B = **64 KiB/token**.
- For a batch: KV = bs × (P + N) × 64 KiB, where P is the padded prompt width and N the tokens generated so far.
- The 48 Gated-DeltaNet layers keep a **fixed** recurrent state instead: ≈ 148 MiB per row, independent of length. This hybrid design is why a 27B model fits 8 × 4.8k tokens on 24 GB at all.
- Example: bs = 8, P = 768, N = 4096 gives 8 × 4,864 × 64 KiB = 2.38 GiB of KV, plus 1.16 GiB of DeltaNet state.

**5. Why longer budgets raise memory risk.**
- KV grows linearly in N for **every** row of a static batch, including rows that already stopped, because they keep decoding padding until the longest row ends.
- One runaway item therefore makes the whole batch reach N_max. Doubling the budget from 2048 to 4096 adds 8 × 2048 × 64 KiB = 1 GiB at bs8.
- The allocator also has to find ever-larger contiguous blocks as the cache is concatenated step by step. That raises fragmentation risk late in the batch, which is the worst moment to OOM.

**6. Throughput vs latency.**
- *Throughput* is tokens per second over the whole job. It sets cost: GPU-h = tokens / throughput.
- *Latency* is the time until a given item's answer is complete.
- Batching raises throughput (B4: 9.7 → 25.6 tok/s at bs4) but raises latency: every row waits for the batch's slowest row (B4 bs4 batch wall 280 s vs 116–211 s per item at bs1).
- For offline evaluation only throughput matters. Latency matters for timeouts (H1) and for an interactive ULTRON.
- B5A also reports **decode steps/s** (row-steps per wall second). That rate normalizes away output-length differences, so runtime variability can be compared on identical work.

**7. Why repeatability matters for distillation.**
- Distillation trains a student on the teacher's outputs. The dataset is a deterministic function of (teacher, prompts, config) *only if* the generation is reproducible.
- Otherwise, a regenerated dataset is a different dataset, an audit cannot regenerate a suspicious sample, and a student-vs-teacher comparison mixes model differences with numerical noise.
- If generation is not bitwise reproducible, the remedy is procedural: generate once, store token IDs plus full provenance, and treat the stored outputs as the artifact.
- B5A decides which of the two regimes ULTRON is in.

**8. How B5A informs B5B.** B5B is the full baseline: 410 items per arm on the held-out split, after approval. It needs four fixed choices:
- arm N's token budget;
- arm N's static batch size (memory-safe and fast);
- a statement of what a rerun reproduces (tokens, answers, or only scores);
- a cost estimate that holds up.

B5A measures each of these directly (§5, §7).

---

## 3. Experiment design (Phase C)

### 3.1 Hypotheses (pre-registered in `experiment.json` before any GPU work)

- **H-det (within job):** for a fixed configuration (bs, batch composition, code, node), greedy generation is **token-identical** across fresh processes.
- **H-det (cross job):** H-det also holds across jobs and nodes of the same hardware type: bs1 vs B4 n-bs1, and arm-T seeded sampling vs B4 t-bs1.
- **H-bs:** across batch sizes, tokens differ (B4) but parsed answers and correctness agree. This is INFORMATIVE only at n = 8.
- **H-mem:** bs8 with 4096 forced new tokens and prompts padded to 768 fits with ≥ 1 GiB headroom.
- **H-budget:** 4096 tokens removes B4's 2048 truncation on dev items. INFORMATIVE.

### 3.2 Why this design and not "bs1 ×2, bs8 ×2"

The requested design repeats bs1 twice and bs8 twice. bs1 at 4096 tokens costs about 16–19 min per repeat, which would put the job at about 75 min. Two improvements give more information for less GPU time:

1. **The bs1 repeat is cross-job, against B4.** B5A's bs1 run (N v2) is compared with B4's n-bs1 (N v1) on the first 2048 tokens.
   - Greedy decoding of the first *m* tokens is the same computation whatever the later budget, so this is a valid repeat.
   - It is also a *stronger* test: a different job, possibly a different node, on another day.
   - The generation code is byte-identical (`41b804c7…`; the job refuses otherwise).
   - Items that B4 cut at 2048 are *censored*: their tokens are compared on the prefix, and their answers are not compared.
2. **Arm T is rerun with its exact B4 spec.** That spec has the identical config hash. Seeded sampling reproducibility is the open question for distillation: arm T is the teacher-style arm, and B4 left it untested.
3. **The bs8 repeat is within-job, in two fresh processes.** This is the configuration B5B would use, so its repeatability is the decision-critical datum.
4. **Memory is certified by a forced worst case, not by luck.**
   - The natural bs8 runs reach 4096 steps only if some item runs away.
   - The probe instead forces 4096 tokens on all 8 rows, with prompts left-padded to 768.
   - The held-out split's longest prompt is ≈ 706 ± 30 tokens. That was estimated from prompt *character lengths* only, at 0.25 tok/char, fitted on the dev items (residual ≤ 26 tokens). No held-out answers or responses were read.
   - Padded positions are masked but still computed and cached, so the memory is exactly that of a 768-token prompt.

Rejected alternatives:
- **Enabling `torch.use_deterministic_algorithms`.** It changes kernels and numerics and would measure a configuration that B5B does not use. If H-det fails, that is the natural B5C follow-up.
- **Testing bs2.** Its throughput is dominated by bs4 and bs8 (§4.4), and its memory is never the binding constraint.
- **Including held-out items.** Forbidden.

### 3.3 Steps (`slurm/b5a_gpu.sbatch`, priority order)

| # | Step | What | Budget + grace | Expected |
|---|---|---|---|---|
| 0 | verify | full SHA-256 of 32 model files vs upstream | 5 + 1 min | 0.5 min |
| 1 | probe8 → gate | bs8, 8 longest dev prompts padded to 768, **4096 forced** tokens; gate (§6 C2) | 16 + 1 min | 12 min |
| 1b | probe4 → gate | only if the bs8 gate fails; same shape at bs4 | 13 + 1 min | 10 min |
| 2 | nP-a | arm N v2 (greedy, 4096), bs = P, the 8 B4 dev items | 15 + 3 min | 7–12 min |
| 3 | nP-b | identical rerun, fresh process | 15 + 3 min | 7–12 min |
| 4 | t-r | arm T v1, 4 items, spec identical to B4 t-bs1 | 13 + 2 min | 8.5 min |
| 5 | n1 | arm N v2, bs1, 8 items | 22 + 3 min | 16–19.5 min |
| 6 | CPU | evaluate; `repeat` ×4 (×5 if P = 4); `compare`; acceptance summary | seconds | — |

- **Production batch size P.** The gate sets P = 8 if bs8 passes, else P = 4 if bs4 passes, else 0, in which case there are no batched runs.
- **Walltime guard.** A step is *skipped*, not started and then killed, if its budget plus grace exceeds the remaining walltime minus a 3-minute reserve for analysis. So a slow job loses the least important step (n1) first.
- **Optional lean profile.** `B5A_SKIP=n1` gives ≈ 40 min. It loses C4 and C6.

---

## 4. Memory feasibility (Phase D)

### 4.1 Components (bs rows, padded prompt P, generated N)

| Component | Size | Source |
|---|---|---|
| Weights after load (NF4 linear + bf16 embeddings / lm_head / norms / conv) | 16.44 GiB (17,653,780,480 B) | measured, B4 |
| DeltaNet recurrent + conv state | 148 MiB × bs | arithmetic (B3) |
| KV cache | 64 KiB × bs × (P + N) | arithmetic; exact |
| Prefill activations (transient) | ≈ 400 KiB × bs × P | **fitted**: 397.8–403.1 KiB at bs 2/4/8 in the probe, 384–400 in the runs |
| Decode-step transients (bnb dequant buffers at bs > 1, KV concatenation copy, logits) | ≤ 64 + 46 × bs MiB | **bounded** by B4: ≤ 113 MiB at bs1, ≤ 251 MiB at bs4 |
| Allocator reserve (reserved − allocated) | 0.17–0.45 GiB | measured, B4 (0.45 at bs8) |
| Non-torch (CUDA context, cuBLAS workspace) | ≈ 0.29 GiB | measured: nvidia-smi 20,905 MiB − torch reserved 20,612 MiB |
| Visible to torch | 23.60 GiB (A30, ECC) | measured |

### 4.2 Fitted model and its credibility

Peak = max(prefill, end-of-decode):
- Prefill = W + bs·S + bs·P·(64 KiB + 400 KiB)
- End-of-decode = W + bs·S + bs·(P+N)·64 KiB + transient

The model reproduces all 4 probe peaks within 0.1% (asserted in `tests/test_memgate.py`). It is consistent with all 14 run batches.

**Key insight.** Every B4 peak was a *prefill* peak. The 256-token probe never decoded far enough for the KV cache to dominate. Long generations move the peak into the decode phase. That regime has **never been measured**, so the B5A probe measures it.

### 4.3 Predictions at P = 768, N = 4096 (ESTIMATES)

| bs | prefill | end-of-decode | torch peak | + reserve | headroom after 0.5 GiB non-torch |
|---|---|---|---|---|---|
| 1 | 16.93 | 16.99 | 16.99 GiB | 17.15 | 5.95 GiB |
| 2 | 17.41 | 17.48 | 17.48 | 17.64 | 5.46 |
| 4 | 18.38 | 18.45 | 18.45 | 18.71 | 4.39 |
| 8 | 20.32 | 20.39 | 20.39 | 20.83 | **2.26** |

- The model first violates the 1 GiB margin at bs 11.
- **Verdict on the 21.6 GiB estimate:** it is credible as an upper bound on allocated memory, for the wrong reasons (D3).
- The predicted bs8 device total is ≈ 21.1 GiB of 24.6 (86%).
- Headroom is still finite, and three unmodelled effects remain:
  - fragmentation over hundreds of batches in one process;
  - 4096-step concatenation growth;
  - driver/node variation.
- Hence bs8 is **not** assumed safe. The forced probe either certifies it or rejects it.

### 4.4 Batch-size trade-off (throughput from B4; memory from §4.3)

| bs | decode steps/s | row-steps/s | relative | worst-case headroom |
|---|---|---|---|---|
| 1 | 9.7 | 9.7 | 1.0× | 5.95 GiB |
| 2 | ≈ 9.1 (probe) | ≈ 18 | 1.9× | 5.46 |
| 4 | 7.3–7.5 | ≈ 29.5 | 3.0× | 4.39 |
| 8 | ≈ 6.0 (probe) | ≈ 48 | 4.9× | 2.26 |

- bs8 does the most work per GPU-second even in the worst straggler case, where every batch runs to 4096. Its only cost is memory headroom.
- bs2 is dominated: it is no safer in practice, because bs4 already has 4.4 GiB of headroom, and it is 1.6× slower than bs4.
- **Fallback ladder:** bs8 → bs4 → bs1. It is decided **once, before the run**, from the gate. It never changes mid-run, because mixing batch sizes inside a run would mix numerics.

---

## 5. Repeatability methodology

`python3 -B -m ultron_eval.repeat RUN_A RUN_B` reads raw records only and never reads gold.

- **Four levels, never merged:**
  - token identity of the generated IDs, with the first divergence index;
  - text identity;
  - parsed-answer agreement: the scorers' strict extraction, normalized, where identical failure statuses count as agreement;
  - correctness agreement: the primary score.
- **Comparison kind** comes from the two frozen run specs:
  - *same-config*;
  - *batch-size*: greedy only, because sampling streams are tied to the batch;
  - *budget*: a prefix comparison on min(budgets), with censoring.
  - Any other difference is refused: model, prompts, item set, seeds, or sampling. A generation-code difference is refused unless `--allow-code-change` is given.
- **Integrity:**
  - Identical prompt-token hashes are required per item.
  - Torn shards are refused.
  - Wall-clock timeouts are never repeat data, because they depend on machine speed.
  - Items generated outside their nominal batch (resume, retry) are listed and excluded from the exact verdict.
- **Runtime variability:** relative difference in decode steps/s between batches with identical membership *and* identical generated length. This is the same work, so the difference is pure timing noise.
- **Statistics:** Wilson 95% intervals on every rate. "Exact repeat" is all-or-nothing, because it tests a determinism hypothesis that one counterexample falsifies.

---

## 6. Acceptance criteria (pre-registered; evaluated mechanically by `tools/b5a_report.py finish`)

| ID | Criterion | Why this criterion and threshold |
|---|---|---|
| C1 | Model loads in every GPU step; 32/32 SHA-256 | Every later result is conditional on the verified checkpoint |
| C2 | Forced worst case passes the gate at the production bs: no OOM, the run really was forced-length and padded, **headroom ≥ 1 GiB** after a 0.5 GiB non-torch reserve; no CUDA_OOM in any run | Margin = the largest measured allocator slack at bs8 (0.45 GiB) + held-out prompt-length estimation error (≈ 0.1) + ≈ 0.5 GiB for effects one probe cannot see. Derived, not arbitrary; parameterised and recorded |
| C3 | Production bs, 2 fresh processes: **all** items token-identical | Tests bitwise determinism; a single counterexample falsifies it |
| C4 | bs1 vs B4 n-bs1 on the common 2048 budget: all token-identical | Cross-job/node determinism at the kernel level, without batching |
| C5 | Arm T vs B4 t-bs1, same spec: all token-identical | Seeded-sampling reproducibility, which is what distillation needs |
| C6 | bs1 vs production bs: parsed-answer and correctness agreement | **INFORMATIVE.** 8/8 has a Wilson 95% lower bound of 0.68, so it cannot certify the plan's ≥ 98%. A disagreement is listed for inspection, not pass/fail |
| C7 | Truncations at 4096 | INFORMATIVE: a truncation at 4096 on dev means B5B needs per-task budgets or an explicit truncation policy |
| C8 | Decode rate on identical work varies ≤ 10% between repeats | B4's within-job spread was 1.2% (9.59–9.71 steps/s). Beyond 10%, timing projections and timeout margins are unreliable (throttling, contention) |
| C9 | Every run: frozen spec, B4 generation-code hash, host, commit | Provenance; cross-job comparisons are only clean on the same code |

**Not claimed even if all criteria pass:**
- reliability on the held-out split;
- reliability on harder levels or other tasks;
- determinism on other hardware or driver versions;
- capability.

---

## 7. Decision rules for B5B (pre-registered)

| Outcome | B5B configuration |
|---|---|
| C2 pass at 8, C3 pass | Arm N: **N v2, bs 8**, fixed composition. Reruns reproduce tokens (claim limited to the same hardware and stack) |
| C2 pass at 8, C3 FAIL | Nondeterministic kernels at the batched shape. If C4 passes, bs1 is deterministic: choose between bs1 (≈ 2.5× cost) and bs8 with answer-level reproducibility only. **User decision** |
| C2 fails at 8, passes at 4 | N v2, bs 4 (≈ 1.6× the bs8 cost); C3 is evaluated at bs4 |
| C4 or C5 FAIL | Not bitwise reproducible across jobs: adopt a "generate once, store token IDs" policy for every teacher/eval artifact; report repeat agreement as a measured rate |
| Any OOM in B5B | Not retried at the same shape (`--max-attempts 1` for OOM); the run is stopped and re-planned at the next ladder step, never mixed |

---

## 8. Phase G: GPU pilot plan (NOT launched)

### 8.1 Pre-flight (verified 2026-10-09)

| Check | Result |
|---|---|
| Account / partition | `<account>` → `<partition>` (QOS cap 2 GPU / 64 CPU / 250G per user); the job requests 1 A30, 8 CPU, 64G |
| GPU availability | 7 A30 nodes idle (<gpu-node>…29); `sbatch --test-only`: would start immediately on <gpu-node>/22 |
| Active jobs | none under the account: no Resume AI and no ULTRON jobs running |
| Slurm / bash / python | Slurm 25.05.7; bash 5.2; `/usr/bin/python3` 3.12.3 (analysis); GPU venv python 3.11.12 (env lock unchanged) |
| Model provenance | `Qwen/Qwen3.8-27B @ 1d4bf0f…`; re-hashed 32/32 in 39–40 s by both CPU dry runs |
| B4 references | `runs/pilot-d1-<job-id>/{n-bs1,n-bs4,t-bs1}` present and read-only (`dr-xr-xr-x`); B5A only reads them |
| Output | new `~/scratch/ultron/runs/b5a-<jobid>` (the script refuses an existing dir); log `logs/b5a_gpu-<jobid>.out` |
| Memory | predicted 20.4 GiB allocated / ≈ 21.1 GiB device at bs8 worst case (§4.3); MaxRSS ≈ 38–40 GiB < 64G |

### 8.2 Runtime estimate

- **Expected:** ≈ 55–60 min, ≈ 0.95 GPU-h: 0.5 + 12 + 9 + 9 + 8.5 + 17.5 + 6 loads × 0.5.
- **Best case:** ≈ 50 min.
- **Walltime:** `--time=01:30:00`. The guard skips rather than kills, so the worst case is bounded at 90 min.
- **Against the requested 30–45 min:**
  - That window holds only with the lean profile (`B5A_SKIP=n1`, ≈ 40 min).
  - The full design needs ≈ 57 min, because the decision-critical bs8 worst-case probe alone is ≈ 12 min: 4096 steps at ≈ 6 steps/s.

### 8.3 Revised B5B arm-N cost (ESTIMATE; replaces B4 §3's bs8 ≈ 3.1 GPU-h)

- Static batches run to their longest row.
- With a 4096 budget, 410 items at bs8 give 52 batches.
- Cost:
  - batch maxima ≈ 2,500 tokens: ≈ 6 GPU-h;
  - every batch hits 4096: ≈ 9.9 GPU-h.
- Across 2 A30 shards: ≈ 3–5 h of wall time.
- B5A's bs8 runs and the length distribution will tighten this.

### 8.4 Launch command (requires explicit approval)

```
cd ~/scratch/ultron/code-1966c71 && sbatch --export=ALL,ULTRON_CODE=$PWD slurm/b5a_gpu.sbatch
```

---

## 9. Implementation summary (Phase E)

| File | Purpose |
|---|---|
| `ultron_eval/repeat.py` | Repeatability analysis (§5) |
| `ultron_eval/memgate.py` | Memory gate + fitted memory model (§4, C2) |
| `tools/hf_probe.py` | Gains `--pad-to`, determinism-flag capture, request echo; docstring fixed (D6) |
| `tools/b5a_report.py` | `init`: frozen manifest (code commit, file hashes of the script/configs/env lock, B4 config hashes, gate parameters, criteria); `finish`: mechanical verdicts |
| `configs/gen/N-v2.json` | Arm N v2: 4096 tokens, timeout 2400 s (N v1 kept for history) |
| `slurm/b5a_gpu.sbatch` | The experiment: guards for the deploy, the generation-code hash (must equal B4's), the B4 references and an existing output dir; priority order + walltime guard; 2 s nvidia-smi sampler (memory, utilisation, power, temperature, SM clock) |
| `slurm/b5a_dryrun_cpu.sbatch` | The same script on CPU with the fake backend |

- **Generation code is unchanged.** runner, store, suite, common and backends are byte-identical to B4 (`41b804c7…`), and the job refuses to run otherwise.
- **Frozen inputs untouched.** No benchmark answers, model files, or B4 artifacts were modified.

## 10. CPU validation (Phase F)

**Regression suite.** 228 tests, 0 failed, 0 errors, 0 skipped (with `ULTRON_SUITE_DIR`):
- macOS Python 3.13.5 and 3.11, on the working tree and on a clean `git archive 1966c71` export.
- Without the suite dir: 228 run, 8 skipped (the real-suite tests), OK.
- 188 pre-existing tests unchanged and passing; 40 new.

**New tests:**
- `test_memgate` (10): the B4 peaks are reproduced; simulated OOM; tight memory; non-forced or unpadded probes; missing/duplicate/CPU rows; CLI exit codes; frozen outputs.
- `test_repeat` (16): runner records from the HF backend with a mock runtime. Covers:
  - exact repeat;
  - simulated nondeterminism, detected at the right token while answers still agree;
  - answer and correctness disagreements;
  - batch-size and budget kinds, with censoring;
  - resumed partial batch flagged as *rebatched*, and an interrupted whole batch correctly *not* flagged;
  - OOM without retry (not comparable) and with retry (attempt 2 = rebatched);
  - seeded sampling repeat;
  - refusals: different arm, seed or code; sampled runs at different batch sizes; prompt-token mismatch; torn shard;
  - CLI.
- `test_b5a` (14): probe padding and masking; manifest freezing; verdict logic; gate constants that must match the script. End-to-end **bash runs of the real job script** with stub nvidia-smi/timeout/probe, the fake model and fake B4 references:
  - gate pass → bs8, with all 4 analyses;
  - bs8 OOM → bs4 + cross-bs4 analysis;
  - tight bs8 + crashed bs4 → no batched runs;
  - crashed probes → C2 FAIL;
  - walltime → steps skipped, not started;
  - refusals: generation-code drift, stale deploy, existing output dir.

**Mutation check.** 11/11 targeted mutations caught (gate rules, censoring, rebatch detection, prompt-hash check, code-hash refusal, gate fallback, walltime guard, verdict logic).

**Turing CPU dry runs (no GPU):**
- **Job <job-id> (code-ddf5b55, 41 s):** the real 32/32 hash; the probes refused the fake model → P = 0; runs, evaluate and the acceptance summary OK; `repeat` correctly refused to compare fake-model runs with the real B4 runs. It also exposed one defect: C2 reported NOT_RUN instead of FAIL when the probes crashed. Fixed in `1966c71`, with a test.
- **Job <job-id> (code-1966c71, 40 s):** C2 = FAIL with reasons; all else as designed.

## 11. Remaining risks

1. **The bs8 gate can only certify what it measures:** one 4096-step batch in a fresh process. Fragmentation drift over ≈ 26 batches per shard in B5B is covered only by the margin.
   - Mitigation: B5B records per-batch reserved memory, so a trend would show early.
2. **n = 8.** Agreement rates are not estimable to the plan's 98% from dev data. C6 is informative only.
3. **Only one hardware type** is tested (A30, driver 595.71.05, torch 2.14.0+cu130). Determinism claims do not transfer to other GPUs or stacks.
4. **The node may differ from B4's** (<gpu-node>). If C4/C5 fail, node-level variation cannot be separated from job-level variation without another run. The hostname is recorded per session.
5. **The arm-T rerun covers 4 easy items (L0/L1)** at ≈ 1.1k tokens. Longer thinking traces have more divergence opportunities.
6. **Runtime estimates for bs8 at long context** extrapolate the 256-step probe rate (≈ 6 steps/s). SDPA cost grows with context, so per-step speed may fall by a few percent. The step budgets have ≥ 25% slack.
7. **The held-out prompt length (≈ 706 tokens) is a character-based estimate.** The 768 padding gives ≈ 2σ slack. B5B's backend pre-flight tokenizes every prompt before loading, so a longer prompt would be visible before any GPU work.

## 12. Exact next action

Approve and launch the B5A GPU job (1× A30, `--time=01:30:00`, expected ≈ 57 min):

```
ssh <user>@<login-node>
cd ~/scratch/ultron/code-1966c71 && sbatch --export=ALL,ULTRON_CODE=$PWD slurm/b5a_gpu.sbatch
```

For the ≈ 40-minute lean variant, add `B5A_SKIP=n1` to `--export`. Afterwards: copy the run locally and read `acceptance.txt` + `experiment-result.json`, then apply the §7 decision table to fix the B5B configuration.
