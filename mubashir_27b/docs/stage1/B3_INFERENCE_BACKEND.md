# ULTRON Stage 1 · Milestone B3: Real Qwen Inference Backend (CPU-validated)

Status 2026-10-09: **implementation-complete on CPU. Not GPU-validated.**
- No GPU job was submitted. The GPU pilot script passed `sbatch --test-only`, which validates resources and creates no job.
- No Qwen weights were loaded. Weight shards were only *hashed*, read-only, by the existing integrity tool.
- No training, fine-tuning or distillation.
- Nothing under `~/scratch/resume-ai` was modified. Its venv interpreter and model directory were used read-only.

Two CPU-only Slurm jobs ran:

| Job | Name | Wall | AllocTRES | Result |
|---|---|---|---|---|
| <job-id> | `ultron-b3-cpu` | 62 s | cpu=4, mem=16G, no gpu | Integration: 26/26 checks; 185 unit tests OK under the locked venv |
| <job-id> | `ultron-pilot-dryrun` | 40 s | cpu=4, mem=8G, no gpu | Full pilot control flow with the fake backend; integrity gate 32/32 |

---

## 1. Architecture

```
 runner.py ── Request(item_id, prompt, seed) ──► HFBackend.generate(batch)            backends/hf.py (pure Python)
     ▲                                             │ ChatFormatter: messages → chat template → token ids
     │                                             │ left_pad → runtime.generate → split_continuation
     │                                             ▼
     │                                    TorchRuntime                                backends/hf_torch.py
     │                                    (the only torch/transformers import:        (thin adapter)
     │                                     load, tensors, model.generate, CUDA memory)
     └── Generation(finish_reason, text = template prefix + continuation,
                    token counts, meta{token ids, hashes, batch memory/latency}) ──► store (backend_meta) ──► evaluate
```

**What was built.** A `hf` backend kind that satisfies B2's existing contract unchanged. It is configured entirely by `configs/models/qwen3.8-27b-nf4.json`.

**Why it is split in two.** Almost every bug that would silently corrupt a benchmark lives in *interpretation*, not in matrix multiplication. Examples:
- the wrong prompt format;
- prompt tokens leaking into the answer;
- a wrong finish reason;
- an inherited sampling default.

`hf.py` holds all of that as pure Python, unit-tested on a laptop. `hf_torch.py` is ~200 lines of glue that only moves data in and out of torch. It is exercised by the real-library CPU job (§7).

**Future models.** A new model or version is a new JSON config: path, revision, template hash, special tokens, quantization. A different engine (e.g. vLLM) is a new runtime or backend. The runner, store, scorers and reports are unchanged.

### Files

| File | Status | Purpose |
|---|---|---|
| `ultron_eval/backends/hf.py` | new | Config validation, chat formatting, token accounting, padding, continuation extraction, finish reasons, error classification, integrity, provenance |
| `ultron_eval/backends/hf_torch.py` | new | `TorchRuntime`: load (NF4 or unquantized), `generate()`, CUDA memory, error classification, hardware |
| `ultron_eval/envcheck.py` | new | Environment-drift guard against `configs/env.lock.json` |
| `ultron_eval/backends/__init__.py` | extended | `Generation.meta`, `describe()`, `stats()`, `BackendFatalError`, `BackendInitError`; registry `hf` |
| `ultron_eval/runner.py` | extended | Stores `backend_meta`. Backend identity goes in start events, stats in end events. Fatal-error stop. Init-failure session plus exit code 3. `--limit-per-task` pilot sampling. |
| `ultron_eval/evaluate.py` | extended | Sessions/perf carry measured load and peak memory; sampled runs evaluable; failed sessions no longer trigger a false MIXED HARDWARE caveat |
| `ultron_eval/backends/fake.py` | 3 lines | Gold lookup works for sampled item sets |
| `ultron_eval/provenance.py` | 3 lines | Records `PYTORCH_CUDA_ALLOC_CONF`, `HF_HUB_OFFLINE`, `OMP_NUM_THREADS`, `ULTRON_MODEL_ROOT` |
| `configs/models/qwen3.8-27b-nf4.json` | rewritten | Full `hf` config; portable `${ULTRON_MODEL_ROOT}` path |
| `tests/test_hf_backend.py`, `tests/test_envcheck.py` | new | 50 CPU tests |
| `tests/test_runner.py` | 1 test replaced | The obsolete "hf_nf4 is not implemented" check became two stronger checks (§8) |
| `tools/b3_cpu_integration.py`, `slurm/b3_cpu_integration.sbatch` | new | Real-library CPU integration job |
| `tools/hf_probe.py` | new | Batch-size / memory / throughput sweep (pilot step 1) |
| `slurm/pilot_gpu.sbatch`, `slurm/pilot_dryrun_cpu.sbatch` | new | GPU pilot (**not submitted**) and its CPU dry run |

Not changed: B1 generators, scorers, builder, task registry, suite config, frozen suite or manifests, and every B1/B2 test except the one replaced stub check.

---

## 2. Model identity (verified, not assumed from file names)

| Field | Value | Source |
|---|---|---|
| Model / revision | `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | B1 manifest (32/32 files vs upstream). Re-hashed in job <job-id>: 32/32 in 39 s. The backend also checks the HF download metadata revision at every load. |
| Checkpoint architecture | `Qwen3_5ForConditionalGeneration`, `model_type=qwen3_5`, a vision-language model | `config.json` |
| What ULTRON loads | `Qwen3_5ForCausalLM`, text only: no vision tower, no MTP head | Job <job-id>: `AutoModelForCausalLM` on the meta device. The backend refuses any other class. |
| Text parameters | **26,895,998,464**: decoder Linear 24.35 B, `embed_tokens` 1.27 B, `lm_head` 1.27 B, other 2.6 M | Job <job-id> (exact count on the meta device, no weights loaded) |
| Layers | 64 = 16 × (3 Gated DeltaNet + 1 gated full attention); hidden 5120; 24 Q / 4 KV heads, head_dim 256 | `config.json` |
| Context window | 262,144 configured. ULTRON budget: `max_context_tokens` 16,384 | `config.json`; §4 |
| Tokenizer | `Qwen2Tokenizer`, 248,077 entries (model vocab 248,320); no BOS | Job <job-id> |
| Special ids | `<\|endoftext\|>` 248044 (pad, stop), `<\|im_start\|>` 248045, `<\|im_end\|>` 248046 (stop), `<think>` 248068, `</think>` 248069 | Job <job-id> vs config; checked at every load |
| Chat template | SHA-256 `c3cf9e34…1041`. `chat_template.jinja` and the copy embedded in `tokenizer_config.json` are byte-identical (checked), so it does not matter which one transformers picks. | Turing inspection; checked at every load |
| Modalities | The checkpoint supports text, image and video. **ULTRON uses text only.** | `config.json`, `preprocessor_config.json` |
| Libraries | torch 2.14.0+cu130, transformers 5.17.0, bitsandbytes 0.50.2, accelerate 1.15.0, tokenizers 0.23.2 (Python 3.11.12) | `env.lock.json`; drift = 0 packages (job <job-id>) |
| Linear-attention kernels | **Pure-PyTorch fallback.** `flash-linear-attention` and `causal-conv1d` are not installed. | transformers warnings in job <job-id>. This explains the slow measured 9.3 tok/s. |

---

## 3. Tokenization and chat templates: how a benchmark item becomes model input

**Tokenization.** A tokenizer maps text to integer ids. Qwen uses byte-level BPE (byte-pair encoding):
- Frequent character sequences become one id. Rare text falls back to smaller pieces.
- Special tokens like `<|im_start|>` are single reserved ids, 248045.
- The model only ever sees ids. "Prompt length" therefore means *tokens*. The B1 dev prompts are 600–2,700 characters but **192–623 tokens** (job <job-id>).

**Chat template.** Qwen was trained on conversations in a specific "ChatML" layout. A Jinja template in the checkpoint produces it. The real arm-N rendering of a knights item, from job <job-id>:

```
<|im_start|>user\nOn an island, every inhabitant is either a knight ... FINAL ANSWER:\n{"Zane": "...", ...}<|im_end|>\n
<|im_start|>assistant\n<think>\n\n</think>\n\n          ← thinking OFF: the template writes an EMPTY think block
```

Arm T (thinking on, `reasoning_effort=low`):

```
<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief ...<|im_end|>\n   ← injected by the template
<|im_start|>user\nOn an island, ...<|im_end|>\n
<|im_start|>assistant\n<think>\n          ← the template OPENS the think block; the model continues inside it
```

Decisions this forced:
1. **The template is applied by the tokenizer itself**, `apply_chat_template`, never re-implemented. Its SHA-256 is pinned in the model config and checked at load. A different template is refused as an "incompatible tokenizer".
2. **`add_special_tokens=False` when tokenizing the rendered text.** The template already contains every special token. A tokenizer that also prepends a BOS would silently corrupt every prompt. Qwen has no BOS, which job <job-id> checked, but the code does not rely on that.
3. **Template kwargs are explicit and validated.** The template's defaults are thinking **on** and effort **xhigh**. So:
   - a config with thinking on must name its effort;
   - a config with thinking off must set effort to `null` (the template would ignore it).

   Either mistake is refused, never defaulted.
4. **The forced assistant prefix is part of the stored response. This was the hidden risk found in B3.**
   - With thinking on, the opening `<think>` is in the *prompt*. The continuation therefore contains `...reasoning...</think>\n\nFINAL ANSWER: ...` with no opening tag.
   - B1's extractor treats "no `<think>` and no `</think>`" as a plain answer.
   - So a reply cut off by `max_new_tokens` *inside* its reasoning would be scored as if the reasoning were the answer, including any draft `FINAL ANSWER:` the model wrote while thinking.
   - Fix: `Generation.text` = template prefix + continuation. The prefix is recorded separately in `backend_meta.assistant_prefix`, so the pure continuation is always recoverable.
   - Test `test_truncated_thinking_with_a_draft_answer_scores_no_answer` shows both sides: the stored text scores `no_answer`, and the bare continuation would have parsed `ok`.
   - The scorers were not modified.
5. **The rendered prompt is checked by round trip**: `decode(encode(text)) == text`. Prompts too long for the budget are refused *before* the model loads (pre-flight over every planned item). Nothing is ever truncated silently.

Note: the template `trim`s user content, so leading and trailing whitespace of a benchmark prompt never reaches the model. This is deterministic and covered by the template hash.

---

## 4. Quantization decision

**What quantization is.** Each weight is stored with fewer bits. bitsandbytes **NF4** works as follows:
- Weights are cut into blocks of 64.
- Each block stores one scale (its absmax) plus a 4-bit code per weight.
- The 16 code values are the quantiles of a normal distribution, because trained weights are roughly normal. That makes NF4 more accurate than uniform 4-bit at equal size.
- **Double quantization** compresses the per-block scales themselves: 8-bit per block, plus fp32 per 256 blocks. This cuts the overhead from 0.5 to ~0.127 bits/weight, about 1.1 GB saved on this model.
- During a forward pass each layer's weights are de-quantized to **bf16 on the fly** (`compute_dtype`). Storage is 4-bit, arithmetic is bf16.

**Memory model for one A30.** 24 GB nominal; 23.60 GiB visible to PyTorch, per Resume AI's OOM reports.

| Component | Size | How derived |
|---|---|---|
| NF4 decoder Linear weights (24.35 B params) | 11.70 GiB | 24.35 B × (0.5 + 0.127/8) B |
| bf16 rest: embeddings, lm_head, norms, conv, gates (2.55 B params) | 4.74 GiB | Not quantized: bitsandbytes leaves `lm_head` in bf16, and embeddings are not Linear layers |
| **Weights total** | **16.44 GiB** | Job <job-id> meta-model count. Resume AI *measured* 16.5 GiB allocated after load (17.06 GiB min peak). Matches. |
| CUDA context + allocator slack | ~0.7–1.0 GiB | Resume AI OOM report: 23.45 GiB in use vs 22.50 allocated by PyTorch |
| KV cache (16 full-attention layers only) | **64 KiB / token** | 16 × 2 (K,V) × 4 heads × 256 × 2 B |
| Gated DeltaNet state (48 layers) | **148 MiB / sequence**, fixed | 48 × 48 heads × 128 × 128 × 4 B (fp32) + conv state |
| Arm N worst sequence (623 + 2,048 tokens) | ≈ 0.31 GiB | 2,671 × 64 KiB + 148 MiB |
| Arm T worst sequence (623 + 8,192 tokens) | ≈ 0.69 GiB | 8,815 × 64 KiB + 148 MiB |

Why "13.5 GB of 4-bit weights" was the wrong mental model:
- The embedding and output matrices (2.5 B parameters) stay bf16, which adds 4.7 GiB.
- The quantization scales add 0.4 GiB.
- The CUDA context adds most of another GiB.

What remains for activations and batching is **≈ 5 GiB**, not 10. This hybrid architecture is unusually KV-cheap: a dense 27B model with 64 attention layers would need 4× the KV cache.

**Decision: NF4 + double quant, bf16 compute, uint8 storage, exactly one device `cuda:0`, SDPA attention, no offloading, batch size 1 as the reference.**

| Alternative | Verdict |
|---|---|
| bf16, no quantization (55.6 GB) | Does not fit in 24 GB. Two A30s are two separate 24 GB memory spaces, so it does not fit across both either. |
| bitsandbytes 8-bit (~27 GB + 4.7) | Does not fit one A30. Splitting across 2 GPUs uses the whole account allocation, and LLM.int8 is slow. |
| FP8 | The A30 (Ampere, sm_80) has no FP8 tensor cores. On Ampere, vLLM runs FP8 weight-only: ~29 GB, 2 GPUs, a new install. Deferred (plan §6). |
| GPTQ/AWQ checkpoints | Not present or verified locally. Would need a new download plus new kernels, and a different model artifact than the QLoRA base. |
| CPU offload (`device_map="auto"`) | Streams weights over PCIe every token: orders of magnitude slower, with different numerics. **Refused.** The backend pins `{"": "cuda:0"}` and fails loudly if any tensor lands elsewhere. Resume AI used `"auto"` and happened to get everything on cuda:0; ULTRON makes that a guarantee. |
| NF4 (chosen) | Measured fit: peak 17.1–20.4 GiB over 526 Resume AI generations, with prompts up to 6.7 k tokens. It is the same base the QLoRA work fine-tunes, so future ULTRON variants compare like-for-like. |

Limitation: results measure **Qwen3.8-27B-as-NF4**, not the bf16 model, and are not comparable to model-card numbers.

---

## 5. Inference mechanics: what `generate()` does, and how results are read back

1. **Prefill.** The whole prompt goes through all 64 layers once. This fills the KV cache and the DeltaNet states and yields logits for the next token.
2. **Decode loop.** Each step feeds *one* new token per sequence:
   - Read all weights once: memory-bandwidth bound, ~16 GiB per step.
   - Produce a 248,320-way logit vector per row.
   - Pick the next token: argmax for greedy (arm N), or sampling with temperature 1.0, top-p 0.95, top-k 20 (arm T).
3. **Stopping.** A row stops when it emits a stop id: `<|im_end|>` or `<|endoftext|>`. Finished rows keep receiving pad ids (248044) while the others continue. The whole call ends when all rows have stopped, `max_new_tokens` is reached, or the wall-clock criterion fires.

**Batching and left padding.** Rows of different prompt lengths are padded on the **left**, with attention mask 0:

```
row 0:  [pad pad pad | <|im_start|> user ... assistant\n<think>\n\n</think>\n\n] → next token at index W
row 1:  [<|im_start|> user ....................... assistant\n<think>\n\n</think>\n\n] → next token at index W
```

Every row's next token then lands at the same index. Job <job-id> measured that padding does not leak into a row:
- last-position logits of a prompt alone vs left-padded inside a batch differ by **5.4 × 10⁻⁷** in fp32;
- greedy continuations at bs=1 vs bs=3 were identical.

That holds for the real Qwen3.5 layer code, including the DeltaNet recurrence, on CPU and fp32. Whether bf16 NF4 GPU kernels are batch-invariant is a separate question, measured by pilot step 3.

**Reading results back** (`split_continuation`, pure and tested):
- The runtime returns `[padded prompt | generated]` per row. The backend **checks that every row starts with exactly the padded prompt it sent**, otherwise `OUTPUT_PROMPT_MISMATCH`. The continuation is then everything after index W.
- First stop id → `stop`. The text is everything before it. The stop token **is counted** in `n_output_tokens`, because the model produced it, but it is not part of the text. The pad that follows is ignored.
- No stop and `max_new_tokens` tokens → `length`. Scored: the token budget is part of the frozen protocol.
- No stop and fewer tokens → `timeout` (B2 rule: never scored), **but only if** the measured wall time actually reached `timeout_s`. Otherwise it is an `UNEXPLAINED_EARLY_STOP` error, never a guess.
- Decoding keeps special tokens and does no whitespace clean-up. The exact generated ids are stored in `backend_meta.output_token_ids`, so any text can be re-derived bit-exactly.

**Generation configuration.** The checkpoint's `generation_config.json` defaults to *sampling* at temperature 1.0. ULTRON builds a complete `GenerationConfig` from the arm config and **replaces** the model's defaults, so nothing is inherited:
- Greedy arms set every sampling field to `None`.
- A greedy config that sets temperature is refused, because it would be silently ignored.
- **Sampling forces batch size 1.** transformers draws one random stream per `generate()` call, so per-item seeds can only be honoured one item at a time. The runner refuses `arm T` with `--batch-size > 1` *before* loading the model.

---

## 6. Reproducibility and failure handling

**Recorded per run, session and item:**

| Where | What |
|---|---|
| `run.json` (identity) | Full model config: revision, quantization, device, template hash, special tokens, context budget. Generation config, prompt versions, suite hash and item set, batch size, `sample` rule, generation-code hash. |
| `sessions.jsonl` start event | `backend.describe()`: backend version, resolved model path, integrity result (manifest hash, files checked, download-metadata revision), env report (critical versions, package-set hash, non-critical diffs), runtime (torch, transformers, CUDA, bitsandbytes, fast-path flag), load (seconds, class, devices, dtype, attention implementation, Linear4bit count, footprint, memory after load, quantization config), tokenizer, formatting (template kwargs, prefixes, prompt-token stats), effective generation settings. Hardware: GPU name, capability, memory, driver, CUDA, cuDNN; deliberately no serial numbers. Host, Slurm, git/deployed commit, relevant env vars. |
| `sessions.jsonl` end event | `backend.stats()`: batches, error/OOM batches, generate wall, prompt/output tokens, peak allocated/reserved, finish-reason counts. Fatal error text. |
| Each record `backend_meta` | Assistant prefix, stop token, output token ids, prompt-id hash, rendered-prompt hash. Batch: wall, rows, padded length, steps, peak memory, tok/s. On failure, `error_kind`. |
| `perf.json` | Load seconds and peak memory per session, **only when measured**. On CPU the memory fields are absent, not zero (tested). |

**Rejected rather than defaulted:**
- unknown or missing config fields;
- unsupported quantization methods, or NF4 on CPU;
- `device_map="auto"`;
- a non-null adapter (not in B3 scope);
- thinking without an explicit effort;
- sampling fields on a greedy arm;
- sampling with batching;
- `max_new_tokens` ≥ the context budget;
- an unset `${ULTRON_MODEL_ROOT}`.

**Failure handling.** Tested on CPU unless marked otherwise.

| Failure | Behaviour |
|---|---|
| Missing model dir / unset path variable | `BackendInitError` before anything loads |
| Missing / changed model file | Integrity: every manifest file's size; SHA-256 of all small files (configs, tokenizer, template, index); download-metadata revision. Full weight hashes are re-checked as pilot step 0 (39 s). |
| Environment drift | Critical package version or Python minor ≠ lock → refused. A critical package recorded as *absent* (e.g. `flash-linear-attention`, which would switch the DeltaNet kernels) must stay absent. Other differences are recorded. |
| Incompatible tokenizer | Template hash, special-token ids, and tokenizer size ≤ model vocab |
| CUDA unavailable / wrong device index | `BackendInitError` with the cause |
| OOM while loading | `BackendInitError("CUDA_OOM while loading ...")` |
| Wrong class loaded / any tensor off-device / NF4 requested but no `Linear4bit` | `BackendInitError` |
| Any init failure in a run | Session recorded as `backend_init_failed` with the error; **exit code 3**, distinct from config error 2 and incomplete 75 |
| OOM during generation | Item errors `CUDA_OOM`, cache freed, retried in the runner's later passes. No silent batch splitting, because the static batch composition is part of reproducibility (B2 §1.3); the pilot chooses a batch size that fits. |
| Other generation exception | Item errors `GENERATION_ERROR`, retried |
| Corrupted CUDA context (`CUDA error`, device-side assert, illegal access) | **New in B3:** `BackendFatalError` → the runner records that batch's errors and **stops** with `backend_failed` (exit 75). Before B3, every remaining batch would have errored instantly and used up all its attempts, leaving the items permanently unretryable. Resume in a new job completes them (tested). |
| Timeout | `MaxTimeCriteria(timeout_s)` → `timeout`, partial text kept, never scored. Limit: it is checked between decode steps, so it cannot interrupt a single long prefill. Prompts are ≤ 623 tokens here, so this is negligible. |
| Interruption (SIGTERM, kill, Ctrl-C) | B2 runner semantics, unchanged and re-tested with this backend: resume equals uninterrupted |
| Malformed output | Stored verbatim. Never repaired; the scorers classify it. |

---

## 7. Validation results

**Local CPU tests** (macOS, stdlib unittest, `ULTRON_SUITE_DIR` = rebuilt frozen suite):

| Run | Result |
|---|---|
| Python 3.13.5 | `Ran 188 tests ... OK` (B1/B2: 138, B3: 50) |
| Python 3.11 | `Ran 188 tests ... OK` (8 suite-dir tests skipped) |
| Locked Turing venv, py3.11 + torch, job <job-id> | `Ran 185 tests ... OK` (snapshot taken before the last 3 tests were written) |

B3 tests by the requested area:

| # | Area | Tests (selection) |
|---|---|---|
| 1 | B2 interface | End-to-end runner → evaluate → no-op resume with the hf backend; every item scored correct from a gold-answering mock; `backend_meta` on every record |
| 2 | Chat template | Kwargs per arm (no effort when thinking is off); prefixes; system turn only when configured; template-hash mismatch; header mismatch |
| 3 | Prompt/continuation | Left-padded batch with different lengths; no prompt tokens in text; runtime returning a different prompt is rejected |
| 4 | Token counting | Prompt tokens = rendered ids; output includes the stop token and excludes padding; token ids re-decode to the text |
| 5 | Generation config | Exact settings for N and T; 9 invalid configs refused; per-item seed passed through; sampling batch refused before load |
| 6 | Errors | OOM / generic → retryable item errors; fatal → stop + resume; init failures (CUDA, load OOM, path) → recorded session + exit 3 |
| 7 | Timeouts | Mixed batch (one row stops, one times out); early stop without timeout = error |
| 8 | Provenance | Sessions carry backend identity, tokenizer, settings, stats, hardware; perf carries load and peak memory |
| 9 | Resource metrics | Present when measured, absent (not invented) on CPU; probe sweep stops at OOM |
| 10 | Recovery | Interrupt mid-run + resume = uninterrupted run; OOM batch retried in pass 2 |
| — | Scoring safety | Truncated thinking with a draft answer → `no_answer`; closed thinking → scored |
| — | Pilot sampling | Deterministic, level-spread, variants follow, evaluable, resumable, part of the identity |
| — | Env guard | Identical / critical drift / must-stay-absent / python minor / non-critical recorded |

**Mutation check:** each of 10 B3 safeguards was disabled in a scratch copy, and **every one made a test fail**:
- no assistant prefix;
- the tokenizer adding specials;
- no timeout clock check;
- no prompt-echo check;
- fatal error not re-raised;
- effort passed with thinking off;
- stop token not counted;
- no pre-flight;
- no template hash check;
- inheriting checkpoint sampling defaults.

**Real-library CPU integration**, job <job-id>: 26/26 checks.
- **Real tokenizer and template:** specials, single-token `<think>`, no BOS, both arms' prefixes, system turn, all 72 dev prompts within budget.
- **Real model config on the meta device:** class and parameter counts.
- **A tiny random model of the same class,** with the real vocabulary and 3 DeltaNet + 1 attention layers, driven through `HFBackend` + `TorchRuntime` and real `generate()`:
  - `length`;
  - `stop` on `<|im_end|>` forced by a logit hook, mid-batch;
  - `timeout` via `MaxTimeCriteria`;
  - padding non-leakage;
  - the full runner + evaluate round trip.

**Not tested anywhere yet:** bitsandbytes NF4 kernels, CUDA, real Qwen weights, real throughput and memory. These need the GPU pilot. **CPU results do not establish GPU readiness.**

---

## 8. GPU pilot (prepared, NOT submitted)

`slurm/pilot_gpu.sbatch`: `--account=$SBATCH_ACCOUNT --partition=$SBATCH_PARTITION --gres=gpu:A30:1 --cpus-per-task=8 --mem=64G --time=01:40:00`.
- `sbatch --test-only` accepted it ("to start ... on <gpu-node>"); that creates no job. `sacct` confirms no such job exists.
- The full control flow was dry-run on CPU with the fake backend (job <job-id>).

| Step | What | Budget | Expected (ESTIMATED) |
|---|---|---|---|
| 0 | `nvidia-smi`; full SHA-256 of all 32 model files; **abort before inference on any mismatch** | 5 min | ~1 min (39 s measured) |
| 1 | `hf_probe`: bs 1/2/4/8 × 256 tokens on the longest dev prompts → peak memory, tok/s; stops at first OOM | 10 min | ~3 min |
| 2 | Arm N, bs=1, 8 items (2 per task, hash-sampled across levels) | 25 min | ~5–10 min |
| 3 | Arm N, bs=4, the same 8 items → batch invariance (`compare`) + batched throughput | 12 min | ~2–4 min |
| 4 | Arm T (thinking, sampling ⇒ bs=1), 4 items | 30 min | ~8–25 min |
| 5 | `evaluate` ×3, `compare` (CPU, stdlib) | — | seconds |

The expected figures use the measured historical **9.3 tok/s** at bs=1, plus 24–45 s per model load (4 loads).

Resource choices:
- **1 GPU:** the model needs one, and the other stays free for the account.
- **8 CPUs, 64 GiB host RAM:** loading mmaps 55.6 GB of bf16 shards. Resume AI's GPU jobs with the same loader peaked at **53.9 GiB MaxRSS** (sacct, jobs <job-id> / <job-id>, all completed under 64G), so 64G is required, not generous.
- **Walltime 1h40, not 2h:** worst case, every budget plus its kill grace, is 6 + 11 + 30 + 17 + 32 = 96 min (the first draft's 10-min step-0 budget summed to 101 min, over the limit; fixed after review). Each step is a separate resumable run, so a budget stop loses nothing. A shorter limit also schedules sooner. Expected use is ~35–50 min, ≤ 1.7 GPU-hours worst case.
- Guards: the script refuses to start unless `$CODE` is a B3+ deploy (`DEPLOYED_COMMIT`, `hf.py`, `hf_torch.py`, `hf_probe.py` present). `nvidia-smi` samples device memory/utilisation every 10 s into `gpu-usage.csv` (torch counters exclude the CUDA context).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation OOMs, as Resume AI's OOM messages recommend. It is recorded in provenance and does not affect numerics.

Pilot success criteria:
- The model loads with all tensors on cuda:0. Load time and memory are recorded.
- Peak memory per batch size is known.
- Arm-N outputs parse at a non-trivial rate on both families.
- The bs=1 vs bs=4 identical-answer rate is measured; batching is adopted only if ≥ ~98% (plan §6).
- The arm-T thinking-length distribution is observed.

**The pilot makes no capability claims** (n = 8 / 4).

**Full-evaluation cost (ESTIMATED; the pilot replaces these guesses).** B1 test split = 210 canonical + 200 variants = 410 items per arm.
- Arm N: ~400 output tokens × 410 / 9.3 tok/s ≈ **4.9 GPU-h at bs=1**. If bs=8 batching is valid, perhaps ~1–1.5 h.
- Arm T: thinking length is unknown; at ~2,500 tokens, ≈ **31 GPU-h**, because sampling forces bs=1. Two A30 shards → ~15 h wall. **This is the dominant cost and the main decision the pilot informs.** Options:
  - (a) accept the cost;
  - (b) a per-row-seeded sampler that allows batched sampling;
  - (c) install the fused DeltaNet kernels: a new env lock and a numerics change;
  - (d) vLLM.

---

## 9. Remaining risks and blockers

1. **GPU path unexercised:** NF4 load via explicit `device_map={"": "cuda:0"}`, bitsandbytes kernels, CUDA memory accounting, `hardware()` on a GPU. It follows Resume AI's verified procedure except for the explicit device map, which Resume AI's `"auto"` resolved to anyway.
2. **Batch invariance in bf16/NF4 on GPU** is unknown. The CPU fp32 result does not transfer. Measured by pilot step 3.
3. **Arm T throughput:** sampling at bs=1 with pure-PyTorch DeltaNet kernels. See §8.
4. **Real-output parse rates** are unknown. Prompt fixes would bump `prompt_version`, which makes a new suite version.
5. **Shared, mutable dependencies:** Resume AI's venv and model directory belong to another active session.
   - Drift makes the backend refuse to start, which blocks rather than corrupts.
   - Model files are writable by the same Unix user, so step 0's full hash is the guard.
6. **Timeout granularity:** the clock is shared by a batch and cannot interrupt one long prefill. A SIGKILL after the grace period loses the in-flight batch, which a resume regenerates.
7. **Adapters** (QLoRA) are deliberately refused in B3. Supporting them needs a PEFT path and an adapter integrity manifest.
8. **Uncommitted:** B3 is in the working tree only. Turing has two WIP snapshots, `code-b3-wip` and `code-b3-wip-85703df5fb888a46`. `~/scratch/ultron/code` (B1) is untouched. Commit + redeploy before the pilot, so the pilot's `DEPLOYED_COMMIT` is a real commit.

## 10. Commands

```bash
# all CPU tests (B1 + B2 + B3)
ULTRON_SUITE_DIR=$PWD/data/items/ultron-bench-1.0-b1 python3 -B -m unittest discover -s tests -t .
# Turing, CPU only: real-library integration; pilot control-flow dry run
sbatch --export=ALL,ULTRON_CODE=$U/code slurm/b3_cpu_integration.sbatch
sbatch --export=ALL,ULTRON_CODE=$U/code slurm/pilot_dryrun_cpu.sbatch
# GPU pilot: validation only (creates no job). Submitting requires approval.
sbatch --test-only --export=ALL,ULTRON_CODE=$U/code slurm/pilot_gpu.sbatch
```
