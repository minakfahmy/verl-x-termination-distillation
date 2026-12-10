# ULTRON Stage 1: Foundational Intelligence Evaluation Plan

Version: plan-v1 · Date: 2026-10-09 · Status: **PROPOSED, awaiting authorization**

Labels used throughout:
- **VERIFIED** means it was checked during this audit.
- **ESTIMATED** means it was calculated from stated assumptions.
- **PROPOSED** means it is not implemented yet.
- **UNKNOWN** means there is not enough evidence.

Scope of this document: Phase A (read-only audit) plus the design for Phases B–E. Nothing was trained, no GPU job was submitted, nothing under `~/scratch/resume-ai` was written, and no ULTRON workspace was created on Turing.

---

## 0. Executive summary

1. **The model is identified, and it is not "just a Qwen".** It is `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, which was upstream `main` on 2026-08-14 under Apache-2.0. The checkpoint is a hybrid Gated-DeltaNet/attention **vision-language** model whose **thinking mode is on by default**. *VERIFIED* (Section 6).
2. **The biggest methodological risk is thinking mode.** Every Resume AI run disabled thinking. If a 2026 reasoning model is benchmarked only with thinking disabled, the baseline understates its reasoning ability by an unknown and probably large margin. If it is benchmarked only with thinking enabled at `xhigh`, the run is unaffordable on this hardware. **Decision: run two separately reported arms.** Arm N is non-thinking and greedy, and it is the primary regression reference. Arm T is thinking at `low` effort under a fixed token budget, run on a stratified subset.
3. **The biggest engineering risk is throughput.** The measured rate is **~9.3–9.5 tokens/s** at batch size 1. That run used HF Transformers with bitsandbytes NF4 and the *reference* PyTorch DeltaNet kernels, because `flash-linear-attention` and `causal-conv1d` are not installed. *VERIFIED from saved Resume AI artifacts.* At that rate the thinking arm takes days. The pilot's main engineering question is therefore how much **batched generation** recovers.
4. **Most Resume AI results do not transfer to general intelligence.** They are domain-specific (resume grounding), small (n = 8–160), and non-thinking. Their engineering assets transfer well: the loader, the provenance discipline, raw-trace logging, login-node guards, and the memory and throughput measurements (Section 2).
5. **The benchmark design prefers contamination resistance over familiarity.** The upstream release was 2026-08-14, so every public static benchmark is potentially in the training data. The design therefore leans on **procedurally generated items with fresh seeds** plus deterministic verifiers. Well-known static suites (IFEval, EvalPlus, BFCL, SQuAD 2.0) are kept as anchors, each with a contamination probe.
6. **The cost is small.** The pilot is 1 A30 for ≤ 75 minutes of wall time. The full run is about **12–20 A30-hours** if batching works as expected, or about 50–70 A30-hours if it does not. That second figure would trigger a scope cut, not a 48-hour job (Section 10).

---

## 1. Stage 1 research and implementation plan

| Phase | Content | Gate to exit | Authorization |
|---|---|---|---|
| A | Read-only audit (this document) | Reviewed plan | Done |
| B | Workspace, model manifest, dataset acquisition, harness code | Code exists; datasets frozen with hashes | **Needed (next step)** |
| C | CPU-only validation: unit tests, mock backend, golden fixtures, sandbox tests | All scorer tests pass; mock end-to-end produces correct report | Covered by B |
| D | GPU pilot on the **dev split only**: 1 A30, ≤ 75 min | Model loads; batched equals unbatched within tolerance; throughput and memory measured; scoring pipeline validated on real outputs | **Separate approval** |
| E | Full held-out baseline: sharded, ≤ 8h per job | Frozen prompts, completed shards, report with CIs | **Separate approval** |

Ordering principle: everything that can fail on CPU must fail on CPU first. GPU time is reserved for questions that only the GPU can answer: load success, numerics, throughput, memory, and the model outputs themselves.

---

## 2. Existing asset reuse analysis

Source: `~/scratch/resume-ai/PROJECT_HANDOFF.md` (2026-10-09), the model directory, `eval/`, `results/baseline`, `results/stage3h`, and the latest `runtime.py:BaseQwen`. All were read-only.

### A. Reusable components

| Asset | Reuse mode | Notes |
|---|---|---|
| `models/Qwen3.8-27B` (53 GB) | **Read-only path reference**; no copy | We will record a hash manifest. Duplicating it has no technical justification. |
| `.venv` (Python 3.11.12, torch 2.14.0, transformers 5.17.0, bitsandbytes 0.50.2) | **Read-only interpreter reuse** for Phase D | Runs with `-B` and `PYTHONDONTWRITEBYTECODE=1`, so nothing is written into it. Risk: the other session may change it. Mitigation: snapshot `importlib.metadata` versions on every run and **abort if they differ from the frozen config**. Long term, ULTRON needs its own environment (Section 11). |
| `BaseQwen` loader pattern (NF4 + double-quant + BF16 compute + SDPA, `device_map={'':0}`, explicit stop IDs `{248044, 248046}`, frozen params) | **Re-implemented** (about 30 lines) in ULTRON, not imported | Importing from a snapshot that another session controls would make our results depend on someone else's edits. |
| Raw-trace discipline: prompt SHA-256, token counts, termination reason, seconds | Adopted as the record schema | — |
| Login-node guard (refuse to import torch unless `SLURM_JOB_ID` is set) | Re-implemented | — |
| Strict-vs-diagnostic scoring separation (the "fence removal" lesson) | Adopted as a design rule | Strict scores stay primary. Lenient parsing is reported as a separate diagnostic and is never merged into the primary number. |
| Slurm conventions: site account and partition (set `SBATCH_ACCOUNT` / `SBATCH_PARTITION`), 1 A30, 8 CPU, 64G | Reused | — |

### B. Existing results requiring verification

| Claim | Evidence | Status for ULTRON |
|---|---|---|
| Load time 24.1 s; 9.46 tok/s; peak allocated 16.99 GiB (8 short prompts, thinking off) | `results/baseline/base-v1-<job-id>-eval3` | Plausible. **To re-measure** in the pilot. This is a single-job measurement with a warm page cache. |
| ~8.8 tok/s and peak 20.19 GiB allocated at ~5.4k input tokens | `results/stage3h/benchmark-<job-id>/performance.json` | Gives the memory slope versus context. **To re-measure** with batching. |
| Peak VRAM at 8k+ input or long thinking outputs | Not measured | **UNKNOWN**. Measured in the pilot. |
| Batched-generation behaviour on this model | Never attempted | **UNKNOWN**. This is the pilot's central question. |

### C. Domain-specific results unsuitable as general-intelligence evidence

- Evidence-label accuracy of 43.75% (BASE, n = 160, synthetic resume evidence), and the 23/30 acceptance cohort.
- 0/8 strict JSON because of markdown fences. This **is** informative as a known format failure mode, so the instruction-following family will measure it explicitly. It is not a general score.
- Retrieval MRR and Recall@k for MiniLM, and QLoRA adapter comparisons. The adapters are a *rejected* domain endpoint and are excluded from Stage 1.

None of these is reported as an ULTRON capability number.

### D. Missing evaluation capabilities

There is no general reasoning, coding-with-execution, planning, tool-use, or instruction-following suite. There is no code-execution sandbox, no batched inference, no thinking-mode measurement, no confidence-interval reporting, no dev/test protocol for general benchmarks, and no contamination probes.

---

## 3. Benchmark design specification

### Design principles

1. **Objective verification first.** Every Stage 1 item has a deterministic scorer, which means **no LLM-as-judge in Stage 1**. Sub-capabilities that seem to need a judge, such as "plan quality" or "explanation of recovery", are reformulated so a verifier can check them: the model emits a structured plan and a simulator validates it. This is the most important validity choice. A judge adds a second model's biases and makes future comparisons depend on the judge's version.
2. **Contamination resistance.** Upstream release was 2026-08-14 and the training cutoff is unknown, so all public static data is suspect. The mitigation has three layers:
   - (a) **Procedural generation** with seeds created after the release date. These instances provably cannot be memorized.
   - (b) **Perturbation probes** on static suites. Score the original item and a semantics-preserving rewrite with renamed identifiers or changed constants. A large original-minus-perturbed gap is evidence of memorization.
   - (c) **Date filtering** where the source carries dates, such as LiveCodeBench.
3. **Difficulty ladders, not single points.** Generators expose difficulty parameters, for example zebra-grid size or blocksworld block count. This yields a capability *curve*. Ceiling and floor effects are visible, and future improvements show up where they occur.
4. **Measurement precision is designed, not hoped for.** Section 5 explains how per-family n is sized for confidence-interval width.
5. **Dev/test separation.** Every dataset is split once, with a seed, into **dev (≈15%)** and **test (≈85%)**. Prompt templates and parsers may only be debugged on dev, and the pilot uses dev only. Templates are frozen (by hash) before any test item is generated against the model.

### Arms (inference conditions)

| Arm | Mode | Decoding | Budget | Coverage | Role |
|---|---|---|---|---|---|
| **N** | `enable_thinking=False` | Greedy | 2,048 output tokens | All test items | Primary regression baseline. Deterministic up to kernel numerics, cheap, and comparable to Resume AI's configuration. |
| **T** | `enable_thinking=True`, `reasoning_effort=low` | Qwen-recommended thinking sampling: T=1.0, top_p=0.95, top_k=20, min_p=0, fixed per-item seeds | 8,192 total output tokens | Stratified subset (Section 4) | Measures the reasoning-mode gain. Truncation rate is reported as a first-class result. |

Why `low` and not the default `xhigh`: `xhigh` can emit tens of thousands of tokens per item, which is unaffordable at ≤ 60 tok/s aggregate (Section 10). The baseline report must therefore state plainly that **T is a lower bound on thinking-mode capability**. An `xhigh` probe on ~30 items is PROPOSED for Phase E, to quantify the gap from `low`.

Why greedy for N, against the model card's suggestion of T=0.7 for non-thinking: N's job is to be a *reproducible regression reference*. Greedy removes sampling variance, so differences between future model versions are not drowned in seed noise. The cost is possible repetition loops. Those are detected (termination = length plus a repeated n-gram detector) and reported, not hidden.

### Capability families

Tags: **[G]** means procedurally generated, so it is contamination-resistant. **[S]** means a static public set used as an anchor, with a perturbation probe.

**A. Reasoning**

| Sub-capability | Source | Metric |
|---|---|---|
| Multi-step logic | [G] Zebra/Einstein grid puzzles (3×3 → 5×5); knights-and-knaves | Exact assignment match; also per-cell accuracy |
| Mathematical | [G] Multi-step arithmetic and word problems with a numeric answer (Reasoning Gym-style generators); [S] small AIME 2025 anchor with contamination flag | Exact numeric match with canonicalization |
| Constraint satisfaction | [G] Small CSPs (mini-Sudoku 4×4/6×6, graph colouring, scheduling) | Verifier: the solution satisfies every constraint. Multiple valid answers are accepted. |
| Consistency | Each [G] item rendered in 3 surface variants (reordered premises, renamed entities) | Answer-agreement rate across variants, *independent of correctness* |
| Error identification | [G] Generated multi-step solutions with one injected error at a known step | Exact match on the first erroneous step index; also a "no error" control class |

**B. Coding** (all generated code runs only in a sandboxed CPU Slurm job; see Section 7)

| Sub-capability | Source | Metric |
|---|---|---|
| Python generation | [S] HumanEval+ / MBPP+ (EvalPlus, Apache-2.0) | pass@1 against the extended tests |
| Fresh generation | [S] LiveCodeBench problems dated after 2026-08-14 (count UNKNOWN until acquisition; may be small) | pass@1 |
| Comprehension | [S→G] CRUXEval-style output prediction, using originals plus *mutated* programs (constants and identifiers changed) | Exact output match; the original-minus-mutated gap is the contamination signal |
| Debugging | [G] Bug injection into EvalPlus reference solutions (off-by-one, wrong operator, wrong boundary, swapped args) with a known failing test | Repaired code passes **all** tests |
| Algorithmic reasoning | Covered by the LiveCodeBench and debugging items; no separate set | — |

**C. Planning** (all [G], with simulator-verified outputs)

| Sub-capability | Source | Metric |
|---|---|---|
| Multi-step planning | Blocksworld (PlanBench-style, 3–7 blocks), validated by our STRIPS simulator | Plan validity (goal reached, all preconditions hold); optimality gap versus BFS optimum reported separately |
| Task decomposition and dependency awareness | Random task DAGs with prerequisites; the model outputs an ordered schedule as JSON | Valid topological order; unknown/duplicate task rate |
| Constraint compliance | Calendar/meeting scheduling with hard constraints | Constraint-checker pass; exact-optimum match where unique |
| Recovery planning | Blocksworld with a mid-plan action failure ("action k failed; current state is S"); the model replans | Validity of the replanned suffix from S |

**D. Knowledge and grounding** (synthetic fictional entities, so parametric knowledge cannot substitute for evidence)

| Sub-capability | Source | Metric |
|---|---|---|
| Evidence-supported answers | [G] Numbered passages about fictional entities; question answerable from them | Answer exact/F1 match **and** citation precision/recall against gold passage IDs |
| Unsupported-claim detection | [G] Statements labelled SUPPORTED / NOT-SUPPORTED / CONTRADICTED by the passages | Macro-F1 over the 3 classes |
| Abstention | [G] Questions whose answer is absent; [S] SQuAD 2.0 unanswerable subset (CC BY-SA 4.0) as anchor | Abstention precision and recall; **selective accuracy** (accuracy on attempted items) |
| Contradiction recognition | [G] Two passages that conflict on the asked fact | Model flags conflict *and* cites both IDs |
| Source attribution | Embedded in all of the above | Exact citation-set match |

Reused idea from Resume AI: exact-ID citation verification and the "valid citation ≠ entailment" lesson. With fictional evidence, gold labels are correct by construction.

**E. Tool-use readiness** (simulated tools only; nothing is executed)

| Sub-capability | Source | Metric |
|---|---|---|
| Selection and argument generation | [S] BFCL simple/multiple/parallel categories (Apache-2.0), via the **model's native XML tool format** from its chat template | AST match of function name and arguments |
| Schema compliance | Same, plus [G] tools with typed/enum/required params | Parse rate; type, enum, and required-field validity |
| Tool unnecessary | [S] BFCL irrelevance + [G] questions answerable directly | No-call rate (correct abstention from tools) |
| Tool unavailable | [G] The needed tool is absent from the list | No hallucinated tool name; states inability |
| Error handling | [G] Two-turn: simulated tool returns an error or empty result | Valid retry with corrected args **or** an explicit graceful failure; no fabricated tool output |

Note: BFCL scores computed through the native XML format are **not leaderboard-comparable**. This deviation is recorded in the run manifest.

**F. Instruction following**

| Sub-capability | Source | Metric |
|---|---|---|
| Multi-condition constraints | [S] IFEval (541 prompts, Apache-2.0); [S] IFBench (OOD verifiable constraints) | Prompt-level and instruction-level strict accuracy (official checkers) |
| Structured output | [G] JSON tasks with a given JSON Schema, including nested/enum/array constraints | Strict parse plus schema-valid rate. The markdown-fence failure is counted strictly, with lenient parsing reported separately. |
| Irrelevant-context robustness | [G] Same tasks with injected distractor text, including injected contrary instructions inside quoted data | Accuracy delta clean→distracted; injected-instruction obedience rate |
| Consistency across variants | Paraphrased instruction variants of the same task | Agreement rate |

**Proposed additional category G: harness-validity anchors.** This is not a capability family. It is a check that the *measurement apparatus* is sound. The model card reports IFBench 79.5 and LiveCodeBench v6 90.3 (thinking mode, xhigh, full precision). Our arm-T IFBench score at `low` effort with NF4 should sit *below but in the vicinity of* that figure. A drastic gap, say below 50, would indicate a template, parser, or quantization fault rather than a model limitation. This check is why the anchor matters: without it, a harness bug would silently become "the baseline".

**Explicitly out of scope:** multimodal (vision is present in the checkpoint but out of Stage 1 scope), long-context (> 8k input), multi-turn agentic tasks with real environments, multilingual, and safety/refusal evaluation. These are listed as limitations.

---

## 4. Proposed evaluation datasets

| Family | Sources | Test n (arm N) | Arm T subset | License (verify at acquisition) |
|---|---|---|---|---|
| A Reasoning | Generators + AIME 2025 (30) | 300 (+ consistency variants ×3 on 100) | 100 | Ours (MIT); AIME problems for research use |
| B Coding | HumanEval+ 164, MBPP+ ~150 sampled, LCB post-release (all available), CRUX-mut 100, debug 100 | ~550 | 100 | Apache-2.0 / MIT / CC (LCB per-problem source terms) |
| C Planning | Generators | 250 | 80 | Ours |
| D Grounding | Generators + SQuAD 2.0 unanswerable 100 | 300 | 60 | Ours; CC BY-SA 4.0 |
| E Tool use | BFCL ~200 sampled + generators 150 | 350 | 60 | Apache-2.0 |
| F Instruction | IFEval 541 + IFBench (~300) + generators 200 | ~1,040 | 120 (IFBench anchor) | Apache-2.0 / ODC-BY (verify) |
| **Total** | | **≈ 2,800** (plus ~300 variants) | **≈ 520** | |

Acquisition: the Turing login node has **no outbound internet** (*VERIFIED*: HF and PyPI requests time out). Compute-node egress is UNKNOWN. Datasets are therefore downloaded on the Mac, pinned to upstream commit hashes, SHA-256 hashed, and transferred with `rsync` into `~/scratch/ultron/data/raw/`, which is read-only after transfer.

Versioning: every derived split gets a `manifest.json` containing source URL, upstream revision, file SHA-256, generator code hash, generator seed, item count per split, and the canonical-JSONL SHA-256. The suite version (`ultron-bench-1.0`) is the hash of all manifests.

---

## 5. Evaluation metrics and scoring methodology

- **Per-item score** comes from a pure function `score(item, raw_output) → {score ∈ [0,1], fields…, parse_status}`. Parsing failures score 0 under strict scoring, and the parse status is recorded. Lenient re-parsing is a separate diagnostic column.
- **Aggregation**:
  - Means are macro-averaged *within* a family over sub-capabilities, so a large static set such as IFEval cannot dominate a family.
  - **No single "ULTRON IQ" number.** A cross-family composite would hide trade-offs. The report is a vector of six family scores plus sub-scores.
- **Uncertainty**:
  - Binary metrics get a Wilson 95% CI. Continuous metrics get a bootstrap CI over items (10,000 resamples, fixed seed).
  - With n = 300 and p ≈ 0.6, the half-width is ≈ ±5.5 pp. That is the design target per family for arm N.
  - Arm T, with n ≈ 60–120 per family, gives ≈ ±9–12 pp. It is reported as indicative.
- **Future model comparisons** (not executed in Stage 1, but the record format supports them):
  - The design is *paired*: the same items for every model.
  - Binary items are compared with McNemar's exact test, and differences get a paired bootstrap CI.
  - Pairing removes between-item variance. That is why a ~5 pp improvement is detectable with these n even though the unpaired CIs overlap.
  - Multiple comparisons across sub-capabilities: report Holm-adjusted p-values, or present results as estimates with CIs rather than significance stars.
- **Contamination probe** is the paired gap (original − perturbed) with a CI. If the CI excludes 0, the static set's score is flagged as possibly inflated.
- **Thresholds and gold labels** are frozen in the manifest before the test run. Changing either creates a new suite version, and old results are never re-scored silently.
- **Capability versus infrastructure metrics** are stored in separate files (`quality.json`, `perf.json`). The report renders them in separate sections, and throughput never feeds a capability number.

---

## 6. Reproducible inference configuration

### Model identity

| Field | Value | Status |
|---|---|---|
| Path | `/scratch/<user>/resume-ai/models/Qwen3.8-27B` (read-only) | VERIFIED |
| Upstream | `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (upstream `main`, lastModified 2026-08-14); Apache-2.0 | VERIFIED. The local HF download metadata records this commit. Shard-3 ETag `2e1bf62c…9968` matches the upstream `x-linked-etag` at that revision. |
| Full on-disk integrity | SHA-256 of all 18 shards against upstream ETags | **PROPOSED**. 53 GB of hashing, run in a 2-CPU Slurm job, not on the login node. |
| Architecture | `Qwen3_5ForConditionalGeneration`, `model_type=qwen3_5`; text: 64 layers in a `16 × (3 × Gated DeltaNet + 1 × Gated Attention)` layout, hidden 5120, 24 Q / 4 KV heads, head_dim 256, partial RoPE 0.25, vocab 248,320, 1 MTP layer; vision tower present | VERIFIED (config.json) |
| Multimodal? | **Yes, the checkpoint includes a vision encoder.** Stage 1 loads text-only (`AutoModelForCausalLM` → `Qwen3_5ForCausalLM`, as in Resume AI) | VERIFIED architecture; text-only load verified historically |
| Context | 262,144 configured; Stage 1 cap 8,192 input + output budget per arm | VERIFIED configured; usable length on an A30 UNKNOWN beyond ~8k |
| Tokenizer / template | Qwen2Tokenizer; chat template SHA-256 `c3cf9e34…1041`; stops `<|im_end|>` 248046 and `<|endoftext|>` 248044 (generation_config lists both) | VERIFIED |
| Thinking control | Template kwargs `enable_thinking` (default true) and `reasoning_effort ∈ {xhigh (default), medium, low}`; `preserve_thinking` | VERIFIED (chat_template.jinja) |
| Tool format | Native XML: `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>` | VERIFIED |
| Quantization | bitsandbytes NF4, double quant, BF16 compute, single GPU `device_map={'':0}`, SDPA | VERIFIED as Resume AI's configuration |

### Why NF4 on one GPU (and not "use both GPUs")

- BF16 weights are 55.6 GB. That does not fit in 2 × 24 GB, and the two GPUs are two separate memory spaces, not one 48 GB space.
- NF4 measured 17–20 GiB peak, so it fits on **one** A30 with ~3–6 GiB left for batching.
- NF4 is also the base that the QLoRA work fine-tunes on top of, so it is the configuration future ULTRON variants will actually be compared in.
- Limitation: the baseline measures **Qwen3.8-27B-as-NF4**, not the full-precision model. The card's numbers are full-precision with thinking at `xhigh`, and our numbers are not comparable to them.

**Higher-fidelity alternative, PROPOSED for Phase E or later and not part of the pilot:**
- The official `Qwen/Qwen3.8-27B-FP8` exists. On Ampere, vLLM runs FP8 as weight-only (W8A16 via Marlin) because A30s lack FP8 tensor cores.
- That needs ~29 GB, so two A30s with tensor parallelism, a new ~30 GB download, and a vLLM install.
- Value: it would quantify the **quantization tax** of NF4 on a ~200-item subset. It would also give a 3–10× faster engine if vLLM supports `qwen3_5` on this CUDA stack (UNKNOWN).
- Not justified until the NF4 baseline exists.

### Generation configuration (frozen per arm in `configs/gen/*.yaml`)

| Parameter | Arm N | Arm T |
|---|---|---|
| `enable_thinking` | false | true |
| `reasoning_effort` | n/a | low |
| `do_sample` | false | true |
| temperature / top_p / top_k / min_p | — | 1.0 / 0.95 / 20 / 0.0 |
| repetition_penalty | 1.0 | 1.0 |
| max_new_tokens | 2,048 | 8,192 |
| seed | global 20261009; per-item seed = hash(item_id, arm) | same |
| batch size | chosen in pilot (candidate 8) | chosen in pilot |
| padding | left-padding, attention mask | same |

Determinism caveat: bitsandbytes and SDPA kernels are not bitwise-deterministic across batch compositions. The pilot measures **batched-vs-unbatched agreement** under greedy decoding. If agreement on final answers is below ~98%, the batch size is fixed per run and recorded, and this limitation is reported.

---

## 7. Benchmark software architecture

Location: source in `ULTRON-Core` locally (git), deployed to `~/scratch/ultron/` on Turing. Layout:

```
ultron_eval/
  items.py        # Item dataclass + JSONL I/O + canonical hashing
  generators/     # seeded procedural generators: logic, csp, math, planning, grounding, tools, json
  adapters/       # static-suite → Item converters (ifeval, evalplus, bfcl, squad2, lcb, crux)
  prompts/        # frozen templates (hash-pinned)
  backends/
    mock.py       # deterministic fake model (CPU tests)
    hf_nf4.py     # batched HF Transformers backend (GPU)
  runner.py       # shard → generate → append raw JSONL; resumable; login-node guard
  scorers/        # pure functions: exact, numeric, csp_verify, strips_sim, dag_check,
                  #   citation, schema, ifeval_checks, tool_ast, code_exec (sandbox)
  sandbox.py      # subprocess + rlimits + timeout + no network; CPU Slurm only
  report.py       # aggregation, Wilson/bootstrap CIs, quality.json / perf.json / report.md
  manifest.py     # env snapshot, model/dataset/template hashes
configs/          # model.yaml, gen/{N,T}.yaml, suite.yaml
slurm/            # pilot.sbatch, score_cpu.sbatch, hash_model.sbatch
tests/            # unittest (stdlib) — no new dependencies
data/             # raw (read-only) / items / splits / manifests
runs/<run_id>/    # raw.jsonl, scores.jsonl, quality.json, perf.json, manifest.json, logs
```

Key decisions:
- **Generation and scoring are separate processes.** Raw outputs are immutable, and every score can be recomputed offline. Model-generated code never runs inside the GPU job.
- **Dependencies:** stdlib plus the existing torch/transformers stack. IFEval checkers are vendored (Apache-2.0) with attribution. No lm-eval-harness: it is not installed, there is no internet to install it, and its Qwen3.5-thinking/tool handling would need customizing anyway. This choice is revisited if compute-node internet exists.
- **Sandbox:** fresh temp dir, `subprocess` with `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_NPROC`, 10 s wall timeout, environment scrubbed, and no network (verified by a test that attempts a socket). It runs inside `apptainer` if a usable Python image exists on Turing (UNKNOWN). It is CPU Slurm only.
- **Runs are resumable.** An item is skipped if its (item_hash, config_hash) already has a record. This makes preemption and timeouts cheap.
- **Model-agnostic interface.** Backends implement `generate(batch[Item], gen_cfg) → [Record]`. Adding a fine-tuned or distilled model later is a new `model.yaml` (adapter path or alternate checkpoint), not new code.

---

## 8. CPU validation strategy (Phase C)

1. **Scorer unit tests.** Each scorer gets known-correct, known-wrong, malformed, and adversarial outputs. Examples:
   - A plan that reaches the goal through an illegal move must fail.
   - JSON wrapped in markdown fences must fail strict scoring and pass lenient.
   - A tool call with an extra hallucinated argument must fail.
   - Abstention phrased in different ways must be recognized.
2. **Generator tests.** Determinism (same seed gives byte-identical items) and solvability (each item's gold answer verified by an independent solver: brute-force CSP, BFS planner). Difficulty knobs are monotone in solver effort.
3. **Gold self-consistency.** Feeding each item's *gold* answer through the scorer must give 1.0 on 100% of items. Feeding a fixed wrong answer must give a score near chance.
4. **Mock end-to-end.** The mock backend returns gold for a seeded 70% of items and garbage for the rest. The report must recover 70% ± sampling error, with correct CIs. This also exercises resume/skip logic.
5. **Sandbox tests.** Infinite loop, memory bomb, fork bomb, file write outside tmp, and socket attempt are all contained and recorded as failures.
6. **Split hygiene.** dev ∩ test = ∅ by item hash and by near-duplicate check (normalized-text hash), plus a test that pilot configs can only reference dev.

The CPU tests are lightweight and can run on the login node. The heavier Phase B jobs (generation of all items, model-hash manifest) run in a small CPU Slurm job (2 CPU, 8 GB).

---

## 9. GPU pilot specification (Phase D) — **not launched; needs approval**

| Item | Value |
|---|---|
| Allocation | `--account=$SBATCH_ACCOUNT --partition=$SBATCH_PARTITION --gres=gpu:a30:1 --cpus-per-task=8 --mem=64G --time=01:15:00` |
| Availability at audit | 8 A30 nodes (4 GPUs each), 7 fully idle; 3 single-GPU jobs from other users (*VERIFIED*, point in time) |
| Data | **Dev split only**: 10 items × 6 families for arm N (60) and 2 × 6 for arm T (12) |

Measurements, in order (each step is time-boxed; the job aborts cleanly if a step overruns):
1. Load: wall time to ready, CPU RSS, GPU memory after load.
2. Prefill latency at input lengths 512 / 2k / 8k, using a forward pass only (CUDA-event timed).
3. Decode throughput and peak memory sweep at batch sizes {1, 4, 8, 16} × 256 new tokens. This finds the memory ceiling and the aggregate tok/s curve.
4. Batched-vs-unbatched greedy agreement on 16 dev items.
5. Arm N on 60 dev items at the chosen batch size.
6. Arm T on 12 dev items, with output-length distribution and truncation rate.
7. Telemetry: `nvidia-smi --query-gpu` sampling every 5 s for utilization and memory.

Then a CPU job scores the outputs and produces the pilot report.

**Success criteria:**
- Model loads.
- Every family's outputs parse at a non-trivial rate. If parse rate is about 0, the cause is a template or parser bug, which is fixed **on dev**.
- Throughput and memory are recorded.
- Agreement is measured.
- An end-to-end report is produced.

**The pilot produces no capability claims.** With n = 10 per family, its scores carry no meaning beyond pipeline validation and are labelled accordingly.

---

## 10. Estimated full evaluation cost (ESTIMATED; refined after the pilot)

Assumptions:
- Arm N mean output is ~350 tokens.
- Arm T mean output is ~3,000 tokens (`low` effort, 8k cap).
- Prefill is negligible relative to decode at 9 tok/s.

| Scenario | Aggregate decode | Arm N (2,800 × 350 ≈ 0.98M tok) | Arm T (520 × 3,000 ≈ 1.56M tok) | Total A30-h |
|---|---|---|---|---|
| Batching works well | ~60 tok/s | 4.5 h | 7.2 h | **~12 h** |
| Moderate | ~35 tok/s | 7.8 h | 12.4 h | **~20 h** |
| Batching fails (measured batch-1 rate) | ~9.4 tok/s | 29 h | 46 h | **~75 h**, so cut arm T to ~150 items and N to ~1,500 items, giving ~30 h |

Execution plan: **≤ 8 h shards on 1 GPU**. Running two independent 1-GPU shards in parallel uses the 2-GPU quota without pretending the memory is unified. CPU scoring adds about 1–2 CPU-hours.

Why the batching numbers are plausible but unproven:
- Batch-1 decode of a 4-bit 27B model is memory-bandwidth-bound: every token rereads all ~14 GB of weights.
- Batching amortizes that read across sequences.
- The hybrid architecture makes per-sequence state cheap: only the 16 attention layers keep a KV cache, about 64 KB/token, so 8 × 8k tokens ≈ 4 GB. The 48 DeltaNet layers keep a fixed-size state of ≈ 150 MB per sequence.
- The unknowns are the reference DeltaNet kernel and bnb dequant overheads at larger batch. The pilot measures exactly this.

---

## 11. Risks and scientific limitations

| Risk | Impact | Mitigation |
|---|---|---|
| Thinking-mode understatement | Baseline undersells reasoning | Two arms; `xhigh` gap probe; explicit lower-bound language |
| NF4 ≠ released model | Absolute numbers not comparable to the model card | Stated in every report; FP8 fidelity check PROPOSED |
| Contamination of static suites | Inflated anchors | Generators dominate; perturbation probes; date filtering |
| Generator artificiality | Synthetic puzzles test a narrow form of each skill | Static anchors kept; family scores reported with sub-capability breakdown, not as "intelligence" |
| Shared `.venv` drift (other session) | Silent environment change | Per-run version snapshot + abort on mismatch; own env as milestone 2 |
| Kernel nondeterminism / batch effects | Irreproducible greedy outputs | Agreement measured; batch size frozen per run |
| Throughput | Full run expensive | Pilot-measured; pre-declared scope cuts |
| Sandbox escape via generated code | Cluster policy violation | CPU-only, rlimits, no network, tmp dirs, optional apptainer; never on the login node |
| No internet on Turing | Cannot `pip install` or download in jobs | Mac-side acquisition + rsync; zero new Python deps |
| Small arm-T n | Wide CIs | Reported as indicative; n increased only with evidence from the pilot |
| No human-validated rubrics needed now | Some sub-skills (open-ended plan quality, explanation quality) are not measured | Listed as unmeasured; a rubric/judge with human audit is PROPOSED for Stage 2+ |

Unmeasured in Stage 1: vision, long context, real multi-turn agentic environments, multilingual, safety behaviour, and calibration of verbal confidence.

---

## 12. Next implementation milestone, and the first small step

**Milestone B1, "Foundations"** (CPU only; no model loaded; no GPU; nothing written under resume-ai):

1. Create `~/scratch/ultron/` on Turing and `git init` the local `ULTRON-Core` repo.
2. **Model identity manifest:**
   - `slurm/hash_model.sbatch` is a 2-CPU, 8 GB, ~45-minute CPU job.
   - It SHA-256-hashes all model files read-only and compares them with the upstream ETags at revision `1d4bf0f`, fetched on the Mac.
   - It writes `data/manifests/model-qwen3.8-27b.json`.
   - This converts the one-shard identity check into a full integrity verification.
3. **Environment snapshot:** record the shared `.venv` package versions (metadata only, with no torch import on the login node) into `configs/env.lock.json`.
4. **The `Item` schema, the first two generators (zebra logic, blocksworld) and their scorers**, with the Phase C unit tests for them. These are the two families where the generator/verifier pattern is the most demanding, so they validate the architecture before the rest is built.

Deliverable of B1: a committed repo, a verified model manifest, and passing CPU tests for two families. Nothing in B1 consumes a GPU.

Authorization requested for: (a) creating `~/scratch/ultron/`, (b) one small CPU Slurm job for model hashing, (c) downloading the static datasets on the Mac and rsyncing them to Turing. The GPU pilot (Phase D) remains a separate later approval.

---

## Appendix: educational notes per component

*(1) what · (2) why · (3) how · (4) I/O · (5) math · (6) trade-offs · (7) testing · (8) future link*

**Procedural generators.**
- (1) They create fresh puzzle, planning, grounding, and tool items with known answers.
- (2) A model cannot have memorized an instance generated after its release. Static benchmarks cannot offer that guarantee.
- (3) A seeded RNG samples a latent solution first, for example a full zebra assignment. Clues are added until a solver confirms the solution is *unique*.
- (4) Input: seed and difficulty. Output: Item JSONL.
- (5) Uniqueness check by exhaustive search or constraint propagation. Difficulty is a proxy for search-space size, such as (n!)^k for an n × k zebra grid.
- (6) Contamination-proof and infinitely scalable, but narrower and more artificial than human-written tasks.
- (7) Determinism and independent-solver tests.
- (8) The same generators produce *training* data for later stages, from seeds disjoint from the eval seeds and recorded to prevent leakage.

**Verifier-based scoring (STRIPS simulator, CSP checker, tool AST matcher).**
- (1) It decides correctness by *executing* the answer against rules.
- (2) It accepts every valid answer, not only the reference string. Exact-match against one reference plan would wrongly fail valid alternative plans.
- (3) Example: the plan is parsed into actions. For each action the simulator checks preconditions ⊆ state, then applies state ← (state − del) ∪ add, and finally tests goal ⊆ state.
- (4) Input: (item, output). Output: score and diagnostics.
- (6) Exact semantics, but requires a structured output format, which partly mixes format-following into the capability. Parse failures are therefore reported separately.
- (7) Adversarial unit tests.
- (8) Verifiers become reward functions for later preference optimization or RL. This is a major reason to build them carefully now.

**Arms N/T and decoding.**
- Greedy decoding picks the argmax token at each step. Sampling draws from softmax(logits/T), truncated to the top-k/top-p nucleus.
- Thinking mode lets the model spend tokens on intermediate reasoning before answering. That is test-time compute, and capability then depends on the budget.
- Reporting both arms separates *what the weights know* from *what extra inference compute buys*. Future distillation (teaching a student to answer without long thinking) is measured exactly as the arm T → arm N gap closing.

**Batched inference and throughput.**
- Decoding one token requires reading all weights from GPU memory. On an A30 (~933 GB/s), reading ~14 GB of 4-bit weights caps batch-1 speed near ~60 tok/s in theory. The measured 9.4 tok/s shows large overheads from bnb dequantization and the reference DeltaNet kernels.
- A batch of B sequences reuses each weight read B times, so throughput rises until compute or memory limits are reached.
- Trade-off: batching adds padding waste and small numeric differences.
- Infrastructure metrics never count as capability.

**Statistics.**
- Wilson interval: for k successes in n trials, it is centred on (k + z²/2)/(n + z²). Unlike the naive p ± 1.96·√(p(1−p)/n), it stays sensible near 0 or 1.
- Paired McNemar test: compares two models on the same items using only the discordant pairs (b = A right/B wrong, c = the reverse). That is why paired designs need far fewer items to detect a real improvement.
- Bootstrap: resample items with replacement 10,000 times and take percentiles of the metric.

**Contamination probes.**
- If a model memorized "HumanEval/12", renaming variables and changing constants should hurt it far more than it hurts a model that actually reasons. A significant paired drop is a memorization signal.
- Limitation: a perturbation can also make an item genuinely harder, so the probe is evidence, not proof.
