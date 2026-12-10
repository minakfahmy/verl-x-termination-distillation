# ULTRON / VERL-X: When Should a Reasoning Model Stop?

**Self-training, teacher distillation and termination training for code-reasoning language models, from 0.6B to 27B parameters.**
WPI CS/DS 541 Deep Learning, Fall 2026 (Prof. Murai) · Team ULTRON

| | |
|---|---|
| **Authors** | **Mohammed Mubashir Uddin Faraz** (team lead, 27B track) · **Mina Fahmy** (4B track) · **Janhavi Gajanan Belnekar** (0.6B and 1.7B tracks) · **Sandhia Maheshwari** (distillation-efficiency track) |
| **Final report** | Submitted to the course (co-authored; not redistributed here). The public 27B reports are in [`mubashir_27b/reports/`](mubashir_27b/reports/) |
| **27B code (public)** | [github.com/machackgo/ULTRON-VERLX](https://github.com/machackgo/ULTRON-VERLX) |
| **Models** | [Model inventory](#8-models) · [Hugging Face collection](https://huggingface.co/collections/MOHDMUBASHIR/ultron-verl-x-termination-aware-distillation) |
| **Artifact index** | [`PUBLICATION_AND_ARTIFACT_INVENTORY.md`](PUBLICATION_AND_ARTIFACT_INVENTORY.md): every code, model, report and record, its location and visibility, and instructor access to private material · [`mubashir_27b/ARTIFACT_CLASSIFICATION.md`](mubashir_27b/ARTIFACT_CLASSIFICATION.md): which 27B research files are public or private, and why |
| **This repository** | Public research release: the complete 27B implementation (Apache-2.0), team documentation, and every member's findings with credit. Teammates' code is **linked** to their own repositories, not copied, until they choose a licence |

## Research team
| | Member | Track | Main contributions | GitHub |
|---|---|---|---|---|
| 🧭 | **Mohammed Mubashir Uddin Faraz**, team lead | 27B | Layer-streamed FP8 teacher scoring, bucketed-KL distillation, deterministic two-GPU QLoRA, sandboxed evaluation, S/D1/D2-pilot adapters | [@machackgo](https://github.com/machackgo) |
| 🔬 | **Mina Fahmy** | 4B | Termination training (revised D2), teacher scoring and stop-candidate probing, the shared MBPP protocol | [@minakfahmy](https://github.com/minakfahmy) |
| 📊 | **Janhavi Gajanan Belnekar** | 0.6B and 1.7B | Small-model T0/S/D1/D2 pipeline, paired-bootstrap statistics, independent re-grading | see [CONTRIBUTORS.md](CONTRIBUTORS.md) |
| ⚡ | **Sandhia Maheshwari** | Distillation efficiency | Data preparation and licence screening, teacher-generated distillation, generation-efficiency study | [@Sandhia21](https://github.com/Sandhia21) |

The research is the work of these four students. Full credit, with each member's original repository, is in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

> **Read this first.** All results are **exploratory**.
> - The registered confirmatory evaluation (K = 2) was **not completed**, so no hypothesis was tested confirmatorily.
> - The tracks use different models, budgets and, in two cases, different benchmarks. Results are compared **within a track only** and are never pooled.
> - Samples are small: 10 tasks at 27B, 50 per MBPP track and 20 in the efficiency pilot. Most differences are not statistically significant.
> - Each number below carries its source and **verification level**.

---

## Contents
1. [Motivation and problem](#1-motivation-and-problem)
2. [Research questions and hypotheses](#2-research-questions-and-hypotheses)
3. [Research architecture](#3-research-architecture)
4. [Training objectives](#4-training-objectives)
5. [The four research tracks](#5-the-four-research-tracks)
6. [Results](#6-results)
7. [Negative findings and limitations](#7-negative-findings-and-limitations)
8. [Models](#8-models)
9. [Reproducibility](#9-reproducibility)
10. [Future directions](#10-future-directions)
11. [Team contributions](#11-team-contributions)
12. [Licensing, permissions and AI assistance](#12-licensing-permissions-and-ai-assistance)

---

## 1. Motivation and problem
Reasoning models write a hidden chain of thought, close it with `</think>`, and then answer. On code tasks they often fail **because of how they stop**:
- **Overthinking:** the model never closes its reasoning, runs out of budget and has to be cut off.
- **Underthinking (premature closure):** the model closes early and commits to a wrong program.

**Motivating measurement (27B, dev data).**
- With a shared 12,288-token budget, `Qwen3.8-27B` reached pass@1 **0.19**.
- 81 of 100 samples ran out of budget inside their reasoning.
- Forcing a close and an answer raised pass@1 to **0.72** (0.78 with a post-hoc answer budget).

The model often had a usable solution but did not stop to write it. This project asks whether the **training signal** can change *when* a student stops, and at what cost to correctness.

## 2. Research questions and hypotheses
| | Question | Status |
|---|---|---|
| **H1** (primary, registered) | Does termination-aware distillation (D2) narrow the closure gap F − U relative to D1, without lowering F or raising premature closure? | **Not tested.** The registered D2 was withdrawn (§5.1) and K = 2 was not completed |
| **H2** (secondary, registered) | Does teacher distillation (D1) add anything over verified self-training (S) on the same rows? | **Not tested confirmatorily.** Exploratory comparisons only |
| **RQ1** | Do S and D1 teach natural stopping? | Explored at 4 scales |
| **RQ2** | Do termination-training variants make models stop on their own? | Explored at 27B, 4B, 1.7B and 0.6B |
| **RQ3** | What does earlier stopping cost in correctness or buy in efficiency? | Explored (4B trade-off; efficiency pilot) |

**Metrics** (counts per track):
- **Natural stop:** the model wrote `</think>` itself.
- **U:** natural stop **and** correct.
- **F:** correct when a forced stop is allowed (a close is appended only if the model has not stopped by the budget).
- **Premature:** natural stop but wrong.
- **Closure gap:** F − U.

More natural stopping is **not** better by itself. The trade-off between U, F and premature stops is the point of the study.

## 3. Research architecture
```mermaid
flowchart TD
    P["Problems<br/>CodeContests (27B) · MBPP (4B/1.7B/0.6B) · CodeSearchNet→MBPP+ (efficiency)"] --> R["Student rollouts"]
    R --> V["Verification<br/>keep only test-passing traces"]
    V --> S["S: self-training<br/>CE on verified traces"]
    V --> TS["Teacher scoring<br/>top-k log-probs + exact p(&lt;/think&gt;) + tail"]
    TS --> D1["D1: distillation<br/>0.75 CE + 0.25 bucketed KL"]
    TS --> D2["D2 variants: termination training<br/>stop-weighted / cut traces"]
    T0["T0: untouched student"] --> E
    S --> E["Evaluation<br/>natural stop · U · F · premature · gap"]
    D1 --> E
    D2 --> E
    E --> ST["Statistics<br/>exact McNemar · paired bootstrap"]
```

| Track | Student | Teacher | Benchmark (n) | Budget | Arms |
|---|---|---|---|---|---|
| **27B** (Mubashir) | `Qwen/Qwen3.8-27B` (4-bit NF4 + LoRA) | `Qwen/Qwen3.8-Flash-Next-FP8`: 125B params, 6B active, 173 GB, streamed layer by layer | 10 CodeContests dev tasks | 10,240 thinking + 4,096 answer tokens | S, D1, D2-pilot (no matched T0) |
| **4B** (Mina) | `Qwen/Qwen3-4B-Thinking-2507` | `Qwen/Qwen3-8B` | 50 MBPP sanitized tasks | 512 + 512 tokens, greedy | T0, S, D1, revised D2 |
| **1.7B / 0.6B** (Janhavi) | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-0.6B` | `Qwen/Qwen3-8B` | the same 50 MBPP tasks (identical file, sha256 `63eff33f…`) | 512 + 512 tokens, greedy | T0, S, D1, verification-only D2 |
| **Efficiency** (Sandhia) | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (non-thinking) | `Qwen/Qwen2.5-Coder-7B-Instruct` | 20 MBPP+ v0.2.0 tasks | 256-token cap, greedy | Baseline vs sequence-level distilled |

## 4. Training objectives
Let $x$ be a problem, $y^\*$ a **verified** student trace (reasoning, `</think>` and a test-passing answer), and $p_\theta$ the student.

**S: verified self-training**

$$\mathcal{L}_S(\theta) = -\frac{1}{|y^\*|}\sum_{t} \log p_\theta\!\left(y^\*_t \mid x, y^\*_{<t}\right)$$

**D1: bucketed distillation.** At each position the teacher distribution $q$ and the student distribution $p_\theta$ are collapsed onto buckets
$B = \{\text{teacher top-}k \text{ tokens}\} \cup \{\texttt{</think>}\} \cup \{\text{tail}\}$. The `</think>` probability is stored **exactly** and the tail holds the remaining mass:

$$\mathcal{L}_{D1}(\theta) = \lambda\,\mathcal{L}_S(\theta) + (1-\lambda)\,\frac{1}{|y^\*|}\sum_t \sum_{b\in B} q_b^{(t)} \log\frac{q_b^{(t)}}{p_{\theta,b}^{(t)}}, \qquad \lambda = 0.75,\ \tau = 1$$

- $k = 64$ at 27B and 4B; $k = 16$ at 1.7B and 0.6B.
- At 27B, λ = 0.75 was chosen by a pre-registered gradient-ratio rule, replacing the registered 0.5 (a disclosed deviation).
- The separate `</think>` bucket keeps the stop signal from being absorbed into the tail.

**Termination-training variants (D2).** None of these is the registered D2.
| Variant | Track | Objective |
|---|---|---|
| D2-pilot | 27B | $\mathcal{L}_{D1}$ with the CE term at `</think>` positions weighted by $w = 4/3$ (traces not shortened) |
| Revised D2 | 4B | $\mathcal{L}_{D1}$ on traces **cut** at a stop chosen from the teacher's top-3 earlier candidates (spaced ≥ 64 tokens apart, no probability floor) |
| Verification-only D2 | 1.7B / 0.6B | $\mathcal{L}_{D1}$ on traces cut at the **earliest line end where a forced answer already passes** the training tests (≥ 64 apart, ≥ 64 in, ≥ 32 before the stop) |

**Sequence-level distillation (efficiency track).** CE on **teacher-generated** responses ($\mathcal{L}_S$ with $y$ = teacher output); no KL term.

## 5. The four research tracks

### 5.1 Mohammed Mubashir Uddin Faraz: 27B track and team lead
Code: [`mubashir_27b/`](mubashir_27b/) (full implementation) · upstream [ULTRON-VERLX](https://github.com/machackgo/ULTRON-VERLX) (Apache-2.0)

**Teacher: layer-streamed scoring of a 173 GB model on one 24 GB A30.**
- One decoder layer at a time is dequantised from block-FP8 to BF16. Every micro-batch passes through it, and it is released before the next layer loads.
- The score store keeps the top-64 ids and log-probs, the exact p(`</think>`), the target log-prob and the tail mass.
- The teacher top-64 holds a median 0.998 of the probability mass.
- **Numerical qualification:**
  - v1 failed (prefix consistency) and v2 failed (a ratio statistic). Both failures are reported.
  - v3 passed: C3 0.02278 and C4 0.02287, both ≤ 0.03563, so teacher noise is ≤ 5% of the distillation signal.

**Student: deterministic two-GPU QLoRA.**
- `Qwen3.8-27B` @`1d4bf0f2`: 64 layers (48 Gated DeltaNet + 16 full attention), NF4 with double quantisation, BF16 compute.
- LoRA r 16, α 32, dropout 0 on all linear layers: **116,727,808 trainable parameters per adapter**.
- AdamW, lr 1e-5 (cosine to 0), 295 updates, micro-batch 1, gradient clip 1.0, seed 0.

**Data.**
- CodeContests training split (CC-BY-4.0); 4,084 problems after contamination screening.
- Family-disjoint splits and a 13-gram leakage screen.
- **295 verified student-generated traces** (1,938,319 tokens). All arms see the same rows in the same order.

**GPU and memory engineering.**
| Problem | Measurement | Solution |
|---|---|---|
| 12,288-token step on one A30 | OOM at 22.24 GiB allocated | Split the model across two A30s: peak **18.80 GiB** reserved (< 22.5 GiB ceiling), 315 tokens/s |
| Silent weight corruption | Direct `cuda:0 ↔ cuda:1` copies corrupted weights intermittently on the cluster's nodes | Host-staged transfers with per-tensor digests. Two-GPU training then reproduced the one-GPU 8k run bit for bit at step 1 |
| Non-deterministic resume | Resumed runs drifted by up to 136% in gradient norm | `torch.use_deterministic_algorithms` + a fixed cuBLAS workspace: resume is **bit-identical** (steps 33–48; 5,648/5,648 state entries), at 1.14× step time |

**Evaluation infrastructure.**
- Apptainer sandbox with no network, no home directory, a seccomp deny-list and rlimits.
- Write-once evaluation manifests, held-out isolation and pre-registered decision rules enforced in code.
- 801 public CPU tests (Stage 1 289, toy demo 11, KD library 501), all passing.

**Key finding: the teacher's stop signal is nearly binary.**
- p(`</think>`) ≥ 0.999 at all 27 natural closes, but a median of 1.6 × 10⁻⁶ at the best earlier candidate.
- **0 of 44** traces met the registered rule, so the registered D2 was **withdrawn before training**.

### 5.2 Mina Fahmy: 4B track
Documentation: [`mina_4b/`](mina_4b/) · code: [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation) (branch `4b-termination-distillation_Mina_Fahmy`)

**Models.**
- Student `Qwen/Qwen3-4B-Thinking-2507` @`768f209d`.
- Teacher `Qwen/Qwen3-8B` @`b968826d`, top-64 scores.

**Arms and training.**
- T0, S and D1 trained on **66 verified student traces**.
- LoRA r 16, α 32, dropout 0, all linear layers; AdamW lr 1e-4; one epoch; seed 0.

**Revised D2: teacher scoring and stop-candidate selection.**
- **Why it was revised:** the registered 10⁻³ probability floor left zero eligible traces (maximum 2.66 × 10⁻⁸ at 64-token spacing).
- **New rule:** cut at one of the teacher's top-3 earlier candidates, spaced ≥ 64 tokens apart, with no floor. Candidates were inspected and probed with forced answers (`inspect_d2_stops.py`, `probe_d2.py`).

**Evaluation.**
- Greedy decoding, 512 thinking + 512 answer tokens, with a forced close if needed.
- Grading uses the first fenced Python block against the MBPP tests, with a 3-second timeout.
- Statistics: exact McNemar tests on paired counts.
- Per-problem saved outputs are included.

### 5.3 Janhavi Gajanan Belnekar: 0.6B and 1.7B tracks
Documentation: [`janhavi_0.6b_1.7b/`](janhavi_0.6b_1.7b/) · code: her course code package (private submission); results as reported by the author

**Models.**
- Students `Qwen/Qwen3-0.6B` @`c1899de2` and `Qwen/Qwen3-1.7B` @`70d244cc`.
- Teacher `Qwen/Qwen3-8B` @`b968826d`, top-16 scores.

**Pipeline** (`turing_term.py`): T0 baseline → verified rows → teacher scoring → S and D1 training → evaluation → paired bootstrap.
- **Training rollouts:** 4 samples per problem (temperature 0.6, top-p 0.95, top-k 20).
- **Verified rows:** 257 at 0.6B and 385 at 1.7B.
- **Training:** LoRA r 16, α 32, dropout 0, all linear layers; AdamW lr 1e-4; one epoch; one A30 per run.
- **Verification-only D2** (`turing_d2.py`): each trace is cut at the earliest line end where the frozen student's forced answer passes the training tests.
- **Statistics:** paired bootstrap with 10,000 resamples, seed 0.

**Model-scale baseline (Part 1).** `Qwen2.5-Coder-1.5B` never exhausted its budget (200/200 natural stops, pass@1 0.58), so the team switched to Qwen3 thinking models.

**Independent check.** Janhavi re-graded Mina's saved 4B T0/S/D1 answers with her grader, and they matched.

### 5.4 Sandhia Maheshwari: distillation and efficiency track
Documentation: [`sandhia_d1/`](sandhia_d1/) · code: [Sandhia's repository](https://github.com/Sandhia21/d1)

**Data and licensing.**
- CodeSearchNet Python v2 prompts, split by upstream partition and repository.
- A licence-screening workflow (`audit_licenses.py`) and a reviewed selection process.
- After teacher-output filtering, **196 training and 40 validation** examples remained.
- Prompts were screened against the 20 evaluation tasks.

**Teacher-generated training data.**
- `Qwen2.5-Coder-7B-Instruct` generated the responses.
- The student `Qwen2.5-Coder-1.5B-Instruct` was trained with LoRA r 16, α 32, dropout 0.05 on `q/k/v/o_proj`; AdamW lr 1e-4; one epoch; gradient accumulation 8; seed 541.

**Evaluation.**
- 20 frozen MBPP+ v0.2.0 tasks, greedy, 256-token cap, BF16, A30.
- Per-case time and token measurement.
- EvalPlus scoring was prepared and isolation-tested.

> **Functional correctness (pass@1) was not scored for this track.** Its results are efficiency measurements only.

## 6. Results
Every table is one track. **Do not compare across tables.** Settings, models and benchmarks differ.

### 6.1 27B development experiment (exploratory)
| Model | Dataset | n | Method | Source | Verification |
|---|---|---|---|---|---|
| Qwen3.8-27B + S / D1 / D2-pilot adapters (seed pair 0) | 10 CodeContests dev tasks (training split, outside the held-out pool) | 10 tasks × 1 sample, temperature 0.6 | 10,240 + 4,096 tokens; sandboxed grading | `mubashir_27b/reports/ULTRON_Exploratory_Report_public.pdf` | Graded by the team's sandboxed grader; A/A control 4/4 identical |

| Arm | Natural | U | F | Premature | Hit budget | Gap |
|---|---:|---:|---:|---:|---:|---:|
| S | 2 | 2 | 7 | 0 | 8 | 5 |
| D1 | 3 | 3 | 7 | 0 | 7 | 4 |
| D2-pilot | 2 | 2 | 7 | 0 | 8 | 5 |

- **Statistics:** every exact McNemar p is 1.000 or undefined. With n = 10, only effects of roughly 40 points were detectable.
- **Caveat:** there was no matched untouched (T0) baseline, so this is a feasibility check, not a test of H1 or H2.

### 6.2 4B MBPP experiment (Mina)
| Model | Dataset | n | Method | Source | Verification |
|---|---|---|---|---|---|
| Qwen3-4B-Thinking-2507, T0 / S / D1 / revised D2 | MBPP sanitized (shared file) | 50 tasks × 1 greedy attempt | 512 + 512 tokens; 3-s test timeout | `results/*` in [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation) | T0/S/D1: re-graded independently from the saved outputs; natural stops recomputed 2026-12-09. Revised D2: as reported by the author |

| Arm | Natural | U | F | Premature | Gap |
|---|---:|---:|---:|---:|---:|
| T0 | 5 | 2 | 36 | 3 | 34 |
| S | 5 | 3 | 35 | 2 | 32 |
| D1 | 8 | 4 | 35 | 4 | 31 |
| Revised D2 | 50 | 31 | 31 | 19 | 0 |

- **T0 / S / D1:** no difference in natural stops, U or F is significant (exact McNemar p ≥ 0.375).
- **Revised D2 vs D1:**
  - U rose from 4 to 31 (p = 1.5 × 10⁻⁸);
  - F fell from 35 to 31 (−8 points; 95% CI −20 to +4; p = 0.34);
  - premature stops rose from 4 to 19.

### 6.3 1.7B MBPP experiment (Janhavi)
| Model | Dataset | n | Method | Source | Verification |
|---|---|---|---|---|---|
| Qwen3-1.7B, T0 / S / D1 / verification-only D2 | MBPP sanitized (shared file) | 50 × 1 greedy | 512 + 512 tokens | `README.md` in Janhavi's course code package (not public) | **As reported by the author**; raw outputs not available for re-grading |

| Arm | Natural | U | F | Premature | Gap |
|---|---:|---:|---:|---:|---:|
| T0 | 3 | 3 | 28 | 0 | 25 |
| S | 6 | 5 | 31 | 1 | 26 |
| D1 | 7 | 6 | 32 | 1 | 26 |
| Verification-only D2 | 46 | 24 | 24 | 22 | 0 |

### 6.4 0.6B MBPP experiment (Janhavi)
| Model | Dataset | n | Method | Source | Verification |
|---|---|---|---|---|---|
| Qwen3-0.6B, T0 / S / D1 / verification-only D2 | MBPP sanitized (shared file) | 50 × 1 greedy | 512 + 512 tokens | `README.md` in Janhavi's course code package (not public) | **As reported by the author**; raw outputs not available |

| Arm | Natural | U | F | Premature | Gap |
|---|---:|---:|---:|---:|---:|
| T0 | 7 | 4 | 25 | 3 | 21 |
| S | 19 | 11 | 24 | 8 | 13 |
| D1 | 9 | 7 | 30 | 2 | 23 |
| Verification-only D2 | 48 | 19 | 20 | 29 | 1 |

**Qualified statements on D1 − T0 in F:**
- **0.6B:** +10 points (25 → 30).
- **1.7B:** +8 points (28 → 32).
- These are observed differences, not established improvements; significance was not established.
- **4B:** −2 points.
- We cannot attribute these changes to distillation.

### 6.5 Generation-efficiency experiment (Sandhia)
| Model | Dataset | n | Method | Source | Verification |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct: baseline vs distilled | MBPP+ v0.2.0 | 20 paired tasks | Greedy, 256-token cap, A30, BF16 | `README.md` in [Sandhia's repository](https://github.com/Sandhia21/d1); her `evaluation/s_vs_d1/metrics.json` | Author's archived measurements. **Correctness not scored** |

| Metric | Baseline | Distilled | Difference |
|---|---:|---:|---:|
| Mean generation time | 4.256 s | 1.915 s | −55.0% |
| Mean generated tokens | 195.7 | 81.85 | −113.85 |
| Token-cap hits | 8/20 | 0/20 | −8 |
| EOS finishes | 12/20 | 20/20 | +8 |
| Pass@1 | not scored | not scored | unknown |

### 6.6 Cross-track insights (qualitative; no pooled numbers)
1. **S and D1 rarely taught stopping on their own.** Natural stops stayed low for S and D1 at 27B and 4B, and changes in F were small and not significant.
2. **Forcing termination raises stopping but costs correctness.** Every D2 variant that shortened traces made models stop on their own nearly always (4B: 50/50; 1.7B: 46/50; 0.6B: 48/50). But premature stops rose and F fell relative to D1 (4B −8, 1.7B −16, 0.6B −20 points).
3. **The teacher's stop signal is all-or-nothing.** It was ≈ 1 at natural closes and negligible elsewhere, at both 27B and the smaller scales. That makes "distil the teacher's stopping point" hard to implement with probability thresholds.
4. **Distillation can shorten generation.** The efficiency pilot cut tokens and time by more than half, but its correctness is unknown.

## 7. Negative findings and limitations
**Negative or null findings (reported, not hidden).**
- Teacher qualification versions v1 and v2 failed.
- The registered 27B D2 was withdrawn: 0/44 eligible traces.
- The 27B stop-weighted pilot showed no change in stopping.
- The registered 10⁻³ floor left 0 eligible traces at 4B as well.
- The revised and verification-only D2 variants traded correctness for stopping.

**Limitations.**
- Small n and one run per arm; most differences are not significant.
- No matched T0 at 27B.
- The 0.6B/1.7B counts are as reported, and the 4B revised D2 was not re-graded with the common grader.
- The MBPP tracks graded code in a subprocess with a timeout, not in the qualified sandbox.
- The 1.7B/0.6B teacher scores were not numerically qualified, and their training was not bit-reproducible.
- The efficiency pilot has no correctness measure.
- The 27B engineering measurements are self-custodied lab records.
- The registered K = 2 evaluation was not completed.

## 8. Models
| Model | Owner | Student / teacher | Method | Trainable params | Results | Availability |
|---|---|---|---|---|---|---|
| **ULTRON-27B-S** | Mubashir | Qwen3.8-27B / none | Verified self-training, seed pairs 0–2 | 116.7 M per adapter | §6.1 (pair 0) | **Public:** [HF](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-S) @`d3243120` |
| **ULTRON-27B-D1** | Mubashir | Qwen3.8-27B / Qwen3.8-Flash-Next-FP8 | 0.75 CE + 0.25 bucketed KL, seed pairs 0–1 | 116.7 M | §6.1 | **Public:** [HF](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D1) @`fad7f105` |
| **ULTRON-27B-D2** (D2-pilot) | Mubashir | Qwen3.8-27B / Flash-Next-FP8 | D1 + `</think>` CE × 4/3 | 116.7 M | §6.1 | **Public:** [HF](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2) |
| ULTRON-Pilot-Models | Mubashir | 27B pilots | engineering and pilot runs | 116.7 M | not evaluated | **Public:** [HF](https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models) |
| ULTRON-27B-Intermediate-Adapters | Mubashir | 27B | intermediate steps | 116.7 M | not evaluated | **Public:** [HF](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters) |
| 4B S / D1 / revised D2 adapters | Mina | Qwen3-4B-Thinking-2507 / Qwen3-8B | §5.2 | LoRA r 16 (count not published) | §6.2 | **Not published.** Kept by the author; no Hugging Face repository found |
| 1.7B / 0.6B S / D1 / D2 adapters | Janhavi | Qwen3-1.7B, 0.6B / Qwen3-8B | §5.3 | LoRA r 16 | §6.3–6.4 | **Unavailable:** not provided; no Hugging Face repository found |
| Distilled Qwen2.5-Coder-1.5B | Sandhia | Qwen2.5-Coder-1.5B / Qwen2.5-Coder-7B | §5.4 | LoRA r 16 (q/k/v/o) | §6.5 | **Not published:** on the course cluster |

The registered K = 2 evaluation of the 27B adapters was not completed, and their model cards report no outcome. Teammates' models will be linked from **their own** Hugging Face accounts if they publish them.

## 9. Reproducibility
| Track | Code here | Can rerun from this repository |
|---|---|---|
| 27B | Trainer, losses, teacher streaming and scoring, grader, harness, pilot and benchmark tools, sanitized Slurm job scripts, 801 CPU tests | CPU tests: yes. Training and evaluation need A30-class GPUs, the 173 GB teacher and Slurm |
| 4B | Training, scoring, D2 probing and evaluation scripts; per-problem saved outputs | Natural-stop counts recompute from the saved files. Training needs a GPU |
| 1.7B / 0.6B | Full T0 → S → D1 → bootstrap pipeline; D2 script; re-grade tool; task file | Code only. One 24 GB GPU per run |
| Efficiency | Data preparation, teacher generation, training, inference, comparison; 42 unit tests | Unit tests: yes (40 of 42 here). Correctness scoring was not run |

Commands and environments: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Methods: [`docs/METHODS.md`](docs/METHODS.md). Verification levels: [`docs/RESULTS.md`](docs/RESULTS.md).

## 10. Future directions
These are planned; none is completed:
- Run the registered confirmatory evaluation: more tasks, several seed pairs, a sealed held-out set.
- Gentler stop targets: a later or repeated passing point, or stops at the teacher's own probability peaks.
- A dose-response study for the stop weight.
- Correctness scoring for the efficiency pilot.
- Matched baselines and a common grader across all scales.
- Adaptive reasoning budgets (deciding how long to think per problem).

## 11. Team contributions
| Member | GitHub | Responsibilities |
|---|---|---|
| **Mohammed Mubashir Uddin Faraz** (team lead) | [machackgo](https://github.com/machackgo) | 27B track: teacher streaming and qualification, bucketed KL, deterministic two-GPU QLoRA, GPU corruption diagnosis, sandboxed grader and protocol-in-code harness, S/D1/D2-pilot training, exploratory comparison, Hugging Face releases; team coordination; report and repository assembly |
| **Mina Fahmy** | [minakfahmy](https://github.com/minakfahmy) | 4B track: T0/S/D1/revised-D2 training and evaluation, teacher scoring, stop-candidate inspection and probing, the shared 50-task MBPP file and protocol |
| **Janhavi Gajanan Belnekar** | see [`CONTRIBUTORS.md`](CONTRIBUTORS.md) | 0.6B/1.7B tracks: T0/S/D1/verification-only D2, Part 1 Qwen2.5-Coder baseline, paired-bootstrap statistics, independent re-grading of the 4B answers |
| **Sandhia Maheshwari** | [Sandhia21](https://github.com/Sandhia21) | Distillation-efficiency track: data preparation and licence screening, teacher generation, student training, paired efficiency evaluation, EvalPlus preparation |

Authors' original commit histories are in their own repositories (linked above and in [`CONTRIBUTORS.md`](CONTRIBUTORS.md)). Each author's commits are in their own repository. Teammates are welcome to open pull requests here. No commit is attributed to anyone who did not make it.

## 12. Licensing, attribution and AI assistance
- **This repository:** Apache-2.0 ([`LICENSE`](LICENSE)). It covers the 27B implementation in `mubashir_27b/` and the team documentation written by the team lead. Bundled third-party code is listed in `mubashir_27b/verlx/THIRD_PARTY_NOTICES.md`.
- **Teammates' code is not copied here.** It lives in each author's own repository (linked in §5 and [`CONTRIBUTORS.md`](CONTRIBUTORS.md)). Those repositories do not yet declare a licence, so their authors keep all rights. Their findings are summarised here with attribution and their sources.
- **Teammates' models** will be linked from their own Hugging Face accounts when they publish them. No teammate weights are redistributed.
- **Data:** MBPP, MBPP+, CodeContests (CC-BY-4.0) and CodeSearchNet are public benchmarks under their own licences. No sealed or held-out evaluation material is included.
- **AI assistance:**
  - AI coding assistants were used, under the team lead's direction and review, to develop the 27B code and to draft this documentation from the members' own code and reports.
  - The course-required AI-use disclosure for the whole project is in the final report (Appendix K). Each teammate's tool use is described in their own reports.

*Selected references:* Hinton et al. (2015); Kim & Rush (2016); Zelikman et al. (2022, STaR); Muennighoff et al. (2025, s1); Austin et al. (2021, MBPP); Li et al. (2022, CodeContests); Liu et al. (2023, EvalPlus); Hu et al. (2022, LoRA); Dettmers et al. (2023, QLoRA). Full bibliography in the final report.
