# ULTRON / VERL-X: Teaching Reasoning Models When to Stop Thinking

**Termination-aware knowledge distillation for code-reasoning language models.**
WPI CS541 (Deep Learning, Fall 2026), team ULTRON. Lead author: Mohammed Mubashir Uddin Faraz.

[Models on Hugging Face](#released-models) · [Results](#results) · [Reports](#reports) · [Reproduce](#installation-and-tests) · [Citation](#citation)

| At a glance | |
|---|---|
| **My role** | Team lead (training and distillation): built the 27B training and evaluation stack, ran the 27B study, trained and released all 27B adapters |
| **Question** | Can a large teacher's own *stop-reasoning* signal (its probability of `</think>`) be distilled into a smaller student, so that the student ends its reasoning at the right time instead of running out of budget? |
| **Built** | A 27B QLoRA distillation stack on 24 GB A30 GPUs: a layer-streamed 173 GB FP8 mixture-of-experts teacher; a bucketed KL loss with an exact `</think>` bucket; deterministic, bit-identical training resume; sandboxed verification; held-out isolation. |
| **Trained and released** | 27B LoRA adapters: self-training (S, 3 seed pairs), teacher distillation (D1, 2 seed pairs), a stop-token-weighted variant (D2-pilot), plus pilot and intermediate runs. All are public on Hugging Face. |
| **Status** | The exploratory comparison is complete and published. **The registered confirmatory (K = 2) evaluation was not completed. No confirmatory result exists or is claimed.** |
| **Code** | Python, PyTorch, Hugging Face `transformers`, PEFT, bitsandbytes, Slurm, Apptainer, macOS Seatbelt. 640 CPU tests. |

## Abstract

Reasoning models that write code often fail because they do not *stop*. They exhaust their reasoning budget, or they close the reasoning early and commit to a wrong program. In a development pilot, the 27B student Qwen3.8-27B reached pass@1 = 0.19 on its own. 81 of 100 samples ran out of budget inside their reasoning. Forcing it to stop and answer after a fixed budget raised pass@1 to 0.72–0.78, with no training at all (development data, not held-out).

ULTRON asks whether knowledge distillation that transmits the teacher's full next-token distribution, including its probability of ending the reasoning span, changes how a student ends its reasoning.

**What we built:**
- the training and evaluation infrastructure to test this at 27B on 24 GB GPUs;
- the registered study design, with three arms: verified self-training (S), logit-level teacher distillation (D1), and a termination-aware variant (D2) trained on reasoning traces cut at a teacher-ranked, sandbox-verified stop point.

**What we found.** An exploratory measurement showed that the teacher's stop signal is almost binary. It is ≥ 0.999 at every natural close, but has a median of 1.6 × 10⁻⁶ at the best earlier stop point. No trace qualified for the D2 release test, so the registered D2 arm was withdrawn before training. S (3 seed pairs) and D1 (2 seed pairs) were trained to completion; a third D1 run stopped early.

**What we observed.** A small exploratory comparison of S, D1 and a stop-token-weighted D2-pilot showed every arm passing 7 of 10 development tasks. In only 2–3 of 10 did the model stop on its own. The reasoning budget, not the training method, decided how most attempts ended. The untrained base model was not run on these tasks, so this comparison shows no training effect. The registered confirmatory evaluation was not completed.

## Released models

All adapters are LoRA adapters (PEFT) for the 4-bit NF4 student [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. Every file was checked by sha256 against the original on the training cluster, and every public repository was verified by anonymous download.

| Repository | What it holds | Revision |
|---|---|---|
| [`MOHDMUBASHIR/ULTRON-27B-S`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-S) | **S**, verified self-training: final adapters of seed pairs 0, 1 and 2 (step 295) | `d3243120642ef618445bff7becd5c3bffc3bac55` |
| [`MOHDMUBASHIR/ULTRON-27B-D1`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D1) | **D1**, teacher distillation (λ = 0.75): final adapters of seed pairs 0 and 1 (step 295) | `fad7f10558a8958bd65e6f53d98d6a0ba1e1cb1a` |
| [`MOHDMUBASHIR/ULTRON-27B-D2`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2) | **D2-pilot**, D1 with the `</think>` cross-entropy weighted by 4/3: final adapter (step 295) and its resumable checkpoint | `f5e4cd27fc8edcea07ecabee2594eb500f6388d7` (card update: `892a56f3…`) |
| [`MOHDMUBASHIR/ULTRON-Pilot-Models`](https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models) | pilot and engineering runs (C1 pilot, re-pilot, H4 arms) | `d54d9eb3d990c678e15763a670c381e278cc85c7` (card update: `75c6abee…`) |
| [`MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters`](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters) | 41 intermediate adapters of the runs above | `a355551ac53d39a5756c4800aab52a4ddfcd5e69` (card update: `54158729…`) |

A third D1 run (seed pair 2) ended before its final step and is not released. Details, training settings and integrity checks: [`docs/MODELS.md`](docs/MODELS.md).

## The problem: reasoning termination

Reasoning models write a hidden chain of thought between `<think>` and `</think>`, then answer. Two failure modes matter in practice:

- **Over-thinking.** The model keeps reasoning after it could have answered and runs into its token budget. Forcing it to close at the budget ("stop now and answer") recovers answers it would not have produced on its own. Compute is wasted, and behaviour depends on an arbitrary budget.
- **Premature stopping.** The model closes its reasoning too early and commits to a wrong program.

Pass@1 alone cannot tell these apart. ULTRON therefore measures each attempt twice from one generation:
- **U** (unforced): did the model close by itself, *and* does that answer pass?
- **F** (forced): does the answer pass, natural or budget-forced?

The primary quantity is the **closure gap** F − U (smaller is better). It is reported with the natural-closure rate, the premature-closure rate and think tokens per solved task.

## Hypotheses (registered before training)

| | Comparison | Decision rule (95 % paired bootstrap CIs over items) | Status |
|---|---|---|---|
| **H1** | D2 − D1: termination-aware distillation narrows the closure gap | succeeds only if the upper bound of Δ(F − U) < 0, the lower bound of ΔF > −0.05 and the upper bound of Δpremature < 0.05 | **Not tested.** The registered D2 arm was withdrawn before training (below). |
| **H2** | D1 − S: teacher distillation versus verified self-training | an ordered rule on ΔU with ΔF as guard: superior, non-inferior at a 5-point margin, inferior or inconclusive | **Not evaluated.** The confirmatory (K = 2) evaluation on a sealed held-out set was not completed. |

## Method

### Teacher and student
| | Model | How it runs |
|---|---|---|
| **Teacher** | `Qwen/Qwen3.8-Flash-Next-FP8` (revision `236dfdf2…`), about 173 GB, block-FP8 mixture of experts | Scored offline on **one 24 GB A30** by a *layer-streamed* forward pass. One decoder layer at a time is dequantised to BF16, every micro-batch passes through it, and it is released before the next layer loads. Per position, the score store keeps the top-64 token ids and log-probabilities, the exact teacher probability of `</think>`, the target log-probability and the remaining tail mass. |
| **Student** | `Qwen/Qwen3.8-27B` (revision `1d4bf0f2…`), 4-bit NF4 with double quantisation, BF16 compute | Trained with a LoRA adapter on **two 24 GB A30s**. The upper layers move to the second GPU through host memory, with per-tensor digests, because direct GPU-to-GPU copies corrupted weights on these nodes. The trainer refuses any trainable parameter outside the adapter. |

### Training arms
| Arm (study label) | Loss | Status at 27B |
|---|---|---|
| **S** (A2) | cross-entropy only, on the student's own sandbox-verified solutions; no teacher | trained, seed pairs 0, 1, 2; released |
| **D1** (A3) | λ · CE + (1 − λ) · bucketed KL(teacher ∥ student), λ = 0.75: selected by the pre-registered gradient-ratio rule, replacing the originally registered λ = 0.5 (a disclosed protocol deviation, intermediate report §6) | trained, seed pairs 0 and 1; released (pair 2 incomplete) |
| **D2** (A4), registered | the D1 loss on the same rows, with each trace **cut at t\***: the earliest teacher-ranked line end whose forced answer passes the hidden tests | **withdrawn, never trained**; the code refuses to train it without a signed release (`kd/withhold.py`) |
| **D2-pilot**, exploratory | the D1 loss with the CE weight of the `</think>` target multiplied by 4/3, so λ · w = 1 on that one token. Not teacher-guided, and *not* the registered D2 | trained, seed pair 0; released |
| **T0 / T0-F** | base student, no training (T0-F: closure forced at the budget) | inference only |

**Bucketed KL.** The KL term is computed over buckets: the teacher's top-64 tokens, `</think>` as its own bucket (its teacher probability is stored exactly), and one tail bucket.
- This is the KL of a coarsening, so it never exceeds the full KL.
- The separate `</think>` bucket keeps the termination signal from being merged into the tail at positions where it is unlikely.
- Losses are normalised per token over each optimizer step, so D2's shorter examples are not up-weighted.

**Stop-point selection for the registered D2** (`termination.py`):
1. **Candidates** are line ends inside the reasoning, at least `min_gap` tokens apart and before the verified stop.
2. **Ranking** is by the teacher's `p(</think> | prefix)`. The causal mask keeps the teacher from seeing tests or answers.
3. **Probing.** The top 3 candidates are probed: the student closes there and answers, and the sandbox grades the answer.
4. **Result.** t\* is the earliest passing probe. Failed probes are logged as premature closures and never trained on.

### Training settings (S, D1 and D2-pilot)
| Setting | Value |
|---|---|
| LoRA | r 16, α 32, dropout 0, all linear layers |
| Optimiser | AdamW, peak lr 1e-5, cosine decay over the 295 updates, no warm-up, gradient clip 1.0 |
| Data and batching | 295 verified training rows, one epoch, micro-batch 1, one update per row; all arms see the same rows in the same order |
| Precision and determinism | NF4 double-quantised base, BF16 compute; strict `torch.use_deterministic_algorithms` and a fixed `CUBLAS_WORKSPACE_CONFIG` |
| Hardware | WPI Turing cluster, NVIDIA A30 24 GB: one GPU for teacher scoring, two for training |

### Pipeline
```mermaid
flowchart LR
    P[coding problems<br/>licence-screened] --> R[student rollouts<br/>frozen inference policy]
    R --> V[sandbox grading on hidden tests<br/>leakage screen]
    V -->|verified traces y*| T[layer-streamed FP8 teacher<br/>top-64 + exact p of think-close]
    V --> S[S: CE only]
    T --> D1[D1: λ·CE + 1−λ·KL]
    T --> DP[D2-pilot: D1 with<br/>think-close CE × 4/3]
    T -.-> C[D2 stop-point search<br/>rank, probe, verify]
    C -.->|withdrawn| D2[D2: D1 loss on traces cut at t*]
    S & D1 & DP --> E[frozen evaluation<br/>U, F, closure gap, premature closure]
```

### Research integrity in code
The study protocol is enforced by code rather than by convention:
- **Frozen evaluation.** Confirmatory evaluation can run only against a write-once evaluation manifest whose digest is fixed in a pre-registration commit; the code refuses any change.
- **Held-out isolation.** Every entry point that lets a problem influence the student requires a read-only attestation. The attestation shows its ids are disjoint from the held-out set and its contest families.
- **Leakage screening.** Prompts, reasoning, probe inputs and D2 sequences are screened against hidden tests and reference solutions (13-gram and verbatim overlap).
- **Sandboxed verification.** Generated code runs only in a qualified Apptainer container: no network, no home directory, a seccomp deny-list and rlimits.
- **Deterministic training.** Checkpoints carry sha256 sidecars and support step-exact resume. Training logs are hash-chained.
- **Pre-registration.** Decision rules and the λ rule were fixed, by digest, before any outcome existed.

## Results

Every number below is **exploratory or engineering evidence. None is a confirmatory result**, and none comes from the sealed held-out test set.

### What was completed

| Item | Status | Type |
|---|---|---|
| Evaluation harness, distillation library, CPU test suites | completed, in this repository | engineering |
| Bit-identical deterministic resume; 12k-token two-GPU training; GPU-copy corruption diagnosed and fixed | completed | engineering |
| Teacher numerical qualification (third, re-specified version) | passed | engineering |
| 27B S (seed pairs 0–2) and D1 (seed pairs 0–1) training, 295 steps each | completed; D1 seed pair 2 stopped before its final step | training |
| 27B D2-pilot training (seed pair 0) | completed | training (exploratory arm) |
| Registered D2 (teacher-ranked stop points) | withdrawn before training | design decision, evidence below |
| Three-arm exploratory comparison on 10 development tasks | completed, published | **exploratory** |
| Teammates' small-model tracks: Qwen3-0.6B, 1.7B (Janhavi Gajanan Belnekar) and 4B (Mina Fahmy) on 50 MBPP problems | completed by their authors; summary results published (section 4 below) | **exploratory** |
| **Registered K = 2 confirmatory evaluation** (S and D1, two seed pairs, sealed held-out set) | **not completed** | **no result exists** |

### 0. Stage 1: what the untouched base model can do (public and generated benchmarks)
Before the distillation project, the base student `Qwen3.8-27B` (NF4, one A30) was measured on public benchmarks. The protocols were frozen before any held-out output was read. Selected rows from [`docs/stage1/STAGE1_REPORT.md`](docs/stage1/STAGE1_REPORT.md) (non-thinking, greedy, strict accuracy with 95 % CI):

| Capability | Benchmark (n) | Accuracy |
|---|---|---|
| multi-step logic | zebra puzzles (60) | 71.7 % (59.2–81.5); every failure is a truncation at 4,096 tokens |
| function synthesis | HumanEval+ (120) | 91.7 % (85.3–95.4) |
| debugging | MBPP+ single-bug repair (60) | 86.7 % (75.8–93.1) |
| code comprehension | CRUXEval-O (80) | 92.5 % (84.6–96.5) |
| abstention on real text | SQuAD 2.0 (60) | 73.3 % (61.0–82.9) |
| multi-call tool use | BFCL parallel (40) | 75.0 % (59.8–85.8) |
| knowing when not to call a tool | BFCL irrelevance (40) | 77.5 % (62.5–87.7) |
| verifiable instruction following | IFEval (150) | 82.7 % (75.8–87.9) |

- **Budget, not reasoning.** On hard reasoning the dominant failure was the token budget, not wrong reasoning. On the 188 items where neither arm truncated, accuracy was about 98 %. This motivated the termination study.
- **Thinking mode.** Low-effort thinking with a 4,096-token budget gave no significant gain anywhere.
- **Batch invariance.** Greedy decoding at batch size 4 was not batch-invariant: about ±3–6 points of noise on long-reasoning tasks.
- **What these are.** Base-model measurements only; they are not compared with any trained adapter.

### 1. Base model on development tasks (motivation for the termination study)
From the [intermediate report](reports/CS541_Intermediate_Report_Team_ULTRON_public.pdf), §5.1: 20 development problems, 5 samples each.

| Inference policy | pass@1 (95 % CI) |
|---|---|
| reasoning on, 12,288-token budget (81 of 100 samples ran out inside the reasoning) | 0.19 (0.06–0.35) |
| reasoning disabled | 0.41 (0.21–0.61) |
| reasoning cut at 10,240 tokens, forced close, 2,048-token answer | 0.72 (0.53–0.89) |
| the same with a 4,096-token answer (C4096; chosen after seeing these items, so optimistic) | 0.78 (0.62–0.92) |

These are development numbers, not held-out evidence. They motivated the closure-gap outcome.

### 2. The teacher's stop signal is nearly binary
On 44 calibration traces, the teacher gave `p(</think>)` ≥ 0.999 at all 27 natural closes, but a median of 1.6 × 10⁻⁶ at the best earlier candidate stop. No trace was eligible for the D2 release test, so the registered D2 arm was withdrawn and S versus D1 became the main experiment. This is an exploratory measurement (intermediate report).

### 3. Exploratory three-arm comparison (S, D1, D2-pilot)
From the [exploratory report](reports/ULTRON_Exploratory_Report_public.pdf): 10 graded development tasks (`code_contests` training split, outside the held-out pool), one sample per task and arm. Seed pair 0, a 10,240-token think budget and a 4,096-token answer budget.

| Of 10 graded tasks | S | D1 | D2-pilot |
|---|---|---|---|
| Correct, however the attempt ended (forced-answer pass, F) | 7 | 7 | 7 |
| Correct after stopping on its own (natural-answer pass, U) | 2 | 3 | 2 |
| Stopped on its own (natural closure) | 2 | 3 | 2 |
| Stopped by the budget (budget-forced closure) | 8 | 7 | 8 |
| Budget-forced, but the forced answer passes | 5 | 4 | 5 |
| Premature termination | 0 | 0 | 0 |
| Mean output tokens | 8,866 | 8,683 | 8,751 |

- **No paired difference is significant.** Every exact McNemar p = 1.000 or is undefined; the arms disagree on only three tasks.
- **Power.** At this size the detectable difference is about 40–44 percentage points, so "no difference" is a failure to show an effect, not evidence against one.
- **Controls.** An A/A control reproduced 4 of 4 rows, and there were no infrastructure errors.
- **No base-model anchor.** The base model was not part of this comparison, so it cannot show a training effect.
- **Manipulation check.** The registered check is 3,604.0 (summed CE at the close targets at initialisation).

The report carries the registered label and every disclosure the study's reporting rules require.

### 4. Teammates' small-model experiments — MBPP coding performance
These are **the teammates' own experiments**, run separately from the 27B study above, with a smaller protocol and a different teacher. They are published here with their permission (as confirmed by the lead author).

| Model | Contributor | T0 correctness (F) | D1 correctness (F) | Difference (F) | Natural-stop correctness (U), T0 → D1 |
|---|---|---|---|---|---|
| Qwen3-0.6B | Janhavi Gajanan Belnekar | 25/50 (50 %) | 30/50 (60 %) | +10 percentage points | 4/50 → 7/50 |
| Qwen3-1.7B | Janhavi Gajanan Belnekar | 28/50 (56 %) | 32/50 (64 %) | +8 percentage points | 3/50 → 6/50 |
| Qwen3-4B | Mina Fahmy | 36/50 (72 %) | 35/50 (70 %) | −2 percentage points | 2/50 → 4/50 |

**Key finding.** D1 was associated with higher observed coding correctness on the 0.6B and 1.7B tracks, but not on the 4B track. Natural stopping remained unreliable in every track: at most 7 of 50 problems were solved after the model ended its reasoning itself.

**Protocol** (the same in all three tracks):
- 50 MBPP test problems per model (IDs 89–161);
- a 512-token reasoning budget and a 512-token answer budget;
- greedy decoding, one attempt per problem;
- a forced `</think>` when the reasoning budget is exhausted;
- teacher: Qwen3-8B;
- T0 is the untrained student, and D1 is the student trained with teacher distillation.

**Metrics:**
- **F:** the code passes the MBPP tests, with the forced stop *allowed*. It is applied only on attempts that reach the budget, not on every attempt.
- **U:** the model stopped its reasoning by itself and the code passes.

**How to read these numbers:**
- **Exploratory.** They are observed differences from one run per arm on 50 problems, not statistically established improvements. The 4B track declined by 2 points, so there is no universal improvement.
- **Verification.**
  - 4B: taken from the producer's metrics file and matched by an independent re-grade.
  - 0.6B and 1.7B: as reported by their author. The raw outputs are not available for independent verification.
- **Grading** ran the generated code in a timed subprocess, not a fully isolated sandbox.
- **Scope.** These results concern the 0.6B, 1.7B and 4B students only. They are not results of the 27B models, and they are not part of the registered K = 2 evaluation, which was not completed.
- **Not published here:** the teammates' code, adapters, raw outputs and evaluation files.

### 5. Engineering results (from lab records)
- **Deterministic resume is bit-identical.** A new process resumed from a step-32 checkpoint and reproduced steps 33–48 bit for bit in CE, KD, loss, gradient norm and per-step adapter sha256. All 5,648 state entries of the step-48 checkpoints were equal.
- **Root cause of run-to-run drift.** Without deterministic algorithms, two resumes from the same checkpoint differed by 6.4 × 10⁻³ in CE and 7.8 % in gradient norm (intermediate report, App. B). Strict determinism and a fixed cuBLAS workspace made them identical, at about 1.14× per-step cost in a diagnostic.
- **12k-token training fits two A30s.** Peak reserved memory was 18.80 GiB, under a 22.5 GiB ceiling, using host-staged placement. Throughput in a 48-step engineering run was 315 tokens/s.
- **GPU-to-GPU copy corruption.** Direct `cuda:0 ↔ cuda:1` copies silently corrupted weights on the cluster's nodes, intermittently. A load path with no peer copy, plus per-tensor digests, fixed it. Two-GPU training then reproduced the single-GPU 8k run bit for bit at step 1.

These facts come from private lab records and are not independently verifiable from this repository. The determinism runs used placeholder teacher scores; they validate mechanics, not learning.

## Limitations

- **No confirmatory result.** The registered K = 2 evaluation of S and D1 on the sealed held-out set was not completed. H1 and H2 remain untested.
- **The registered D2 was never trained.** D2-pilot is a different, simpler intervention: stop-token weighting, not teacher-guided stop points.
- **The comparison is small.** It covers 10 tasks, one sample each, one seed pair, self-custodied and not independently witnessed. Every number in it is descriptive.
- **No matched base-model comparison.** Nothing here shows that S, D1 or D2-pilot outperform the untrained 27B model on a matched benchmark. The teammates' small-model tracks (Results § 4) do compare D1 with the untrained student, at 0.6B to 4B, and are exploratory.
- **The full workflow cannot be rerun from public materials.** The GPU entry points, the registered protocol modules, the held-out set and the run records are not public (see [below](#what-is-not-public)). The library, the tests and the adapters are public.

## Using the adapters

```python
import torch
from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.8-27B", revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_use_double_quant=True,
                                           bnb_4bit_compute_dtype=torch.bfloat16),
    device_map="auto")
model = PeftModel.from_pretrained(base, "MOHDMUBASHIR/ULTRON-27B-D1",
                                  subfolder="pair-0/adapter-step000295",
                                  revision="fad7f10558a8958bd65e6f53d98d6a0ba1e1cb1a")
```
- **Pass the base model explicitly.** Each `adapter_config.json` records the original cluster path of the base.
- **GPU memory.** The 4-bit base needs about 24 GB of GPU memory.
- **Verify downloads.** Each repository's `MANIFEST.tsv` gives every file's sha256.
- **Licences.** Adapters trained with the teacher (D1, D2-pilot) are derivative works of the teacher and carry its licence notice (`NOTICE-teacher-LICENSE.txt`).

## Installation and tests

```bash
git clone https://github.com/machackgo/ULTRON-VERLX && cd ULTRON-VERLX
python -m venv .venv && source .venv/bin/activate
pip install torch "transformers>=5.17" peft safetensors numpy      # pinned versions: env/ultron-gpu-py311.lock.txt

python -m unittest discover -s tests -t .                       # Stage 1 harness: 289 tests (12 skipped)
python -m unittest discover -s examples/termination_kd_demo     # toy re-implementation: 11 tests
cd verlx && python -m unittest discover -s tests                # distillation library: 340 tests (1 Linux-only skip)
```
- **No downloads.** The CPU suites use tiny randomly initialised models and download nothing.
- **Sandbox tests on macOS.** About 30 tests in `tests/test_sandbox2.py` and `tests/test_b5c.py` run code under macOS `sandbox-exec` (Seatbelt); on other systems they skip. On macOS they must run under a plain interpreter that is not a virtual environment (for example an Anaconda or python.org install). From any virtual environment they fail, because the sandbox profile admits only `sys.prefix`. All other tests pass in a virtual environment.
- **Release record.** The counts above were obtained on 2026-12-06: Stage 1 with Python 3.13.5, torch 2.12 and transformers 4.57; the library with Python 3.11.14, torch 2.15 and transformers 5.17.
- **Toy demo.** [`examples/termination_kd_demo/`](examples/termination_kd_demo) re-implements termination-aware distillation on a toy GRU, for reading the method in about 240 lines.
- **Full guide.** [`docs/REPRODUCE.md`](docs/REPRODUCE.md). Release test record: [`docs/RELEASE_CHECK.md`](docs/RELEASE_CHECK.md).

### Repository layout
| Path | Contents |
|---|---|
| `verlx/verlx_harness/kd/` | the distillation library: streamed FP8 teacher (`teacher.py`, `fp8.py`), score store, bucketed KL (`losses.py`), trainer with deterministic resume (`trainer.py`), stop-point selection (`termination.py`), isolation, leakage screening, sandbox |
| `verlx/tests/` | 340 CPU tests of the library |
| `ultron_eval/`, `tests/`, `tools/`, `configs/`, `slurm/` | Stage 1 evaluation harness (written before the course project): <br>• puzzle and planning generators, scoring, bootstrap statistics, resumable runner, manifests;<br>• the Hugging Face NF4 inference backend (`backends/hf.py`, which the library's GPU paths import);<br>• repeatability and GPU-memory gates;<br>• the frozen B5B / B5C protocols with coding, grounding, tool-use and instruction-following scorers;<br>• a macOS Seatbelt sandbox for generated code |
| `examples/termination_kd_demo/` | simplified re-implementation on a toy model |
| `reports/` | the intermediate report and the exploratory report (public versions) |
| `docs/stage1/` | Stage 1 plans, protocols, results and the consolidated baseline report |
| `docs/` | models, results and status, reproduction, data provenance |

## What is not public

| Material | Why |
|---|---|
| held-out and hidden test items, candidate pools, the draw procedure and its seeds | protected evaluation material |
| registered-study protocol modules (decision rules, λ calibration, qualification criteria) and the GPU entry points that import them | protocol material of the registered study |
| run records, outputs and grades of the registered study; authorization and review records | custody and review records |
| optimizer checkpoints of the registered study; D1 seed pair 2 | not released |
| teammates' small-model code, adapters, raw outputs and evaluation files, and the class presentation | their work; only their summary MBPP results are published here (Results § 4), with their permission |
| the hand-authored AIE-1.0 code benchmark (hidden probes and reference solutions) and Stage 2 planning documents | hidden test material and internal planning |
| cluster access details and credentials | never published |

[`docs/RESULTS_AND_STATUS.md`](docs/RESULTS_AND_STATUS.md) gives the full status.

## Reports

- [`reports/CS541_Intermediate_Report_Team_ULTRON_public.pdf`](reports/CS541_Intermediate_Report_Team_ULTRON_public.pdf): the team's intermediate report (12 November 2026), public version.
- [`reports/ULTRON_Exploratory_Report_public.pdf`](reports/ULTRON_Exploratory_Report_public.pdf): the exploratory S / D1 / D2-pilot comparison (29 November 2026), public version, 19 pages.

## Contributions

1. **A practical method for streaming a 173 GB FP8 mixture-of-experts teacher on one 24 GB GPU** for offline distillation scoring. CPU tests check it for equality against a fully resident tiny model, and the real teacher passed a pre-registered numerical qualification (third version).
2. **A bucketed distillation loss with an exact termination bucket.** It keeps the teacher's stop signal from being absorbed into the tail.
3. **A termination-aware data construction (D2)** that cuts verified traces at teacher-ranked, sandbox-verified stop points. The project also produced evidence of why its drafted release test could not be run with this teacher: the stop signal is nearly binary (0 of 44 traces eligible).
4. **Bit-identical, deterministic QLoRA training at 27B on 24 GB GPUs**, including the diagnosis of silent GPU-to-GPU weight corruption.
5. **A protocol-enforcing research harness**: frozen manifests, held-out isolation, leakage screening, sandboxing and pre-registered decision rules.
6. **A measured baseline of a 27B reasoning model** across logic, planning, coding, grounding, tool use and instruction following, under frozen protocols (Stage 1).
7. **Released 27B adapters** for self-training and distillation arms, with full integrity manifests.

## Team and attribution

| Member | Role |
|---|---|
| **Mohammed Mubashir Uddin Faraz** | lead: training and distillation; author of the code in this repository and of the released 27B adapters |
| Sandhia Maheshwari | data and licensing; motivation and related work |
| Janhavi Gajanan Belnekar | baselines, evaluation, statistics; D2 on Qwen 1.7B and 0.6B |
| Mina Fahmy | teacher feasibility and qualification; S, D1 and revised D2 on Qwen3-4B-Thinking |

The teammates' small-model tracks are their own work and are not in this repository. See [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

The code was written by the lead author with AI coding assistants working under his direction and review. Independent AI reviews were used as an additional check. The public release was approved by the course instructor and all four team members, as reported by the lead author.

## Licences

- **This repository:** Apache-2.0 (`LICENSE`, `NOTICE`).
- **Student model:** Apache-2.0.
- **Teacher model:** Qwen community licence 1.0. Its notice and conditions apply to the distillation adapters.
- **Third-party code:** `verlx/verlx_harness/graders/lcb.py` ports MIT-licensed LiveCodeBench code (`verlx/THIRD_PARTY_NOTICES.md`).
- **Data provenance:** `docs/data/`.

## Citation

```bibtex
@software{ultron_verlx_2026,
  title  = {ULTRON / VERL-X: Termination-Aware Distillation of Reasoning Models},
  author = {Faraz, Mohammed Mubashir Uddin and Maheshwari, Sandhia and Belnekar, Janhavi Gajanan and Fahmy, Mina},
  year   = {2026},
  note   = {WPI CS541 Deep Learning course project},
  url    = {https://github.com/machackgo/ULTRON-VERLX}
}
```
GitHub can also export this from [`CITATION.cff`](CITATION.cff).

## References

- Hinton, Vinyals, Dean (2015). *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS.
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv:2501.12948.
- Chen et al. (2024). *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs.* arXiv:2412.21187.
- Wang et al. (2025). *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585.
- Sui et al. (2025). *Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models.* arXiv:2503.16419.
- Li et al. (2022). *Competition-Level Code Generation with AlphaCode* (CodeContests). Science.
- Jain et al. (2024). *LiveCodeBench.* arXiv:2403.07974.
- Efron, Tibshirani (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
