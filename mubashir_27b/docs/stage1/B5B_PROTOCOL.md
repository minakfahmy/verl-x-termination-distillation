# ULTRON Stage 1 · Milestone B5B: Frozen Baseline Protocol (pre-registered)

**Status:** frozen 2026-10-09, before any held-out (test) item was sent to a model. Machine-readable source of truth: `configs/b5b/protocol.json`. Results go in `B5B_RESULTS.md`. Nothing here may be changed after the first B5B GPU job starts.

## 1. What B5B measures, and what it cannot

B5B measures the unmodified base model, `Qwen/Qwen3.8-27B @ 1d4bf0f`, NF4 on one A30, on the frozen held-out split of `ultron-bench-1.0-b1` (suite sha256 `9a0c21a3…`).

**Capability coverage (verified against the code, not the plan):**

| Plan family | Status in B5B | Benchmarks actually implemented and validated |
|---|---|---|
| A Reasoning | **Partial** | multi-step logic only: `logic.zebra` (60), `logic.knights` (40). Math, CSP, error identification: not built. |
| C Planning | **Partial** | `planning.blocksworld` (70), `planning.blocksworld_recovery` (40). DAG scheduling, calendar constraints: not built. |
| B Coding | **BLOCKED** | Datasets downloaded (HumanEval+, MBPP+, CRUXEval); no prompt, sandbox or scorer exists. |
| D Evidence grounding | **BLOCKED** | No generator or scorer; SQuAD 2.0 downloaded only. |
| E Tool-use readiness | **BLOCKED** | BFCL downloaded; no native-XML tool harness or AST scorer. |
| F Instruction following | **BLOCKED** | IFEval and IFBench downloaded; official checkers not integrated. |

B5B is therefore a **logic-and-planning baseline**, not a general-capability baseline. Its results must not be reported as "intelligence" or as covering the BLOCKED families. No unvalidated items are substituted to fill gaps.

## 2. Frozen configuration

| | Run `n` (primary) | Run `t` (primary) | Run `nv` (secondary, budget-gated) |
|---|---|---|---|
| Thinking | off | on, `reasoning_effort=low` | off |
| Decoding | greedy | T=1.0, top_p 0.95, top_k 20, min_p 0, per-item seed `derive_seed(20261009, item_id, "T")` | greedy |
| Gen config | `N-v2.json` (unchanged from B5A) | `T-v2.json` = B5A-validated `T.json` with `max_new_tokens` 8192 → **4096** | `N-v2.json` |
| Max new tokens | 4096 | 4096 (thinking + answer) | 4096 |
| Batch size | 4 (B5A gate: bs8 failed) | 1 (per-item seeds need bs1) | 4 |
| Items | 210 canonical test items | the same 210 items (paired) | 300: logic tasks with variants (100 canonical + 200 variants) |
| Shards | 2 (105 items each) | 4 (53/53/52/52) | 2 (150 each) |
| Time limit per shard | 4 h 55 min | 6 h 50 min | 6 h 40 min |
| Frozen config hash | `39d4a019…` | `e247ba15…` | `30bef023…` |

Common to all runs:
- Model config `qwen3.8-27b-nf4.json`, chat template `c3cf9e34…`, gen-code hash `41b804c7…` (byte-identical to B4/B5A, so B5A's determinism results apply), evaluator code `ca21bd8b…`.
- `--max-attempts 1` and `expandable_segments:True`.
- Node pinned to <gpu-node>, the node where B4 and B5A proved bitwise determinism.
- Item order: sorted `item_id`; shard = index mod shards; static batches.

**Why T-v2 is the "B5A-validated setting" at 4096.** The per-item seed and the sampling processors do not depend on `max_new_tokens`; only the stopping criterion does. So a T-v2 output is the T v1 output cut at 4096 tokens. The B5A-validated T items used at most 1,571 tokens, so the cap never acted there.

**Pre-registered expectation:** the 4096 cap will truncate thinking on harder items. T therefore measures *thinking at a 4k budget*, a lower bound on thinking-mode capability, not thinking capability as such.

## 3. Truncation policy (user-mandated)

- A response that ends at the token budget (`finish_reason = length`) is labelled **TRUNCATED**.
- It is never retried and never re-run with a larger budget, and its raw text is preserved.
- It is scored by the frozen strict scorer:
  - With no valid final answer (unclosed thinking, no `FINAL ANSWER:` marker, unparseable or incomplete JSON), it scores 0 and is categorized `invalid:*`.
  - It counts in the truncation rate whatever its score.
- Sensitivity analysis: accuracy with *every* truncated response scored 0 is reported next to the primary figure.

## 4. Status taxonomy

| Status | Meaning |
|---|---|
| COMPLETED | terminal record, finish_reason stop |
| TRUNCATED | terminal record, finish_reason length |
| FAILED | wall-clock timeout or infrastructure error |
| SKIPPED | planned but never attempted (budget or job end) |
| BLOCKED | family without a validated benchmark (§1) |

## 5. Execution and budget

- **Budget:** 42 A30 GPU-hours is a ceiling.
  - Primary time limits sum to 2 × 4.92 + 4 × 6.83 = **37.17 GPU-h**. That is the worst case: every batch or item runs the full 4,096 tokens.
  - Each shard's worst case fits inside its runner budget:
    - n: 27 batches × 600 s = 16,200 s ≤ 16,500 s.
    - t: 53 items × 440 s = 23,320 s ≤ 23,400 s.
  - Time limit ≥ 300 s setup + runner budget + batch grace.
  - **Expected** consumption is about 22–28 GPU-h, using B5A rates: n ≈ 5 h, t ≈ 15–23 h depending on how often thinking hits the cap.
- **Order:** n shards, then t shards; at most 2 concurrent (QOS cap).
- **nv go rule:** submit only after all n and t shards ended, and only if `42 − consumed (sacct, rounded up to 0.1 h) ≥ 13.33 + 0.5`. Otherwise nv is SKIPPED and reported.
- **Graceful stops:**
  - The runner runs under a budget of `min(protocol budget, time left − grace − 60 s)`.
  - SIGTERM makes it finish the batch in flight and stop, so the job never hits the wall.
  - A device-memory watchdog sends the same SIGTERM if `memory.used > 22,700 MiB`. That corresponds to the 21.5 GiB reserved threshold B5A recommended.
- **Recovery:** re-submitting the identical command resumes a shard.
  - Only items without a terminal record are generated.
  - Errored items are not retried (max-attempts 1).
  - Duplicate terminal records are impossible: the store refuses them, and the analysis re-checks.
  - A resume needs fresh budget authorization if it would exceed 42 GPU-h.
- **Guards in the job:**
  - The gen-code hash must equal the frozen one.
  - The job's Slurm TimeLimit must equal the protocol's.
  - Model SHA-256 32/32 per job.
  - No model override outside the dry run.
  - Each sidecar directory is created exclusively.

## 6. Analysis plan (fixed before results)

1. **Primary:**
   - Per-task accuracy (strict) with a Wilson 95% CI.
   - Per-family macro accuracy with a task-stratified bootstrap 95% CI (10,000 resamples, seed 20261009).
   - Computed for n and t on the 210 canonical test items.
2. **Paired t vs n:**
   - Per-task 2×2 tables, exact McNemar with Holm adjustment across the 4 tasks, and a paired bootstrap CI of Δ accuracy.
   - Per-level paired counts, as descriptive results only.
3. **Secondary:**
   - Invalid-output, truncation and failure breakdowns.
   - Accuracy by difficulty level.
   - Partial-credit diagnostics among wrong answers: zebra cell accuracy, knights role accuracy, planning illegal-action vs goal-not-reached, optimality, stale replay.
   - Output-token distributions.
   - Thinking-character share, and whether truncation happened inside or after thinking.
4. **nv:**
   - All-renderings-correct and consistent-correctness over complete variant groups.
   - n vs nv agreement on the 100 shared canonical items: identical response, identical strict answer, same correctness, McNemar. This is the batch-composition noise floor for future paired comparisons.
5. **No composite score** of any kind.

## 7. Held-out hygiene

- Test gold is read only by `ultron_eval.evaluate` after generation.
- Pre-run integrity checks hash the gold files as bytes and never parse them.
- The CPU dry run uses dev only.
- No prompt, parser, budget or decoding setting may change after test outputs exist; changing one makes a new protocol version.
