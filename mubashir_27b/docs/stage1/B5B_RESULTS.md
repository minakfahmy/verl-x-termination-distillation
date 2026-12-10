# ULTRON Stage 1 · Milestone B5B: Full Baseline Results

**Protocol:** `B5B_PROTOCOL.md` + `configs/b5b/protocol.json` (frozen 2026-10-09, commit `399d97d`; executed from deploy `code-76816ee`, whose only change is a test-helper fix).

**Labels.**
- MEASURED: read from the raw artifacts.
- ESTIMATE: derived, with its assumptions stated.

Every number below was produced by the frozen evaluator (`ca21bd8b…`) and `tools/b5b.py analyze`. No setting, prompt, parser or threshold was changed after any held-out output existed.

**Scope warning.** This is a **logic-and-planning baseline** of `Qwen/Qwen3.8-27B @ 1d4bf0f` (NF4, one A30). Four of the six planned capability families are **BLOCKED** (§2). Nothing here measures coding, evidence grounding, tool use or instruction following, and nothing here is a "general intelligence" score.

---

## 1. Execution record (MEASURED)

| Job | Run / shard | Items | Elapsed | Exit | Node | Peak reserved (torch) | Device max (nvidia-smi) |
|---|---|---|---|---|---|---|---|
| <job-id> | n / 0 | 105 | 2:21:57 | 0 | <gpu-node> | 19.64 GiB | 20,351 MiB |
| <job-id> | n / 1 | 105 | 2:26:32 | 0 | <gpu-node> | 19.59 GiB | 20,409 MiB |
| <job-id> | t / 0 | 53 | 2:18:11 | 0 | <gpu-node> | 17.18 GiB | 17,889 MiB |
| <job-id> | t / 1 | 53 | 2:24:20 | 0 | <gpu-node> | 17.22 GiB | 17,929 MiB |
| <job-id> | t / 2 | 52 | 2:26:49 | 0 | <gpu-node> | 17.16 GiB | 17,869 MiB |
| <job-id> | t / 3 | 52 | 2:39:48 | 0 | <gpu-node> | 17.21 GiB | 17,911 MiB |
| <job-id> | nv / 0 | 150 | 4:07:09 | 0 | <gpu-node> | 19.60 GiB | 20,363 MiB |
| <job-id> | nv / 1 | 150 | 4:03:51 | 0 | <gpu-node> | 19.66 GiB | 20,423 MiB |

- **CPU gates before GPU:**
  - Dry run <job-id> FAILED on 10 unit tests. The test helper wrote into a copy of the read-only deploy; this was a test defect. It was fixed in commit `76816ee`.
  - Dry run <job-id> PASSED:
    - 240/240 tests;
    - plan integrity;
    - tokenizer pre-flight: longest test prompt 734 tokens, inside the 768-token memory gate;
    - shard crash and resume with 36/36 unique records;
    - the time-limit parser.
- **Every job:**
  - Model SHA-256 32/32 against upstream.
  - Gen-code hash `41b804c7…`, identical to B4/B5A.
  - Slurm TimeLimit equal to the protocol's.
  - Same node, same driver (595.71.05), SM clock at 1440 MHz throughout.
  - No watchdog trigger, OOM, timeout, error record or retry.
  - Model load 25–36 s.
- **Item accounting:**
  - n: 210/210 terminal records.
  - t: 210/210 terminal records.
  - 0 missing, 0 errored, 0 duplicates. The store refuses duplicate outcomes, and the analysis re-checked.
  - Local copies are byte-identical to Turing (SHA-256 of all 10 run files).
  - The run config hashes equal the frozen protocol hashes: n `39d4a019…`, t `e247ba15…`.
- **Throughput (MEASURED):**
  - **n, bs4:** 348,815 output tokens in 17,153 s of generation, 20.3 tok/s per GPU. Batch wall p50 262 s, max 599.8 s.
  - **t, bs1:** 332,992 tokens in 35,056 s, 9.5 tok/s. Item wall p50 141 s, max 443.1 s.
  - The worst t item (443 s) slightly exceeded the 440 s per-item assumption in the budget plan. The runner budget's slack absorbed it, but the bound was tight rather than conservative.
- **GPU-hours (MEASURED, sacct ElapsedRaw × 1 GPU):**
  - n: 4.81 h.
  - t: 9.82 h.
  - **Primary total 14.63 A30-h.** Pre-run worst case 37.17 h; pre-run expectation 22–28 h.
- nv (consistency, go-rule run): 8.18 h (<job-id> 4.12 h, <job-id> 4.06 h).
  - **B5B total 22.81 A30-h of the 42 h budget** (sacct `ElapsedRaw`, 8 jobs, all `COMPLETED 0:0`). CPU dry runs used no GPU.
  - nv: 300/300 terminal records, 0 errors or duplicates, local copy byte-identical to Turing. Its slowest bs4 batch took 602.5 s, 2.5 s over the 600 s per-batch assumption; the 6 h 40 min limit left about 2.5 h of slack. The budget assumption was tight, not conservative, and B5C timing allowances were set with this in mind.

## 2. Capability coverage

| Family | Status | Measured by |
|---|---|---|
| A Reasoning | **partial**: multi-step logic only | zebra puzzles (60 items, 5 difficulty levels), knights-and-knaves (40, 4 levels) |
| C Planning | **partial** | blocksworld (70, 5 levels), blocksworld failure-recovery (40, 4 levels) |
| B Coding | **BLOCKED** | no harness (datasets downloaded only) |
| D Evidence grounding | **BLOCKED** | no harness |
| E Tool-use readiness | **BLOCKED** | no harness |
| F Instruction following | **BLOCKED** | no harness |

## 3. Capability tables (MEASURED; canonical test items, strict scoring)

### Arm N: thinking off, greedy, 4096 tokens, bs4

| Task | n | Correct | Accuracy | Wilson 95% CI | Invalid | Truncated | Wrong (parsed) | Mean tokens |
|---|---|---|---|---|---|---|---|---|
| logic.knights | 40 | 39 | 97.5% | 87.1–99.6 | 2.5% | 2.5% | 0 | 1,537 |
| logic.zebra | 60 | 43 | 71.7% | 59.2–81.5 | 28.3% | 28.3% | 0 | 2,774 |
| planning.blocksworld | 70 | 67 | 95.7% | 88.1–98.5 | 1.4% | 1.4% | 2 | 1,250 |
| planning.blocksworld_recovery | 40 | 38 | 95.0% | 83.5–98.6 | 0.0% | 0.0% | 2 | 834 |

Status: COMPLETED 191, TRUNCATED 19, FAILED 0, SKIPPED 0.

### Arm T: thinking on (effort low), seeded sampling, 4096 tokens, bs1

| Task | n | Correct | Accuracy | Wilson 95% CI | Invalid | Truncated | Wrong (parsed) | Mean tokens |
|---|---|---|---|---|---|---|---|---|
| logic.knights | 40 | 40 | 100.0% | 91.2–100.0 | 0.0% | 0.0% | 0 | 1,501 |
| logic.zebra | 60 | 47 | 78.3% | 66.4–86.9 | 21.7% | 21.7% | 0 | 2,532 |
| planning.blocksworld | 70 | 67 | 95.7% | 88.1–98.5 | 1.4% | 1.4% | 2 | 1,344 |
| planning.blocksworld_recovery | 40 | 39 | 97.5% | 87.1–99.6 | 0.0% | 0.0% | 1 | 675 |

Status: COMPLETED 196, TRUNCATED 14, FAILED 0, SKIPPED 0.

### Families (macro-averaged over tasks; task-stratified bootstrap 95% CI, 10,000 resamples)

| Family | n | Arm N | Arm T | Δ (T − N), paired 95% CI |
|---|---|---|---|---|
| A Reasoning (logic) | 100 | 84.6% (78.3–90.8) | 89.2% (83.3–94.2) | +4.6 pp (−0.4 to +10.0) |
| C Planning | 110 | 95.4% (90.7–98.8) | 96.6% (92.7–99.3) | +1.3 pp (−3.7 to +6.4) |

No cross-family or overall score is reported, by design.

### Accuracy by difficulty level (correct / n; truncated in brackets)

| Task | Arm | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|
| zebra (3×3 → 5×5) | N | 12/12 | 12/12 | 9/12 (3) | 6/12 (6) | 4/12 (8) |
| | T | 12/12 | 12/12 | 10/12 (2) | 7/12 (5) | 6/12 (6) |
| knights (3 → 6 people) | N | 10/10 | 10/10 | 9/10 (1) | 10/10 | — |
| | T | 10/10 | 10/10 | 10/10 | 10/10 | — |
| blocksworld (3 → 7 blocks) | N | 14/14 | 14/14 | 14/14 | 13/14 | 12/14 (1) |
| | T | 14/14 | 14/14 | 14/14 | 11/14 (1) | 14/14 |
| recovery (4 → 7 blocks) | N | 9/10 | 9/10 | 10/10 | 10/10 | — |
| | T | 10/10 | 10/10 | 10/10 | 9/10 | — |

Plan optimality among valid plans: blocksworld 86.6% in both arms (58/67); recovery 94.7% (N) and 89.7% (T). Stale replay of the failed suffix in recovery: 0 in both arms.

## 4. Thinking vs non-thinking (paired, identical 210 items)

| Task | Acc N | Acc T | Δ | Paired bootstrap 95% CI | N-only correct | T-only correct | Exact McNemar p (Holm) |
|---|---|---|---|---|---|---|---|
| knights | 97.5% | 100.0% | +2.5 pp | 0.0 to +7.5 | 0 | 1 | 1.0 |
| zebra | 71.7% | 78.3% | +6.7 pp | −1.7 to +16.7 | 2 | 6 | 1.0 |
| blocksworld | 95.7% | 95.7% | 0.0 pp | −5.7 to +5.7 | 2 | 2 | 1.0 |
| recovery | 95.0% | 97.5% | +2.5 pp | −5.0 to +10.0 | 1 | 2 | 1.0 |

**Reading:**
- Thinking was never worse on average and was numerically better on three of four tasks: 11 items correct only with T against 5 only with N.
- **No difference is statistically established.** Every CI includes 0, and the Holm-adjusted p is 1.0 for every task (the largest raw effect is zebra's 6-vs-2 discordant split).
- With this n and these near-ceiling tasks, the experiment can resolve effects of about 10 pp on zebra and cannot resolve the 1–3 pp differences on the other tasks.

**Where the difference comes from: the token budget.**
- On the **188 items that neither arm truncated**, accuracy is **97.9% (N) vs 98.4% (T)**.
- Truncation: N 19/210 (9.0%, CI 5.9–13.7%); T 14/210 (6.7%, CI 4.0–10.9%). 11 items truncated in both arms.
- **T solved 8 of the 19 items N truncated**; N solved 3 of the 14 items T truncated.
- Thinking at `low` effort did not use more tokens than non-thinking (mean 1,586 vs 1,661 per item). It spent about 70% of its characters inside `<think>` (median 72%, p90 82%). It reached the answer more often within the same budget: it searched more efficiently, not longer.

## 5. Failure analysis

**Taxonomy across both arms (420 item-responses):**

| Failure class | N | T | Cause |
|---|---|---|---|
| Truncated, no final answer yet | 17 (`no_marker` ×17) | 13 (`no_answer` ×12 inside thinking; `no_marker` ×1) | output budget exhausted during genuine case analysis |
| Truncated while writing the final JSON | 2 (`parse_error`) | 1 (`parse_error`) | budget ran out mid-answer: the model had reached an answer |
| Wrong answer, parsed | 4 (all planning) | 3 (all planning) | model error (below) |
| Timeout, infrastructure error, missing | 0 | 0 | — |

1. **Zebra: no wrong answers, only unfinished ones.**
   - In both arms every zebra failure is a truncation.
   - Every zebra grid that was actually output was fully correct: cell accuracy 1.0, all clues satisfied.
   - Failures climb with grid size: N truncates 3/12 at L2, 6/12 at L3 and 8/12 at L4.
   - No truncated response is a repetition loop: 88–99% of lines are distinct, and 35–40 of the last 40 lines are distinct. They are exhaustive case splits ("If Purple is H1 …", "Subcase C1 is invalid because …").
   - The limitation is **search inefficiency under a fixed budget**, not a failure to apply clues correctly.
2. **Planning, N arm: precondition errors.**
   - In 3 of the 4 wrong plans the *first* action is illegal:
     - `pickup(F)` when F is on E (requires `unstack(F,E)`);
     - `pickup(A)` when A is on C;
     - `unstack(D,A)` when D is on the table.
   - The fourth (blocksworld L4/006) fails at step 6 on `pickup(D)` while D still has a block on it.
   - These are **state-tracking / operator-selection errors**: the model confuses `pickup` with `unstack`, or acts on a stale picture of the state. Two of the four are recovery items, where the current state differs from the original one.
3. **Planning, T arm: premature goal claims.**
   - Two of three wrong plans are legal but stop early:
     - blocksworld L3/000: 8 steps vs optimum 12;
     - recovery L3/009: 2 steps vs optimum 8.
   - The model asserted the goal was reached without verifying it.
   - The third (L3/008) is an illegal action at step 6.
   - Thinking had fewer illegal actions (1 vs 4) but showed a different error, unverified goal claims. With n = 4 and n = 3 this is a pattern to test, not an established effect.
4. **Knights:** a single failure, an N truncation at L2. Effectively at ceiling.
5. **Infrastructure failures:** none. No timeouts, errors, missing items or retries. All failures above are model behaviour under the frozen protocol, verified by re-simulating the parsed plans and by reading the truncated texts.

## 6. Truncation analysis

| | N | T |
|---|---|---|
| Truncated responses | 19 (9.0%) | 14 (6.7%) |
| of which zebra | 17 | 13 |
| of which scored correct | 0 | 0 |
| accuracy if every truncation is scored 0 (sensitivity) | identical to primary | identical to primary |
| T: truncated inside `<think>` / after it | — | 12 / 2 |

- The sensitivity analysis changes nothing, because no truncated response produced a valid answer.
- Truncation cost: if every truncated item had been answered at the untruncated accuracy (~98%), zebra would sit near 95%+ in both arms. That is an **upper bound, not a claim**: harder items may also be less likely to be solved.
- The 4096 cap is the binding constraint for zebra L2–L4 in both modes.

## 7. Statistical uncertainty: how to read the intervals

- **Per task:** Wilson 95% intervals for a proportion, valid near 0% and 100%, unlike the normal approximation. With n = 40–70 they are 10–25 pp wide. For example, knights' 97.5% only tells us the true rate is very likely above 87%.
- **Per family:** percentile bootstrap, resampling items within each task (10,000 times), so the macro average keeps its task weights.
- **Paired comparisons:**
  - Each item is answered by both arms, so only *discordant* items carry information about the difference. The exact McNemar test is a binomial test on those.
  - Holm adjustment controls false positives across the 4 tasks.
  - The paired bootstrap CI of Δ resamples items together.
- **What the uncertainty implies:**
  - Knights and blocksworld are near ceiling. They cannot show improvements from future training: a ceiling-limited task has almost no discordant pairs to detect.
  - Zebra L2–L4 (36 items, N 52.8%, T 63.9%) is the only part of this suite with real headroom.

## 8. Consistency and batch composition (run `nv`, MEASURED)

`nv` re-ran the 100 logic items (knights 40, zebra 60) with the arm-N configuration (greedy, bs4, 4096 tokens), plus two **meaning-preserving re-renderings** of each puzzle (renamed entities, reordered clues): 300 item-responses in total. It was scored with the frozen evaluator `ca21bd8b…` (deploy `code-76816ee`). `tools/b5b.py analyze` reported no problems, and the earlier n and t results were unchanged.

### 8.1 Batch composition: same items, same settings, different batch neighbours

| Measure | Value |
|---|---|
| Shared canonical items | 100 (all terminal in both runs) |
| Byte-identical response | **25 / 100** |
| Identical final answer | 91 / 100 |
| Same correctness | 91 / 100 (95% CI 83.8–95.2%) |
| Accuracy n → nv | 82.0% → 85.0% (n-only correct 3, nv-only correct 6; exact McNemar p = 0.51) |

- **Greedy decoding at bs4 is not batch-invariant.** Different batch neighbours change padding and kernel shapes, which change floating-point results. 75% of responses diverge somewhere, consistent with B5A's bs1-vs-bs4 finding.
- **The divergence rarely changes correctness, and when it does, it is through truncation.** 8 of the 9 discordant items are zebra or knights runs that hit the 4096-token cap in one run and finished in the other. One item (zebra L2/006) was correct in n and **wrong with a completed answer** in nv: the only genuine reasoning disagreement.
- **Implication:** a single greedy bs4 run has roughly ±3–6 pp run-to-run noise on zebra from this effect alone. Differences of that size between models or checkpoints are not evidence of improvement unless they replicate.

### 8.2 Robustness to re-rendering (complete 3-rendering groups)

| Task | Groups | All 3 correct | Same correctness across all 3 | Canonical acc. | Variant acc. |
|---|---|---|---|---|---|
| logic.knights | 40 | 40 (91.2–100%) | 40 | 100% | 100% |
| logic.zebra | 60 | 38 (50.7–74.4%) | 49 (70.1–89.4%) | 75.0% | 70.8% |

- Knights is fully robust to renaming and reordering.
- Zebra: 11 groups disagree across renderings. In **10 of them every wrong rendering was truncated**. Only 1 group (L2/006) contains a completed wrong answer. Variant accuracy (70.8%) is within noise of canonical accuracy (75.0%).
- **Conclusion:** we found no evidence that the model relies on surface form or memorized instances. Inconsistency is driven by how long the reasoning runs relative to the token cap, which in turn varies with rendering. This confirms §5–6: zebra's limitation is the inference budget, not knowledge.
- nv status counts: COMPLETED 251, TRUNCATED 49. Categories: correct 250, no answer marker 46 (all truncated), parse error 3 (all truncated), wrong answer 1.

## 9. Distillation readiness (recommendations, not started)

| Observation | Kind | Recommendation |
|---|---|---|
| Zebra failures are all budget exhaustion during long, valid case analysis | **inference/efficiency** limitation, not knowledge | Highest-value target. Distil *concise* constraint-propagation traces (prune cases early, then commit) from a teacher, so answers arrive within budget. Measure with the same 4096 cap. A larger budget would also "fix" it, but would not improve the model. |
| Planning precondition errors (`pickup` vs `unstack`, stale state) | **trainable** state-tracking skill | Teacher traces that restate the state after each action. Simulator-verified, so training data can be filtered for correctness. |
| Premature goal claims (T arm) | **trainable** verification habit | Traces ending with an explicit goal check against the simulator state. |
| Knights and easy blocksworld near 100% | ceiling | Not distillation targets. Too easy to measure progress; harder levels are needed first (benchmark work, not training). |
| Coding, grounding, tool use, instruction following | **unmeasured** | Cannot be prioritised for distillation until their benchmarks exist. Tool use and grounding are the families where tools/RAG rather than training would matter; that is a hypothesis to test, not a finding. |

- **Limitations caused by inference rather than knowledge:**
  - the token budget, which accounts for all zebra failures;
  - batch-shape numerics: different batch neighbours change 75% of greedy trajectories (§8.1), and correctness on 9 of 100 items, 8 of them through truncation;
  - NF4 quantization, untested against bf16 here.

## 10. Reproducibility manifest

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, NF4 (bnb 0.50.2), 32/32 SHA-256 verified per job |
| Chat template | sha256 `c3cf9e34…` |
| Suite | `ultron-bench-1.0-b1`, sha256 `9a0c21a3…`, test split, 210 canonical (+200 variants for nv); files byte-identical Mac ↔ Turing |
| Protocol | `configs/b5b/protocol.json`; config hashes n `39d4a019…`, t `e247ba15…`, nv `30bef023…` |
| Code | protocol commit `399d97d`; executed deploy `code-76816ee` (read-only); gen code `41b804c7…`; evaluator `ca21bd8b…` |
| Stack | torch 2.14.0+cu130, transformers 5.17.0, bitsandbytes 0.50.2, driver 595.71.05, env lock unchanged; `expandable_segments:True` |
| Hardware | 1× A30 24 GB per job, <gpu-node> for every job, 8 CPU, 64G |
| Raw outputs | `turing:~/scratch/ultron/runs/b5b/{n,t,nv}` (raw text + token IDs per item); job sidecars in `runs/b5b/jobs/`; local copy `runs/b5b/` (gitignored) |
| Re-score | `python3 -B -m ultron_eval.evaluate runs/b5b/<run> --suite <suite>`, then `python3 -B tools/b5b.py analyze --runs-root runs/b5b --suite <suite> --out <dir>` |

## 11. Limitations

1. Only 2 of 6 capability families, and only some of their sub-capabilities, are measured.
2. Arm T is thinking at `low` effort with a 4096 total budget: a lower bound on thinking-mode capability. 12 of 14 T truncations happened inside the thinking.
3. Single generation per item: T's seeded sampling gives one draw per item, so per-item T outcomes include sampling luck. Repeats were not run.
4. NF4 quantization; no bf16 reference.
5. Cross-node determinism untested; every job ran on <gpu-node>.
6. Generated puzzles are contamination-resistant as instances. Their genres (zebra, knights, PlanBench-style blocksworld) are familiar from training data, so format familiarity is not controlled.
7. Ceiling effects limit the suite's usefulness for measuring future gains outside zebra L2–L4.
