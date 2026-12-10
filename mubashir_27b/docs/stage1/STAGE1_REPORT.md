# ULTRON Stage 1: Consolidated Baseline Report

**Model:** `Qwen/Qwen3.8-27B @ 1d4bf0f` (Apache-2.0), NF4 4-bit (bitsandbytes), one A30 24 GB, HF transformers.

**Sources:**
- `B5B_RESULTS.md`: logic and planning, 210 items × 2 arms, plus 300-item consistency run.
- `B5C_RESULTS.md`: coding, grounding, tool use, instruction following; 790 items + 60 paired.
- Protocols `B5B_PROTOCOL.md` and `B5C_PROTOCOL.md`, frozen before any held-out output.

**Rule for this report:** it covers **only what was measured**. It contains no composite "intelligence" score, and no claim about a capability we did not test.

---

## 1. Capability map (MEASURED, arm N = non-thinking greedy unless stated)

| Family | Sub-capability | Benchmark (n) | Strict accuracy (95% CI) | Status |
|---|---|---|---|---|
| A Reasoning | multi-step logic (constraint satisfaction) | zebra puzzles (60) | 71.7% (59.2–81.5); thinking 78.3% | **headroom**: all failures are truncation at 4096 tokens |
| | truth-teller/liar deduction | knights & knaves (40) | 97.5% (87.1–99.6); thinking 100% | ceiling |
| C Planning | plan generation | blocksworld (70) | 95.7% (88.1–98.5) | near ceiling; precondition errors at L4 |
| | failure recovery / replanning | blocksworld recovery (40) | 95.0% (83.5–98.6) | near ceiling |
| B Coding | function synthesis | HumanEval+ (120) | 91.7% (85.3–95.4) | strong |
| | debugging | MBPP+ single-bug repair (60) | 86.7% (75.8–93.1) | strong |
| | code comprehension | CRUXEval-O (80) | 92.5% (84.6–96.5) | strong |
| D Grounding | answer only from evidence, cite, abstain, detect conflict, ignore decoys | generated QA (72) | 100% (94.9–100) | ceiling |
| | unsupported-claim detection | generated claims (48) | 100% (92.6–100) | ceiling |
| | abstention on real text | SQuAD 2.0 (60) | 73.3% (61.0–82.9); F1-lenient 83.3% | **headroom**: answers 8/30 unanswerable |
| E Tool use (simulated) | single call + arguments | BFCL simple (40) | 95.0% (83.5–98.6) | strong |
| | tool selection | BFCL multiple (40) | 95.0% (83.5–98.6) | strong |
| | multi-call requests | BFCL parallel (40) | 75.0% (59.8–85.8) | **headroom**: incomplete call sets |
| | no-tool / unavailable-tool recognition | BFCL irrelevance (40) | 77.5% (62.5–87.7) | **headroom**: over-calling |
| F Instruction following | verifiable multi-constraint prompts | IFEval (150) | 82.7% (75.8–87.9) | moderate |
| | structured output + injection robustness | generated JSON (40) | 67.5% (52.0–79.9); 82.5% under post-hoc A1 | benchmark ambiguity (see B5C §3) |

- **Not measured:** mathematics, long-context (> 2k tokens) grounding, multi-turn tool use with execution feedback, multi-file code, system-vs-user instruction priority, safety and refusal, multilingual, knowledge and QA.

## 2. Cross-cutting findings

1. **Thinking mode (low effort, 4096 total tokens) gave no significant gain anywhere.**
   - B5B (210 paired): 0 to +6.7 pp per task, Holm p = 1.
   - B5C (60 paired): 0 to −40 pp; the negative values are mostly a scoring ambiguity, and none is significant.
   - It costs ~2× the tokens and, at bs1, ~4× the wall time.
   - Thinking at higher effort or with a bigger budget was **not** tested.
2. **The dominant failure mode on hard reasoning is the token budget, not wrong reasoning.**
   - Every zebra failure, in both arms, is a truncation.
   - On the 188 items where neither arm truncated, accuracy is 97.9% vs 98.4%.
3. **Greedy decoding at bs4 is not batch-invariant.**
   - The same items with different batch neighbours gave byte-identical text on only 25/100 items, and the same correctness on 91/100.
   - 8 of the 9 flips are truncation flips, so a single run carries about ±3–6 pp noise on long-reasoning tasks.
4. **"Knowing when not to act" is the clearest trainable gap.** It shows as:
   - answering unanswerable real-text questions (8/30);
   - calling tools that do not fit (6 clear over-calls on 40 irrelevance items);
   - with thinking on, reporting a nearest-match span its own reasoning had flagged as mismatched.
5. **Format and robustness.**
   - Never adopted an injected output format (0/20).
   - Did drop a stated constraint under injection (code fences, 7/20 vs 0/20 clean).
   - No invented tool names in 160 BFCL items.
6. **Benchmarks at ceiling** (knights, easy blocksworld, generated grounding QA and claims) cannot measure future gains. They need harder versions before Stage 2 can use them as progress signals.

## 3. Evaluation-infrastructure lessons

| Issue | Where | What it taught |
|---|---|---|
| Gold value not stated unambiguously in the prompt (leading "The") | B5C JSON | Strict-match generated tasks must specify the exact expected surface form. Fix in a new suite version only. |
| Python `True` vs JSON `true` | B5C BFCL | Argument typing should accept literal syntax the model plausibly emits, decided **before** results. |
| BFCL irrelevance labels where the tool does answer the question (2–3/40) | dataset | Public datasets carry label noise; audit failing items, and report it, rather than "fix" scores. |
| Hash-chosen paired subset can be unrepresentative (5/5 unanswerable SQuAD) | B5C arm T | Stratify paired subsets by item kind. |
| Turing compute nodes refuse user namespaces | B5C coding | Score generated code off-cluster in an OS sandbox (Seatbelt); never execute it on shared HPC. |
| Diagnostic mislabel (fenced JSON counted as "followed injection") | B5C | Diagnostics need the same precision as scores; verify by reading failures. |
| Frozen code hashes refusing drifted code | B5B/B5C | Worked as designed: B5B was re-scored byte-identically under B5C's code, and the B5B protocol refused to run with new generation code. |

## 4. Resource use

| Milestone | A30 GPU-hours (sacct) |
|---|---|
| B4 pilot | 0.59 |
| B5A repeatability | 1.29 |
| B5B baseline (8 jobs) | 22.81 (budget 42) |
| B5C extension (5 jobs) | 4.94 (ceiling 12) |
| **Stage 1 total** | **≈ 29.6** |

- Peak device memory across all production jobs: 20,423 MiB of 24,576 (bs4, 4096-token generation).
- No OOM, watchdog trigger or retry.

## 5. Distillation readiness (recommendations; nothing started)

Ranked by expected value, with measured evidence and a proposed way to measure progress. A distillation target is worthwhile only if the gap is (a) real, not an artifact; (b) trainable from verifiable traces; and (c) measurable on an un-saturated held-out set.

| Rank | Target | Evidence | Training signal | Progress metric |
|---|---|---|---|---|
| 1 | **Concise constraint reasoning:** finish within budget | zebra L3–L4: 14/24 truncated (N) | teacher traces of constraint propagation that prune early, filtered by puzzle checker | zebra L2–L4 at the same 4096 cap; truncation rate |
| 2 | **Abstention and "don't act" calibration** | SQuAD 2.0 unanswerable 8/30 answered; 6 tool over-calls | contrastive pairs (answerable vs near-miss unanswerable; fitting vs non-fitting tool), with labels checked mechanically | SQuAD 2.0 unanswerable abstention at fixed answerable abstention; BFCL irrelevance; a fresh generated near-miss set |
| 3 | **Complete multi-part tool calls** | parallel 5/40 incomplete | teacher traces emitting all calls; AST-verified | BFCL parallel; a generated multi-request set |
| 4 | **Precise formatting constraints** | IFEval: letter frequency, no_comma, repeat_prompt, capital-word counts | programmatically verifiable constraint data (IFEval-style generators), filtered by the checkers | IFEval on held-out prompts; exact-checker subset |
| 5 | **State tracking in planning** | blocksworld precondition errors (`pickup` vs `unstack`) | simulator-verified traces that restate state | blocksworld L4+ (needs harder levels) |

- **Not recommended for distillation now:**
  - coding (strong; gains would need harder benchmarks first, e.g. multi-function or repository-level tasks);
  - generated grounding and knights (at ceiling);
  - thinking-mode training (no measured benefit at the tested effort).
- **Must precede any distillation:**
  - fix the B5C JSON benchmark ambiguity (new suite version);
  - stratify paired subsets;
  - build harder held-out versions of the saturated tasks;
  - fix the decontamination policy for teacher data (teacher traces must never include held-out items or near-duplicates).

## 6. Stage 2 recommendations

1. **Benchmark hardening first (CPU work):**
   - suite v1.1 with the A1/A2 fixes stated *before* any new outputs;
   - harder generated grounding (long context, numeric conflicts, more decoys);
   - zebra and blocksworld levels beyond L4;
   - kind-stratified T subsets.
2. **Decide the thinking question with a proper test:** effort `medium`/`high` and an 8–16k budget on zebra L2–L4 plus SQuAD unanswerable (paired, ≥ 60 items per cell). Measure gains against token cost.
3. **Measure the noise floor:** 3 repeats of N on a 100-item slice with shuffled batch composition. This gives the minimum detectable effect that every Stage 2 comparison must exceed.
4. **Teacher-data pipeline design** (no training yet): source, licensing, a verifier per task family, decontamination against all held-out suites, and a data card.
5. **Untested capabilities to add before claiming breadth:** multi-turn tool use with simulated execution feedback, long-context grounding, and system-prompt priority conflicts.

---

## 7. Education: how to read this evaluation

- **Why strict scoring plus a lenient column?**
  - The strict score answers "did the model do exactly what was asked?", which is what a downstream program needs.
  - The lenient column (F1, loose IFEval, recovered JSON) separates *formatting* failures from *knowledge* failures.
  - A large gap between them points at formatting or instruction problems, not capability.
- **Why Wilson intervals?**
  - With 40–120 items, a percentage is uncertain by ±5–15 pp.
  - Wilson intervals stay valid near 0% and 100%, where the textbook normal approximation gives impossible ranges.
  - Two results whose intervals overlap heavily should not be called different.
- **Why paired tests (McNemar)?**
  - When both arms answer the same items, only items where they *disagree* carry information about which is better.
  - McNemar's exact test asks whether those disagreements are lopsided beyond chance.
  - Holm's correction keeps the chance of any false "win" at 5% when many tasks are tested.
- **Why pre-registration?**
  - If prompts, parsers or thresholds can change after seeing held-out answers, the score measures the evaluator's tuning, not the model.
  - That is why ambiguities found afterwards (A1, A2) are reported as *post-hoc sensitivity* and the primary numbers stay as frozen.
- **Truncation is a result, not a crash.**
  - A response that hits the token cap is scored as unsuccessful and reported separately.
  - Re-running it with a bigger budget would quietly change the protocol.
  - Here, truncation turned out to be the main limitation on hard puzzles.
- **Why fictional entities for grounding?**
  - With a real fact, a correct answer might come from memory rather than the evidence.
  - Fictional organizations, plus a similarly named decoy, force the model to read and cite the provided passages.
- **Why a sandbox for generated code?** Generated code is untrusted. It ran with network, file reads outside a scratch directory, and process spawning all denied, under CPU and time limits, and never on the shared cluster.
- **Contamination caveat.** Public benchmarks (HumanEval, SQuAD, IFEval, BFCL) may have been seen during pretraining. High scores there are an upper bound. The generated tasks are the contamination-resistant counterpart.
