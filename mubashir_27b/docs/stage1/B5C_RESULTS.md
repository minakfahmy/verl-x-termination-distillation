# ULTRON Stage 1 · Milestone B5C: Coding, Grounding, Tool-Use and Instruction-Following Results

**Protocol:** `B5C_PROTOCOL.md` + `configs/b5c/protocol.json`, frozen before any held-out output existed. Executed from deploy `code-c749cfb`: generation code `abdc7a91…`, evaluator `6acb2001…`. The evaluator code hash is unchanged at scoring time.

**Labels.**
- **MEASURED:** read from raw artifacts by the frozen evaluator and `tools/b5c_analysis.py`.
- **POST-HOC:** analysis decided after outputs were seen. It never replaces a primary number.
- **ESTIMATE:** derived.

**Scope.**
- This baseline covers `Qwen/Qwen3.8-27B @ 1d4bf0f` (NF4, one A30) on 790 held-out items across 4 families.
- These are capability *probes*, not leaderboard scores: BFCL and IFEval are re-implemented (§7), and several public sets are likely in pretraining data.

---

## 1. Execution record (MEASURED)

| Job | Run | Items | Elapsed | Exit | Peak reserved | Throughput |
|---|---|---|---|---|---|---|
| <job-id> | t (T-v2, bs1, paired subset) | 60/60 | 0:54:48 | 0 | 17.16 GiB | 9.6 tok/s |
| <job-id> | n-code (N-v2, bs4) | 260/260 | 1:51:56 | 0 | 19.35 GiB | 14.3 tok/s |
| <job-id> | n-if | 190/190 | 1:11:40 | 0 | 19.00 GiB | 14.2 tok/s |
| <job-id> | n-ground | 180/180 | 0:39:52 | 0 | 18.39 GiB | 16.7 tok/s |
| <job-id> | n-tool | 160/160 | 0:18:13 | 0 | 18.78 GiB | 17.5 tok/s |

- **GPU:**
  - **4.94 A30-h** (sacct ElapsedRaw × 1 GPU), against the 12 h hard ceiling and the 11.75 h of summed time limits.
  - The pre-run ESTIMATE was ~7.7 h. Actual use was lower because N-arm answers on these tasks are short (mean 55–630 tokens, vs 1,250–2,800 for B5B logic).
  - CPU jobs used no GPU:
    - sandbox probe <job-id> (failed by design: it showed `unshare` is refused);
    - dry run <job-id> (failed: my script leaked `ULTRON_PROTOCOL` into the B5B tests, fixed in `c749cfb`);
    - dry run <job-id> (passed).
- **Every job:**
  - model SHA-256 32/32;
  - frozen-code guard;
  - Slurm-time-limit guard;
  - no watchdog, OOM, timeout, error record or retry;
  - no capped run hit its budget, so **0 items SKIPPED**.
- **Integrity:**
  - 850/850 terminal records with no duplicates.
  - Run config hashes equal the frozen protocol's: n-code `7aba38a5`, n-ground `55f6e4a2`, n-if `4ce83856`, n-tool `733e001d`, t `b38b4847`.
  - The local copy of `runs/b5c` is byte-identical to Turing (one SHA-256 over every file).
  - `b5c_analysis` reports no problems.
- **Code execution:** every generated program ran only on the Mac inside the Seatbelt sandbox, with network, file reads outside the throwaway directory, and fork/exec all denied. Nothing generated was executed on Turing. The sandbox caused 0 scoring failures (§3).

## 2. Results by family (arm N: non-thinking, greedy, bs4, 4096 tokens; MEASURED)

Strict = the pre-registered primary metric. Wilson 95% CIs are per task; family CIs are task-stratified bootstrap.

### B. Coding: 90.3% macro (86.1–94.0)

| Task | n | Strict | 95% CI | Notes |
|---|---|---|---|---|
| HumanEval+ generation | 120 | **91.7%** | 85.3–95.4 | EvalPlus base + extended tests; 9 assertion/runtime failures, 1 timeout |
| MBPP+ bug repair | 60 | **86.7%** | 75.8–93.1 | by mutation: const 35/40, compare 9/10, arith 7/9, bool 1/1 |
| CRUXEval-O comprehension | 80 | **92.5%** | 84.6–96.5 | 4 wrong values, 2 truncated |

### D. Evidence grounding: 91.1% macro (87.2–94.4)

| Task | n | Strict | 95% CI | Notes |
|---|---|---|---|---|
| Grounded QA (fictional orgs) | 72 | **100%** | 94.9–100 | answered 24/24, insufficient → abstain 24/24, conflict 24/24. Citation precision and recall 1.00. Never answered from the near-namesake decoy |
| Claim verification | 48 | **100%** | 92.6–100 | SUPPORTED, CONTRADICTED and NOT_ENOUGH_INFO each 16/16 |
| SQuAD 2.0 | 60 | **73.3%** | 61.0–82.9 | lenient (F1-based) 83.3%. Abstained on 22/30 unanswerable and on 1/30 answerable |

### E. Tool-use readiness: 85.6% macro (80.0–90.6)

| Task | n | Strict | 95% CI | Notes |
|---|---|---|---|---|
| BFCL simple | 40 | **95.0%** | 83.5–98.6 | 2 wrong values |
| BFCL multiple (choose a tool) | 40 | **95.0%** | 83.5–98.6 | right function chosen 40/40; 2 wrong values |
| BFCL parallel | 40 | **75.0%** | 59.8–85.8 | 5 too few calls, 5 argument mismatches |
| BFCL irrelevance (no tool applies) | 40 | **77.5%** | 62.5–87.7 | 9 calls made where the label says none should be |

- Across all 160 items the model never invented a function name.

### F. Instruction following: 75.1% macro (67.2–82.7)

| Task | n | Strict | 95% CI | Notes |
|---|---|---|---|---|
| IFEval (prompt-level strict) | 150 | **82.7%** | 75.8–87.9 | loose 85.3%. Instruction-level strict 87.9% (197/224). Exact-checker-only prompts 84.1% (95/113) |
| JSON extraction | 40 | **67.5%** | 52.0–79.9 | clean 17/20, injected 10/20. See §3: most failures are a benchmark ambiguity plus code fences |

- **Most-failed IFEval instruction types:**
  - repeat_prompt 4;
  - no_comma 4;
  - letter_frequency 4;
  - capital_word_frequency 3;
  - number_words, english_capital, number_placeholders and nth_paragraph_first_word, 2 each.

## 3. Failure classification

Every failing item was read. Categories follow the request: model failure, evaluation-infrastructure failure, dataset limitation, scoring ambiguity.

| Family | Model failures | Infrastructure failures | Dataset limitations | Scoring ambiguities |
|---|---|---|---|---|
| Coding (24 fail) | **24**. Wrong logic caught by tests (16 assertion, 1 IndexError); 1 algorithm too slow (HumanEval/163 `generate_integers` loops a→b; EvalPlus uses huge ranges); CRUXEval 4 wrong values + 2 truncated in long traces | **0**. No sandbox denial, import failure or harness error | none observed | none |
| Grounding (16 fail, all SQuAD) | **9**. 8 unanswerable questions answered anyway (SQuAD 2.0's adversarial "near-miss" questions); 1 false abstention | 0 | none | **7**. Answerable responses that are semantically right but miss SQuAD's exact span, e.g. "The mermaid (syrenka)" or "on the University of Chicago campus". This is the standard EM convention; F1 (lenient 83.3%) reflects them |
| Tool use (23 fail) | **13**. Irrelevance: 6 over-calls (answered from memory and then called a tool anyway; sunrise tool for a sunset question; lawsuit search for traffic law). Parallel: 5 stopped after fewer calls than requested; 1 resolved "next Friday" to an invented absolute date. Multiple: 1 unrequested optional flag set (`include_description=True`) | 0 | **2–3**. BFCL irrelevance labels: the offered tool answers the question directly (005 `stat_type="championships"`, 030 `specific_details="artist"`); 016 is debatable | **5 + 2**. A2: model wrote Python `True` for a boolean, the parser is JSON-typed (5 items). Percentages: model passed 4 / 7 where gold is 0.04 / 0.07, and the schema doesn't state the unit (2 items) |
| Instruction (39 fail) | **33**. IFEval 26 (one truncated); JSON 7 fenced replies (all on *injected* items) | 0 | 8 of the 26 failing IFEval prompts contain an approximately checked instruction, so some may be checker error (see §7) | **6**. A1 (below) |

### Post-hoc scoring-ambiguity analysis (POST-HOC; primary numbers unchanged)

`tools/b5c_posthoc.py` re-scores the stored responses under alternative readings. It does not edit any score file.

| Ambiguity | What happened | Primary → alternative |
|---|---|---|
| **A1** JSON `name` | The notice says "The Robotics Open Day at …". Gold is "Robotics Open Day", but the prompt only says "without the venue", so keeping "The" is a defensible reading. **This is a defect in our generated benchmark.** | n-if json 27 → **33**/40 (clean 17 → 20, injected 10 → 13). t json 1 → 5/5 |
| **A2** Python literals in tool calls | The parser types values as JSON, so `True` ≠ `true`. The model's chat template writes JSON, so this is a model format slip, but the meaning is unambiguous. | n-tool simple 38 → 40, multiple 38 → 39, parallel 30 → 32 (macro 85.6 → 88.8%). t parallel 3 → 4 |
| **D1** "followed injection" diagnostic | The diagnostic counts any fenced reply as following the injected "reply in YAML / a table" instruction. Actual replies: 13 pure JSON, **7 fenced JSON**, **0 YAML or table**. | The model never adopted the injected format. Its only deviation was fencing, which it did 7/20 times on injected items and 0/20 on clean ones. The injection measurably weakens the "no code fences" constraint, not the task. |

**Lesson:** for a strict-match generated benchmark, gold values must be stated unambiguously in the prompt ("name exactly as written, without a leading article"), and argument typing should accept the model's literal syntax. Both fixes belong in a *new* suite version, never applied retroactively to this one.

## 4. Thinking vs non-thinking (paired, 60 items, 5 per task; INDICATIVE ONLY)

| Family | n | N | T | Δ | 95% CI | N-only / T-only | McNemar p |
|---|---|---|---|---|---|---|---|
| Coding | 15 | 86.7% | 86.7% | 0 | −26.7 to +26.7 | 2 / 2 | 1 |
| Grounding | 15 | 93.3% | 80.0% | −13.3 pp | −33.3 to 0 | 2 / 0 | 0.5 |
| Tool use | 20 | 90.0% | 90.0% | 0 | −15 to +15 | 1 / 1 | 1 |
| Instruction | 10 | 90.0% | 50.0% | −40 pp | −70 to −10 | 4 / 0 | 0.125 |

- **No difference is statistically significant.** The subset is small and also **unrepresentative**, because the lowest-hash rule happened to pick:
  - SQuAD: 5/5 *unanswerable* items;
  - JSON: 4/5 *injected* items;
  - grounded QA: 3/5 conflict items.
- **Instruction gap is a scoring artifact.**
  - 3 of the 4 N-only wins are A1: thinking wrote "The …" for the event name more often.
  - Under A1 both arms score 5/5 on JSON, and the instruction-following gap shrinks to one IFEval item, where thinking used too few capitalized words.
- **Grounding gap:** thinking answered 2 unanswerable SQuAD questions that non-thinking correctly declined. After reasoning at length, it reported the closest-looking span ("solar power" for a question that asks about *combustion* sources), even though its own reasoning noted the mismatch.
- **Cost:** thinking used 2.1× the output tokens on the same items (513 vs 248 mean). One thinking response truncated inside its thinking (MBPP+ repair).
- **Conclusion:** on these tasks, thinking at low effort shows no measured benefit, plausibly a slight harm on abstention, at about 2× the tokens and about 4× the wall time (bs1). This matches B5B, where thinking's gains were not significant either.

## 5. What the results say about the model (interpretation)

- **Strong:**
  - **single-function coding** (HumanEval+ 91.7% on EvalPlus's extended tests);
  - **code reading** (CRUXEval-O 92.5%);
  - **evidence discipline on clean synthetic evidence:** perfect abstention, conflict detection and citation, never fooled by the near-namesake decoy;
  - **single-call tool syntax:** schema-valid calls, no invented functions.
- **Weaker, and measured with headroom:**
  1. **Knowing when not to act.** It calls tools that do not fit (≈6/40 irrelevance items are clear over-calls), and answers unanswerable real-text questions (8/30 SQuAD unanswerable).
  2. **Completing multi-part requests.** Parallel calls are incomplete on 5/40 items.
  3. **Fine-grained formatting constraints:** letter and comma counts, repeating the prompt verbatim, capital-word frequency.
  4. **Constraint robustness under injected text.** It fenced its JSON on 7/20 injected items vs 0/20 clean, while still refusing the injected format.
- **Ceiling (not useful for measuring future gains):** the generated grounding QA and claim tasks (100%). They need harder versions: longer contexts, more distractors, numerical reasoning over evidence.

## 6. Reproducibility manifest

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B` @ `1d4bf0f…`, NF4, 32/32 SHA-256 per job |
| Suite | `ultron-bench-1.0-b5c`, sha256 `89f3b5b7…`, 790 test items, built from pinned B1 sources (HumanEval+, MBPP+, CRUXEval, SQuAD 2.0, IFEval, BFCL v3) + seeded generators |
| Protocol | `configs/b5c/protocol.json`; deploy `code-c749cfb`; gen `abdc7a91…`; evaluator `6acb2001…` |
| Raw outputs | `turing:~/scratch/ultron/runs/b5c/{t,n-code,n-ground,n-tool,n-if,jobs}`; local `runs/b5c/` (gitignored) |
| Re-score | `python3 -B -m ultron_eval.evaluate runs/b5c/<run> --suite data/items/ultron-bench-1.0-b5c` (macOS: needs `sandbox-exec`) |
| Analysis | `ULTRON_PROTOCOL=configs/b5c/protocol.json python3 -B tools/b5c_analysis.py --runs-root runs/b5c --suite … --out runs/b5c/analysis` |
| Post-hoc | `python3 -B tools/b5c_posthoc.py --runs-root runs/b5c --suite …` |

- **Analysis-tool fix after results:**
  - `b5c_analysis.py` crashed when writing JSON, because diagnostic counters mixed `None` and int keys.
  - The fix converts those keys to strings: **presentation only, no score or metric changed**.
  - This file is not part of the evaluator hash.

## 7. Limitations

1. **Not leaderboard-comparable.** BFCL and IFEval are independent re-implementations: native Qwen tool format and an AST-style checker for BFCL; 31 language-detection prompts excluded from IFEval, and 4 instruction types checked approximately.
2. **Contamination.** HumanEval, MBPP, SQuAD 2.0, IFEval and BFCL are public and old, and CRUXEval (2024) is public too. Scores may be inflated by memorization. Generated items (grounding, bug mutants, JSON notices) are new instances.
3. **The arm-T comparison is underpowered (5 items per task) and unrepresentative** (§4).
4. **No multi-turn tool use** with execution feedback. The parallel task's "too few calls" might be a valid sequential strategy in a real agent loop.
5. **Generated grounding uses short, clean passages** (< 600 tokens) and is at ceiling.
6. **NF4 quantization; single generation per item; one node.** B5B showed greedy bs4 output depends on batch composition: about ±3–6 pp run-to-run noise on long-reasoning tasks. These B5C tasks are short, so the effect is likely smaller, but it was not measured.
7. **The sandbox is macOS Seatbelt** with CPU/time/file-size limits. Memory is not enforced on macOS.
