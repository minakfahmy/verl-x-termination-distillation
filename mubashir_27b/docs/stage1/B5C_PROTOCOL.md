# ULTRON Stage 1 · Milestone B5C: Benchmark Design and Frozen Protocol (pre-registered)

**Status:** frozen 2026-10-10 before any B5C held-out item was sent to the model.
- Protocol: `configs/b5c/protocol.json`.
- Suite: `ultron-bench-1.0-b5c` (sha256 `89f3b5b7…`, config `configs/suite/b5c.json`).
- Code: commits `685e3d9` + `c749cfb` (deploy `code-c749cfb`). Generation code `abdc7a91…`, evaluator `6acb2001…`.
- Results go in `B5C_RESULTS.md`.

B5C adds the four families B5B marked BLOCKED: coding, evidence grounding, tool-use readiness and instruction following. It reuses the B5B runner, backend, store, shard script, provenance and statistics.

## 1. What each benchmark measures, and how it is scored

| Task (test n) | Source | Measures | Strict score (primary) |
|---|---|---|---|
| `code.humaneval_plus` (120) | HumanEval+ (EvalPlus, Apache-2.0), hash-sampled from 164 | writing a correct Python function from a docstring | the last code block is executed against EvalPlus base + extended tests in a sandbox; pass iff all tests pass |
| `code.debug_mbpp` (60) | MBPP+ reference solutions with **one injected bug** (AST mutation: comparison, ± operator, off-by-one constant, and/or, True/False) | finding and repairing a defect | repaired code passes all MBPP+ tests (sandbox). Every item's bug is verified to fail the tests, and every reference to pass them. |
| `code.cruxeval_o` (80) | CRUXEval (MIT), from 800 | code comprehension: predict a function's output | `ast.literal_eval(answer) == gold`; **nothing is executed** |
| `ground.qa` (72) | generated: fictional organizations, 4–6 numbered passages, always including a *near-namesake* organization that states a value for the asked fact | answering only from evidence; abstaining; recognizing conflicting evidence; citing sources; ignoring irrelevant evidence | JSON `{status, answer, citations}`. Status must be right; answered → exact value and exact citation set; conflict → both passages cited; insufficient → null answer. 24 items per kind. |
| `ground.claim` (48) | generated, same world | unsupported-claim detection | label SUPPORTED / CONTRADICTED / NOT_ENOUGH_INFO correct, with the exact citation set for the first two (16 per label) |
| `ground.squad2` (60) | SQuAD 2.0 dev (CC BY-SA 4.0), 30 answerable + 30 unanswerable | established anchor for abstention on real text | unanswerable → `null`; answerable → SQuAD-normalized exact match |
| `tool.bfcl_simple/multiple/parallel/irrelevance` (40 each) | BFCL v3 (Apache-2.0) | single call with arguments; choosing among tools; several calls in one turn; recognizing that no tool applies | native `<tool_call>` XML parsed. BFCL-style AST match: function name, required parameters, allowed values, no unknown parameters; parallel matched in any order; irrelevance correct iff no call is made. |
| `if.ifeval` (150) | IFEval (Apache-2.0), verbatim prompts | several simultaneous verifiable constraints (length, keywords, formats, case, punctuation, start/end) | IFEval prompt-level strict: every instruction satisfied (re-implemented checkers) |
| `if.json_struct` (40) | generated event notices; half contain an **injected contrary instruction** ("reply in YAML") | structured output and robustness to instructions hidden in data | the response is exactly one JSON object (no fence, no prose), with the right keys and types and every value correct |

**Why these scoring methods:**
- **Execution is the only reliable judge of code correctness.** Text similarity rewards plausible-looking wrong code, and EvalPlus's extended tests catch solutions that pass only the original handful of HumanEval tests.
- **Grounding uses fictional entities,** so the model cannot answer from memory. A correct answer must come from the passages, and gold labels are correct by construction. SQuAD 2.0 adds an established, human-written anchor.
- **Tool calls are judged structurally,** by name, arguments and types, not by wording.
- **IFEval's constraints are mechanically checkable,** so no LLM judge is used anywhere.

## 2. Pre-declared deviations and limitations

- **Code execution:**
  - Turing compute nodes refuse unprivileged user namespaces (probe job <job-id>: `unshare: Permission denied`), and no bubblewrap or firejail exists there. So **model-generated code is never executed on Turing.**
  - It is executed on the Mac in a macOS Seatbelt sandbox. The tests prove all of the following are denied:
    - reading or listing the user's files;
    - writing outside a throwaway directory;
    - network;
    - fork and exec of other programs.
  - Limits: CPU 60 s, file size 16 MB, wall-clock kill. The memory limit is not enforced by macOS; the wall/CPU limits bound runaway programs.
- **BFCL:**
  - Native tool format plus an independent re-implementation of the AST checker, so scores are **not leaderboard-comparable**.
  - 4 of 800 items whose own reference answer fails the checker are excluded (simple 3, multiple 1).
  - "Tool unavailable" is measured by the irrelevance category, where no offered tool can do the job. There is no separate generator.
- **IFEval:**
  - 31 prompts needing `language:response_language` are excluded (no langdetect on Turing).
  - Four instruction types use approximate checkers: english_capital/lowercase without the language check; sentence counting by regex; capital-word counting by regex.
  - The primary metric is reported together with the same metric on prompts that use only exact checkers.
- **Contamination:**
  - HumanEval, MBPP, SQuAD 2.0, IFEval and BFCL are public and old, and are likely seen in pretraining. Their scores can be inflated by memorization.
  - CRUXEval (2024) is also public.
  - The generated tasks (grounding, debugging mutants, structured notices) are new instances.
- **Not measured:** multi-turn tool use with execution feedback, long-context grounding (> 2k tokens), code beyond single functions, and instruction priority conflicts between system and user turns.

## 3. Inference configuration (unchanged from B5B)

- **Arm N:** `N-v2` (greedy, 4096 new tokens, thinking off), batch size 4, all 790 items, one run per family.
- **Arm T:** `T-v2` (thinking on, effort low, seeded sampling, 4096 total tokens), batch size 1, on a **paired subset**: the 5 test items per task with the lowest sha256(item_id), 60 items. Paired results are indicative only (n = 10–20 per family).
- **Tool items:** the item's tool list goes to the chat template's own `tools` argument (the model's trained format). All other prompts are byte-identical to B5B rendering; B5B was re-scored byte-identically with this code.
- **Prompt lengths** (real tokenizer, CPU dry run <job-id>): max 891 tokens. Six BFCL-multiple prompts exceed the 768-token length B5A's memory gate tested, by at most 110 tokens. By the B5A memory model that is ≤ 0.2 GiB extra at bs4, against 3.8 GiB headroom, and the device-memory watchdog (22,700 MiB) stays armed.
- **Truncation:** finish_reason `length` is never retried and is scored as-is (0 without a valid answer), and is reported separately.

## 4. Budget and execution

| Run | Items | Time limit | Expected (ESTIMATE) |
|---|---|---|---|
| n-code | 260 | 2 h 45 min | ~2.2 h |
| n-ground | 180 | 1 h 45 min | ~1.0 h |
| n-tool | 160 | 1 h 00 min | ~0.5 h |
| n-if | 190 | 2 h 15 min | ~1.5 h |
| t | 60 | 4 h 00 min | ~2.5 h |
| **Sum** | | **11.75 h ≤ 12 GPU-h ceiling** | ~7.7 h |

- Every job: model SHA-256 32/32, frozen-code guard, Slurm-time-limit guard, graceful stop at its budget, memory watchdog.
- **Pre-declared scope reduction:** a capped run stops after its batch in flight. Unrun items are SKIPPED and reported per task. Within a task the item order is a random hash order, but tasks run alphabetically, so a cut-off hits the last task(s) of a run.
- Jobs: <job-id> (t), <job-id> (n-code), <job-id> (n-if), <job-id> (n-ground), <job-id> (n-tool). Submitted after CPU dry run <job-id> passed; queued behind B5B's nv jobs.

## 5. Analysis plan (fixed now)

`tools/b5c_analysis.py`:
- **Per task:** planned and attempted items, correct, strict accuracy with Wilson 95% CI, lenient accuracy, invalid rate, truncation rate, and failure categories.
- **Per kind:** grounding kinds, SQuAD answerability, JSON clean/injected, mutation operator.
- **Family diagnostics:**
  - code: execution status, top error types;
  - grounding: status/label confusion, citation precision and recall, answering when the evidence does not answer;
  - tools: failure reasons, hallucinated functions;
  - IFEval: instruction-level strict/loose, exact-checker-only subset, per instruction type;
  - JSON: pure-JSON rate, fenced rate, followed-injection count.
- **Per family:** macro accuracy with a task-stratified bootstrap CI.
- **Paired T vs N per family:** exact McNemar and a paired bootstrap Δ.
- No cross-family composite.
