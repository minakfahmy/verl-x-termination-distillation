# ULTRON Stage 1: Progress Report

Updated: 2026-10-09 · Plan: `STAGE1_PLAN.md` (plan-v1) · Milestones: **B1 "Foundations" — COMPLETE** · **B2 "Run-and-score pipeline, CPU-validated" — COMPLETE** (details: `B2_EVAL_PIPELINE.md`) · **B3 "Real Qwen inference backend" — IMPLEMENTATION-COMPLETE ON CPU, not GPU-validated** (details: `B3_INFERENCE_BACKEND.md`)

| Phase | Status |
|---|---|
| A: read-only audit | Done (plan-v1) |
| **B1: foundations** | **Done.** See below |
| **B2: runner, fake backend, scoring integration, provenance, report, compare** | **Done (CPU only).** See §12 and `B2_EVAL_PIPELINE.md` |
| **B3: HF backend (NF4) + env-drift guard + pilot sbatch** | **Done on CPU (uncommitted).** See §14 and `B3_INFERENCE_BACKEND.md`. No GPU used. |
| Remaining families (A math/CSP/error-id, C DAG/calendar, D, E, F, static adapters) | Not started |
| D: GPU pilot | **Prepared (`slurm/pilot_gpu.sbatch`, `--test-only` validated, CPU dry run passed). Not authorized. Nothing was launched.** |
| E: full baseline | Not authorized |

Boundaries observed in B1:
- No GPU job. Both Slurm jobs requested `cpu=2, mem=4G` with no gres, and the logs show `gpus=none`.
- No model inference. No model or tokenizer was loaded.
- Nothing was written under `~/scratch/resume-ai`. The venv snapshot changed 0 files in the venv.
- No packages were installed anywhere.
- No existing file was overwritten. All writers open with `x` mode and refuse existing outputs.
- No private data was accessed.

---

## 1. Workspace

Turing: `~/scratch/ultron/` (= `/scratch/<user>/ultron`)

```
code/                 git-archive of ULTRON-Core HEAD (+ DEPLOYED_COMMIT); redeployed, never edited in place
data/raw/datasets-b1/ pinned public datasets (raw + derived JSONL); read-only (chmod a-w), re-verified on Turing
data/items/ultron-bench-1.0-b1/   frozen suite (dev/, test/, manifest.json); files 0444, dirs read-only
data/manifests/       model hash job output
env/                  shared-venv package snapshot
logs/  runs/
```

Local: `ULTRON-Core/` is a git repository on `main`. `data/items` and `data/raw` are git-ignored because they live in the workspace. Manifests are committed.

```
ultron_eval/  common.py (canonical JSON, seeds, JSONL) · tasks.py (registry) · build.py (suite builder)
              generators/{zebra,knights,blocksworld}.py · scorers/{extract,logic,planning}.py
tools/        verify_model.py · env_snapshot.py · fetch_datasets.py
slurm/        hash_model.sbatch · build_suite.sbatch       (CPU only)
configs/      suite/b1.json · datasets/b1.json · env.lock.json
data/         upstream/qwen3.8-27b-tree-1d4bf0f.json · manifests/{model-qwen3.8-27b,datasets-b1}.json
tests/        test_extract · test_logic · test_planning · test_suite   (stdlib unittest)
```

Runtime: the harness is **stdlib-only** and runs under Turing's system `/usr/bin/python3` (3.12.3). Phases B and C therefore have no dependency on the shared Resume AI venv. That venv is needed only for the Phase D GPU backend, as the plan intended.

## 2. Model integrity: VERIFIED

Slurm job <job-id> (CPU only, 2 CPU, 75 s wall) hashed every file of `/scratch/<user>/resume-ai/models/Qwen3.8-27B` read-only and compared each with the upstream HF tree for `Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`:

| Check | Result |
|---|---|
| Files upstream / local / matching | 32 / 32 / **32** |
| Missing / extra files | none / none (`.cache/` download metadata excluded) |
| Weights hashed | 55.59 GB (18 shards), SHA-256 equal to upstream LFS oid |
| Small files | git-blob SHA-1 equal to upstream oid; SHA-256 recorded |
| Cross-checks with plan §6 | chat template SHA-256 `c3cf9e34…`; shard-3 `2e1bf62c…` |

Record: `data/manifests/model-qwen3.8-27b.json`. Upstream tree snapshot: `data/upstream/qwen3.8-27b-tree-1d4bf0f.json` (sha256 `c2497af3…`).

## 3. Environment snapshot

`configs/env.lock.json` was produced by `tools/env_snapshot.py`. It reads `importlib.metadata` only, imports nothing, and ran with `-I -B`. Shared venv: Python 3.11.12 (spack), 82 packages, packages-hash `fcb09edb…`.

| torch | transformers | bitsandbytes | accelerate | tokenizers | hf-hub | numpy |
|---|---|---|---|---|---|---|
| 2.14.0 | 5.17.0 | 0.50.2 | 1.15.0 | 0.23.2 | 1.32.0 | 2.4.6 |

Absent: flash-linear-attention, causal-conv1d, vllm, lm-eval, pytest, jsonschema. This confirms the plan. The Phase D runner will compare this file field-by-field and abort on drift.

## 4. Dataset manifest

Downloaded on the Mac, pinned to exact HF revisions. Each file's size and hash were checked against the upstream tree before acceptance. Files were re-verified with SHA-256 on Turing (26/26 OK) and then made read-only. Parquet was converted to canonical JSONL on the Mac, so Turing never needs pyarrow. Full record: `data/manifests/datasets-b1.json`. Spec: `configs/datasets/b1.json`.

| Dataset @ revision | Records | License (verified) | Plan use |
|---|---|---|---|
| google/IFEval @966cd89 | 541 | Apache-2.0 | F |
| allenai/IFBench_test @2e8a48d | 300 | ODC-BY-1.0 (card body; no metadata tag) | F + harness anchor |
| evalplus/humanevalplus @d32357c | 164 | Apache-2.0 (HumanEval: MIT) | B |
| evalplus/mbppplus @b2d74c9 | 378 | Apache-2.0 (MBPP: CC-BY-4.0) | B |
| cruxeval-org/cruxeval @b96af04 | 800 | MIT | B |
| rajpurkar/squad_v2 @3ffb306 (validation only) | 11,873 (5,945 unanswerable) | CC-BY-SA-4.0 | D |
| gorilla-llm/BFCL @61fc060 (v3 simple/multiple/parallel/irrelevance + answers) | 400/200/200/240 | Apache-2.0 | E |
| MathArena/aime_2025 @c94da77 | 30 | **CC-BY-NC-SA-4.0** (non-commercial only) | A |

Total 32 MB. **Not downloaded**, with reasons recorded in the spec:
- LiveCodeBench: its last upstream update was 2025-06-05, so there are zero post-release problems, and it is 4.5 GB.
- Duplicate AIME copies, the SQuAD train split, and unused BFCL categories.

## 5. Benchmark generators (logic + block-stacking)

All items are procedurally generated from `seed_parts = (20261009, task, split, level, index, attempt)`, hashed with SHA-256 into a 64-bit `random.Random` seed. They are contamination-proof by construction.

**Zebra grids** (`logic.zebra`, ladder 3×3 → 5×5):
1. Sample a latent solution grid over 7 attribute pools with fresh vocabulary.
2. Add true clues of seven types (pos, notpos, same, diff, left, before, next), sampling the type by weight, until a permutation-search solver finds exactly one solution.
3. Greedily delete clues while uniqueness holds. The clue set is therefore **minimal**: removing any one clue makes the puzzle ambiguous (tested).

Values are listed alphabetically, so nothing leaks the solution order. Mean clue count rises 5 → 6.4 → 9.5 → 11.9 → 16 across the ladder.

**Knights and knaves** (`logic.knights`, 3–6 people):
- Each person makes one statement: an atom, and/or of atoms, same/different kind, or "exactly k of us are knights/knaves".
- Statements are resampled until brute force over 2^n assignments leaves exactly one consistent assignment.

**Blocksworld** (`planning.blocksworld`, 3–7 blocks):
- PlanBench 4-operator domain. Random initial state and a partial goal (the `on` facts of a random target).
- BFS gives the optimal length. Instances with optimum < block count are rejected as trivial.
- Mean optimum rises 5.3 → 7.0 → 7.9 → 9.9 → 10.9.

**Blocksworld recovery** (`planning.blocksworld_recovery`, 4–7 blocks):
- An optimal plan is executed up to a `stack`, which fails because the block falls to the table.
- The prompt gives the history, the failure and the current state. The model must replan from there.
- Replaying the stale plan is detected (`stale_replay`) and always fails.

**Consistency variants** (plan §3.A): every logic item also has 2 surface variants, with people renamed and premises reordered. The variants share a `group_id`, and gold is remapped. This gives 100 test logic items × 3 renderings, as the plan specifies.

### Frozen suite `ultron-bench-1.0-b1`

| Task | dev | test | (+ variants dev/test) |
|---|---|---|---|
| logic.zebra | 10 | 60 | 20 / 120 |
| logic.knights | 8 | 40 | 16 / 80 |
| planning.blocksworld | 10 | 70 | — |
| planning.blocksworld_recovery | 8 | 40 | — |

dev ≈ 14%, matching the plan's ~15%. Prompts are 0.6–2.7k characters.

`suite_sha256 = 9a0c21a3…0a9f`. It was built independently on macOS (Python 3.13.5) and in a Turing job <job-id> (Python 3.12.3): **identical suite hash**, so the item files are byte-identical across OS and Python version. Manifest: `data/manifests/suite-ultron-bench-1.0-b1.json`.

## 6. Deterministic scoring

Each scorer is a pure function `score(problem, gold, response) → dict`. No LLM judging is used.

- **Extraction protocol** (`scorers/extract.py`):
  - Thinking is removed: the text after the last `</think>` is kept, and an unclosed `<think>` counts as truncation, i.e. no answer.
  - The answer is the text after the **last** `FINAL ANSWER:` marker.
  - **Strict** (the primary score) requires the marker and exact syntax. It tolerates markdown bold around the marker and one code fence.
  - **Lenient** (a diagnostic, never merged into the primary score) needs no marker. It takes the last JSON object, or action tokens anywhere in the text.
- **Zebra**:
  - `score` = exact match of the full grid. Values are compared case- and whitespace-insensitively; the schema must be exact.
  - Diagnostics: `partial` (cell accuracy) and `constraints_ok` (fraction of clues satisfied, from an evaluator independent of the solver).
- **Knights**: `score` = exact match of all roles, plus `partial` and `constraints_ok` (statement consistency).
- **Blocksworld**:
  - A **STRIPS fact-set simulator** checks that preconditions ⊆ state, then applies (state − del) ∪ add, then tests goal ⊆ state.
  - It accepts *any* valid plan.
  - Optimality (`plan_length == optimal_length`), `first_failure`, `goal_reached` and `stale_replay` are reported separately and never folded into the score.
- **Independence**: the scorers share no code with the generators' solvers. The tests cross-validate the two:
  - brute-force zebra enumeration with the scorer's clue semantics;
  - 2^n knights enumeration with the scorer's evaluator;
  - IDDFS over the STRIPS simulator for BFS optimality.

## 7. CPU test results

61 stdlib `unittest` tests, in 4 modules:

| Module | Tests | What it covers |
|---|---|---|
| test_extract | 9 | Marker variants, last-marker-wins, thinking stripped, answer-only-in-thinking = no answer, truncated thinking, trailing prose fails strict, lenient fallback |
| test_logic | 18 | Determinism; uniqueness by independent brute force (zebra 3×3/3×4/4×3 and knights 2–6, 50 puzzles); minimality; no leak; variants are the same puzzle; scorer adversarial cases: swapped cells, wrong keys, missing house, extra attribute, duplicate values, no marker, garbage |
| test_planning | 15 | Reference plans valid at every size; BFS optimum = independent IDDFS optimum; recovery state follows from history + failure; illegal move that still reaches the goal → 0; precondition failures located; unknown block / stack(A,A); arity errors; numbered list = lenient-only; suboptimal-but-valid = 1 with `optimal=false`; stale replay → 0 |
| test_suite | 19 (11 on the mini suite + 8 more when `ULTRON_SUITE_DIR` is set) | On a mini suite **and on the real built suite**: manifest hashes, gold self-consistency (every item incl. variants scores 1.0), fixed wrong answer scores 0, dev ∩ test = ∅ (by id, structure and normalized prompt), no duplicates, item files contain no answers, variant linkage, read-only files, byte-identical rebuild, refuse-to-overwrite |

Results:
- macOS, Python 3.13.5: **61/61 OK** (8.2 s, including the full-suite checks on the Mac build).
- Turing (job <job-id>, CPU only, Python 3.12.3): **61/61 OK** (18.7 s), including the full-suite checks on the canonical workspace build. Job wall time was 4m27s.

## 8. Held-out protection

- Answers are written to separate `*.gold.jsonl` files and joined by `item_id` only at scoring time. A test asserts that item files contain no answer fields.
- dev and test use disjoint seed namespaces. The builder also deduplicates by problem *structure* across splits, building dev first, so the two splits are disjoint by content, not just by id.
- `heldout_policy` is recorded in the config and manifest: test gold may be read only by the scoring step of an approved Phase E run. Prompts and parsers are tuned on dev only and frozen through `prompt_version` before any test item reaches a model.
- On Turing the suite files are 0444 and the directories are read-only.
- Inherent limit: items are reproducible from public seeds and code, so anyone running `build.py` can regenerate gold. This is accepted for reproducibility. The protection is procedural: no development loop reads `test/`. Later training-data generation must use a different `global_seed` (plan Appendix).

## 9. Documented deviations from plan-v1

| # | Plan | B1 implementation | Justification |
|---|---|---|---|
| 1 | `configs/*.yaml` | JSON configs | Stdlib-only, so no PyYAML is needed on Turing's system Python. Content is unchanged. |
| 2 | Items carry their answers (implicit) | Items and gold split into separate files | Stronger held-out hygiene, as asked for in the B1 authorization. |
| 3 | §5 "fenced JSON fails strict" | Applies to the structured-output family only. Reasoning and planning strict mode tolerates one fence and a bold marker. | In families A and C the capability is the answer, not the formatting. Fence failures stay measured where they are the target (family F). |
| 4 | B: LiveCodeBench post-release problems | **No source exists.** The newest LCB lite is 2025-06-05. | Options for the coding milestone: drop "fresh generation", or replace it with generated algorithmic tasks. Decision deferred, not taken silently. |
| 5 | Knights sizes unspecified | 3–6 people | 2-person puzzles are nearly enumerable and duplicate heavily. 6 keeps brute force trivial. |
| 6 | Per-sub-capability n unspecified | Logic 100 test (+200 variants), planning 110 test | Fits within the family totals (A ≈ 300, C ≈ 250) and leaves room for the other sub-capabilities. |
| 7 | One CPU Slurm job | Two CPU jobs (hash 75 s; build + tests ~3 min), each ≤ 45 min, no GPU | Building and full-suite testing off the login node, per plan §8. |

## 10. What remains before GPU evaluation (Phase D)

> Status after B2: item 1 was delivered in B2 (§12), except `hf_nf4`, the env-drift check and `pilot.sbatch`, which move to B3 (§13).

1. **Inference infrastructure (not started):**
   - `runner.py`: shards, resumable by (item_hash, config_hash), login-node guard.
   - `backends/mock.py`; `backends/hf_nf4.py` (batched, left-padded, `enable_thinking` / `reasoning_effort` via the chat template, stop IDs 248044/248046).
   - An env-drift check against `configs/env.lock.json`.
   - `report.py`: Wilson and bootstrap CIs, plus separate `quality.json` and `perf.json`.
   - The mock end-to-end test (seeded 70% gold must be recovered ± CI).
   - `slurm/pilot.sbatch`.
2. **Remaining families (not started):**
   - A: math, CSP, error identification.
   - C: task DAG, calendar constraints.
   - D: all of grounding.
   - E: tool use. Needs a parser for Qwen's native XML tool calls and a BFCL adapter with AST match.
   - F: structured JSON and distractors.
   - Static adapters: IFEval and IFBench checkers to be vendored, with a dependency check (IFEval's checkers use `langdetect`/`nltk`, which may not be installable offline; UNKNOWN). Also EvalPlus, CRUX mutation, SQuAD and AIME.
3. **Code sandbox** for coding scoring (CPU Slurm only), with containment tests.
4. **Prompt freeze**: debug templates on dev outputs from the pilot, then bump `prompt_version`.

## 11. Recommended next milestone (as of B1; superseded by §13)

**B2 "Inference path, CPU-validated"** = item 1 above, tested end to end with the mock backend on the B1 dev split. Nothing runs on the GPU.

Rationale:
- The plan's largest engineering risk is throughput, where batching is UNKNOWN. Answering it needs only the backend, not all six families.
- With B2 done, a **reduced GPU pilot** on B1 dev items could measure load, memory, batched throughput and batch-invariance, plus real-output parse rates for two families. That would happen *before* building the remaining four families, and its result decides the scope cuts in plan §10.
- This narrows the pilot's data from "10 dev items × 6 families" to "2 families". That is a deviation that needs your approval when the pilot is requested.
- The remaining families (B3) can then be built with throughput already known.

Alternative, if you prefer the plan's original order: B2 = the remaining families and adapters, B3 = the inference path, then the pilot as specified.

---

## 12. Milestone B2: run-and-score pipeline (CPU-validated), 2026-10-09

Authorized scope: build and test CPU-only evaluation infrastructure, validated with fake-model responses. **Not done, per the boundaries:**
- no GPU job;
- no Qwen load or inference;
- no training or distillation;
- no change to B1 generators, scorers, builder, task registry, suite config or manifests (`git diff` on those paths is empty);
- nothing outside `ULTRON-Core/`.

**Delivered** (design, trade-offs and teaching material in `B2_EVAL_PIPELINE.md`):

| Deliverable | Where |
|---|---|
| Suite loading + validation (hashes, schema, versions, render check, gold join + self-check) | `ultron_eval/suite.py` |
| Model-independent backend contract; HF/vLLM registered but not implemented | `ultron_eval/backends/__init__.py` |
| Deterministic fake backend (10 outcome types, hard-kill and interrupt injection) | `ultron_eval/backends/fake.py` |
| Resumable runner (spec identity, static batches, shards, locks, retries, SIGTERM, held-out and login-node guards) | `ultron_eval/runner.py`, `store.py` |
| Provenance (spec + sessions: model, revision, dataset hash, item set, prompt versions, generation config, code hashes, git, host, Slurm, hardware) | `run.json`, `sessions.jsonl`, `provenance.py` |
| Scoring + report: per-task Wilson CIs; family macro + stratified bootstrap; failure taxonomy; invalid, timeout, error, missing and truncation rates; per level; variant consistency; perf kept separate | `ultron_eval/evaluate.py`, `stats.py` |
| Paired comparison (McNemar exact, paired bootstrap, Holm, identical-response rate) | `ultron_eval/compare.py` |
| Configs | `configs/models/{fake-oracle70,fake-mixed,qwen3.8-27b-nf4}.json`, `configs/gen/{N,T}.json` |

**Deviations from plan-v1, each with a justification:**

| # | Plan | B2 | Why |
|---|---|---|---|
| 8 | Logic n = "100 × 3 renderings" | Primary metrics use canonical items only; variants feed a separate consistency section | Variants are the same puzzle. Pooling them overstates precision by ~√3. |
| 9 | Resume key (item_hash, config_hash) | Run directory bound to one full spec; per-record `item_sha256`; resume refuses on any spec difference | The same guarantee, plus field-level diagnostics |
| 10 | `scores.jsonl` written by a separate scoring job | `evaluate` rebuilds all derived files atomically on every call | Double-counting becomes impossible, and scorer fixes re-score offline |
| 11 | `configs/*.yaml` | JSON | Same reason as deviation 1 (stdlib only) |
| 12 | Pilot uses `hf_nf4` in the same milestone | `hf_nf4` deferred to B3 | It cannot be validated without a GPU. A registered stub raises a clear error. |

**Test results (exact):**
- macOS, Python 3.13.5, with `ULTRON_SUITE_DIR` = a local rebuild of the frozen suite: `Ran 137 tests … OK` (~10.4 s), on 3 consecutive runs.
- Python 3.11.14: `Ran 137 tests … OK` (13.5 s).
- Without `ULTRON_SUITE_DIR`: 137 run, 8 skipped, OK.

| Module | Tests | Covers |
|---|---|---|
| B1 modules (extract, logic, planning, suite) | 61 | unchanged; all pass |
| test_suite_loader | 19 | Tampered file, manifest self-hash, expected-hash mismatch, missing field, wrong type, duplicate id, wrong split, prompt edited without a version bump, item and manifest version mismatch, unknown task, broken variant linkage, missing gold, orphan gold, malformed gold, inconsistent plan gold, gold that does not score 1.0 |
| test_runner | 29 | No-op resume (0 backend calls, file unchanged); one terminal record per item; same-session retry of transient errors; batch size changes identity but not outcomes; per-item seeds; **hard kill (exit 137) + resume == uninterrupted**; Ctrl-C; SIGTERM stop; torn tail; modified record; garbage line; duplicate terminal record; foreign item; generation, model, execution, selection and code mismatch; dataset mismatch (API + CLI); non-empty foreign dir; held-out approval; invalid configs; unimplemented GPU backend; login-node guard; live, remote, stale and forced locks; sharded == single; concurrent shard launch; backend exception; 4 kinds of contract violation |
| test_evaluate | 22 | Every outcome type exercised; **every item scores as its planned outcome**; categories partition n; canonical-only denominators; incomplete status; no composite; provenance fields; perf separation; oracle-70 recovered exactly and 0.7 inside every task CI; fake mix frequency; missing items stay in the denominator; full-text timeout still 0; thinking stripped; **two independent runs give byte-identical scores**; idempotent re-evaluation; evaluation refuses another suite or an edited `run.json`; torn tail tolerated; compare: self-comparison null, paired deltas, refuses another suite or item set, incomplete, unevaluated |
| test_stats | 6 | Wilson known values and the plan's ±5.5 pp at n = 300; bootstrap reproducibility and macro weighting; McNemar exact; Holm; paired bootstrap |

Mutation check: 10 safeguards were disabled one at a time in a scratch copy. Each made its targeted test fail.

**End-to-end on the real B1 suite** (local rebuild, `suite_sha256 9a0c21a3…0a9f` = Turing build):
- `fake-mixed` on dev (72 items) was hard-killed by injection after 40 records. `--resume` broke the stale lock and generated the remaining 42 attempt records: 69 terminal, 3 persistent errors exhausted.
- `evaluate` took 0.12 s and reported INCOMPLETE with the SYNTHETIC and DEV caveats.
- `fake-oracle70` on dev: complete, task accuracies 3/8, 6/10, 7/10, 4/8.
- `--split test` without approval was refused.
- `compare` refused the incomplete pair until `--allow-incomplete` was given. It then showed that dev-size paired CIs span about ±40 pp.

Run artifacts are in `runs/b2-validation/` (git-ignored, local only).

**Corrections to the B1 report:**
- The §7 per-module test counts were swapped: test_logic has 18 tests, and test_suite has 19 when the built suite is checked. The total of 61 was right.
- Every session in the B2 validation runs records `git.dirty = true`, because the B2 code was uncommitted when they ran.

## 13. Recommended next milestone

**B3, "GPU backend, CPU-testable parts"** (no GPU):
- `backends/hf_nf4.py` with stub-model unit tests;
- the env-drift guard against `configs/env.lock.json`;
- `slurm/pilot.sbatch` and `slurm/score_cpu.sbatch`.

**Then the Phase D pilot, which needs explicit approval:**
- Scope: 1×A30, ≤ 2 h, dev only (72 items over 2 families, a deviation from plan §9's 6 families).
- It measures load, a throughput/memory sweep, **batch invariance via `compare`**, and arm-T length and seed variance on 12 items.
- Full design: `B2_EVAL_PIPELINE.md` §9.
- Nothing has been launched.

---

## 14. Milestone B3: real Qwen inference backend (CPU-validated), 2026-10-09

Full design, education material, results and risks: `B3_INFERENCE_BACKEND.md`. Summary:

- **Backend `hf`:**
  - `backends/hf.py` holds the pure logic: config validation, chat formatting, token accounting, padding, continuation extraction, finish reasons, errors, integrity and provenance.
  - `backends/hf_torch.py` is the only torch import.
  - The B2 contract was kept. Its backward-compatible extensions: `Generation.meta`, `describe()`/`stats()`, `BackendFatalError`, an init-failure session with exit code 3, and `--limit-per-task` pilot sampling.
- **Hidden risk fixed:** with thinking on, Qwen's template opens `<think>` in the *prompt*. Stored text now includes that forced prefix, so a reply truncated inside its reasoning scores `no_answer`, not its draft answer. The scorers are unchanged.
- **Runner defect fixed:** a dead CUDA context used to burn every remaining item's attempts; it now stops the run, and resume completes it.
- **Quantization:** NF4 + double quant, bf16 compute, one explicit device, no offload.
  - Weights are 16.44 GiB (exact meta-model count), matching Resume AI's measured ~16.5 GiB.
  - The KV cache is only 64 KiB/token, because 16 of 64 layers are full attention.
  - The DeltaNet state is 148 MiB per sequence.
- **Tests:**
  - 188 CPU tests OK on py3.13 and py3.11 (B3 adds 50 and replaces 1 obsolete stub test).
  - 10/10 safeguard mutations caught.
  - CPU Slurm job <job-id> (real tokenizer, template and transformers; tiny same-architecture model): 26/26 checks, plus 185 unit tests in the locked venv.
  - CPU dry run of the pilot, job <job-id>: full control flow; model integrity 32/32 re-verified in 39 s.
- **Not done:** no GPU job, no real-weight load, no inference, no commit. The B1 deployment `~/scratch/ultron/code` is untouched. WIP snapshots are in `~/scratch/ultron/code-b3-wip*`.
- **Next:** commit B3 → redeploy → **Phase D pilot (needs approval):** 1× A30, 1h40 walltime (expected ~35–50 min), dev only, 8 + 8 + 4 items.

## 15. Milestone B4: first GPU pilot (Phase D), 2026-10-09

Details: `B4_GPU_PILOT.md`. Slurm job **<job-id>**: 1× A30, 35 min 11 s, all steps rc 0, code 66fa75d, dev split only, no training.

**Measured:**
- Model load: 4/4 loads, about 26 s each, 16.44 GiB.
- Model integrity: 32/32.
- Throughput: bs 1/2/4/8 at 8.3/18.2/29.1/47.9 tok/s, peak 16.9–19.7 GiB, no OOM.

**Arm N, 8 items:** bs1 and bs4 both scored 7/8, with 9.68 and 25.56 tok/s.
- **0/8 token-identical**, but 8/8 item scores agree.
- Divergence is batch-shape numerics (near-tie paraphrases, which also occur in unpadded rows), not a padding bug.
- One zebra L3 item was truncated at 2048 tokens in both runs.

**Arm T, 4 easy items:** 4/4, mean 1,135 tokens, no truncation.

**Cost estimates revised:** arm N about 13 GPU-h at bs1 (about 3 at bs8), arm T about 13.5 GPU-h.

**Next:** B5 = arm N at 4096 tokens plus a same-config repeatability and long-generation memory check (needs approval). The full baseline is not started.

## 16. Milestone B5A: repeatability and GPU memory validation, 2026-10-09 (CPU only)

Details: `B5A_REPEATABILITY.md`. **No GPU job submitted.** Local commits only:
- `2f1fca1`: B4 preservation.
- `ddf5b55`: B5A.
- `1966c71`: dry-run fix.

**Forensic review of B4.** All headline numbers reproduce from raw records, `sacct` included. Corrections:
- Arm T thinking share is **71%**, measured from token IDs (reported as ≈ 50%).
- The bs4 speed-up on identical work is **2.36×**: the 2.6× tok/s ratio compared runs that produced 12% different token counts.
- The 21.6 GiB bs8 × 4096 estimate double-counts prefill activations. Re-derived prediction: ≈ 20.4 GiB allocated, ≈ 21.1 GiB device.

**Hidden defects addressed:**
- The 900 s per-batch timeout would nearly bind at bs8 × 4096: N v2 sets 2400 s.
- Resume re-batching changes numerics: now detected.
- OOMs were retried at the same shape: B5A uses `--max-attempts 1`.

**Built:**
- `ultron_eval/repeat.py`: token / text / parsed-answer / correctness agreement; same-config, batch-size and budget kinds.
- `ultron_eval/memgate.py`: forced-worst-case gate, ≥ 1 GiB headroom.
- `hf_probe --pad-to`.
- `tools/b5a_report.py`: frozen manifest and mechanical acceptance criteria C1–C9.
- `configs/gen/N-v2.json` (4096 tokens).
- `slurm/b5a_gpu.sbatch`: priority-ordered, with a walltime skip guard. Generation code is byte-identical to B4 (`41b804c7…`), and the job refuses otherwise.

**Validation:**
- 228 tests OK (py3.13 / py3.11, working tree and `git archive` export; 0 skipped with the suite dir).
- 11/11 mutations caught.
- Turing CPU dry runs <job-id> and <job-id> (the second after the fix).
- `--test-only` OK.
- Deployed read-only to `~/scratch/ultron/code-1966c71`, 73/73 files identical.

**Next (needs approval):** the B5A GPU job, 1× A30, `--time=01:30:00`, expected ≈ 57 min (≈ 40 min lean). It covers:
- the bs8 × 4096 forced memory gate;
- a bs8 within-job repeat;
- an arm-T cross-job seeded repeat;
- a bs1 cross-job repeat.

Then fix the B5B configuration with the decision table in `B5A_REPEATABILITY.md` §7.

## 17. Milestone B5A: GPU experiment (job <job-id>), 2026-10-10

Full report: `B5A_GPU_RESULTS.md`. Raw: `turing:~/scratch/ultron/runs/b5a-<job-id>` (read-only) + local `runs/b5a-<job-id>/`.

- **Job:** <job-id> on <gpu-node> (same node as B4), 1 h 17 min 22 s, all steps rc 0, no step skipped, MaxRSS 39.7 GiB. Full profile (n1 included), submitted once by the user.
- **Criteria:** C1, C2 (at bs4), C3, C4, C5, C8, C9 PASS; C6 and C7 informative.
- **Memory:** the bs8 × 4096 forced gate FAILED (0.18 GiB headroom; reserved 22.92 GiB; device max 23,737 MiB). The allocator reserve grew to 2.04 GiB. bs4 passed (3.81 GiB). Production bs = 4 by the pre-registered fallback.
- **Repeatability:** bitwise identical within a job (bs4 8/8) and across jobs vs B4 (bs1 8/8, bs4 8/8, seeded arm T 4/4). bs1 vs bs4: tokens 0/8, answers and correctness 8/8 (n = 8, informative only).
- **Truncation:** zebra L3/001 hit 4096 in every arm-N run. It is genuine long reasoning, not a loop.
- **Cost (ESTIMATE):** arm N at bs4 ≈ 10–11 GPU-h (range 6–17; straggler-dominated); full baseline ≈ 24–41 GPU-h.
- **Recommended B5B (needs approval):** N v2 at bs4 + T v1 at bs1, same stack. Truncation policy is a user decision before any held-out run. B5B not started.

## 18. Milestone B5B: full logic-and-planning baseline, 2026-10-10 (COMPLETE)

Full report: `B5B_RESULTS.md`. Protocol: `B5B_PROTOCOL.md` (commit `399d97d`, executed from deploy `code-76816ee`).

- **Jobs:** <job-id> to <job-id> (n, t) and <job-id> to <job-id> (nv). All 8 completed with exit 0 on <gpu-node>. No OOM, watchdog trigger, retry, error or duplicate record.
- **GPU:** **22.81 A30-h of 42** (primary 14.63 h, nv 8.18 h; sacct ElapsedRaw).
- **Results:** logic & planning only.

  | Arm | Knights | Zebra | Blocksworld | Recovery |
  |---|---|---|---|---|
  | n | 97.5% | 71.7% | 95.7% | 95.0% |
  | t | 100% | 78.3% | 95.7% | 97.5% |

  - No thinking-vs-non-thinking difference is significant (Holm p = 1).
  - Every zebra failure is a truncation at 4096 tokens.
- **nv (consistency):**
  - n vs nv, same settings with different batch neighbours: byte-identical 25/100, same correctness 91/100. 8 of the 9 discordant items are truncation flips.
  - Re-rendering: knights fully consistent. Zebra: 10 of 11 inconsistent groups are truncation-driven.
- Coding, grounding, tool use and instruction following were BLOCKED in B5B and are covered in B5C.

## 19. Milestone B5C: coding, grounding, tool use, instruction following (COMPLETE)

- **Protocol:** `B5C_PROTOCOL.md` (frozen before any held-out output; commits `685e3d9`, `c749cfb`, `5575e86`). CPU dry run <job-id> passed.
- **GPU jobs:** <job-id> (t), <job-id> (n-code), <job-id> (n-if), <job-id> (n-ground), <job-id> (n-tool). Summed time limits 11.75 h, against a 12 h ceiling.
- **Code execution:** generated code is scored only on the Mac, in the Seatbelt sandbox. Turing cannot sandbox it (`unshare` is refused).
- **Executed 2026-10-10:**
  - All 5 jobs exited 0.
  - 850/850 terminal records, 0 skipped. Local copy byte-identical to Turing.
  - **4.94 A30-h** of the 12 h ceiling.
  - Report: `B5C_RESULTS.md`.
- **Results (arm N strict):**

  | Family | Macro | Task scores |
  |---|---|---|
  | Coding | 90.3% | HumanEval+ 91.7, MBPP+ repair 86.7, CRUXEval-O 92.5 |
  | Grounding | 91.1% | QA 100, claims 100, SQuAD 2.0 73.3 |
  | Tool use | 85.6% | simple 95, multiple 95, parallel 75, irrelevance 77.5 |
  | Instruction following | 75.1% | IFEval 82.7, JSON 67.5 |

  - Thinking vs non-thinking (60 paired items): no significant difference.
- **Post-hoc ambiguities** (`tools/b5c_posthoc.py`; primary unchanged):
  - **A1:** the JSON `name` leading "The".
  - **A2:** Python `True` in tool calls.
  - **D1:** the injection diagnostic counted fenced JSON as following the injection.
- **Analysis-tool fix after results:** None/int counter keys (presentation only).

## 20. Stage 1 consolidated report

`STAGE1_REPORT.md` covers:
- the capability map (only measured capabilities);
- cross-cutting findings;
- infrastructure lessons;
- GPU use (≈ 29.6 A30-h in Stage 1);
- distillation readiness;
- Stage 2 recommendations;
- education.

No training, distillation or agent work was started.
