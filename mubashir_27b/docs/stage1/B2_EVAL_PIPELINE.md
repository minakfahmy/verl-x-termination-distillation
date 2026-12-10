# ULTRON Stage 1 · Milestone B2: Run-and-Score Pipeline (CPU-validated)

Status 2026-10-09: **complete on CPU.**
- No GPU job, no Qwen inference, no training and no distillation was run.
- Nothing outside `ULTRON-Core/` was touched.
- No B1 generator, scorer, builder, task registry, suite config or manifest changed: `git diff` on those paths is empty.
- The B1 suite was rebuilt locally into the git-ignored `data/items/` and reproduced the frozen hash `9a0c21a3…0a9f`.

---

## 1. Architecture in one picture

```
 configs/models/*.json ─┐   configs/gen/{N,T}.json ─┐
                        ▼                           ▼
 frozen suite ──► suite.py ──items──► runner.py ──Request──► backends/ (fake | hf_nf4* | vllm*)
 (manifest +      validate              │  ▲                       │
  items/gold)     (hashes, schema,      │  └──Generation (raw text, finish_reason)
                  versions, render)     ▼
                               runs/<id>/generations/*.jsonl   (append-only, checksummed)
                               runs/<id>/run.json              (frozen spec + config_hash)
                               runs/<id>/sessions.jsonl        (who/where/when, per invocation)
                                        │
 suite.py (gold, self-checked) ──► evaluate.py ──► eval/scores.jsonl · quality.json · perf.json · report.md
                                        │
                                   compare.py ──► paired deltas, McNemar, bootstrap CIs (run A vs run B)
                                                                         * designed, not implemented
```

| Module | Lines | Responsibility |
|---|---|---|
| `suite.py` | ~200 | Load and validate a frozen suite. Items and gold are read separately. |
| `backends/__init__.py` | ~70 | `Request`/`Generation`/`Backend` contract and backend registry |
| `backends/fake.py` | ~120 | Deterministic fake model with 10 outcome types and simulated crashes |
| `store.py` | ~105 | Append-only checksummed records, torn-tail repair, item-state folding |
| `runner.py` | ~400 | Spec/identity, locking, static batching, retries, signal handling, CLI |
| `evaluate.py` | ~400 | Scoring, failure taxonomy, CIs, quality/perf/markdown reports |
| `compare.py` | ~125 | Paired comparison of two evaluated runs |
| `stats.py` | ~85 | Wilson, stratified bootstrap, exact McNemar, paired bootstrap, Holm |
| `provenance.py` | ~70 | Code fingerprints, git state, host/Slurm capture |

Everything is still **stdlib-only**. It runs on Turing's system Python 3.12 and was tested here on 3.13 and 3.11.

### Design decisions and trade-offs

1. **Generation and scoring are separate steps; I kept the plan's choice deliberately.** The obvious "simpler" design scores inline as each response arrives. I rejected it for three reasons:
   - The GPU job would need test gold, which breaks the held-out policy.
   - A scorer bug would be baked into the stored results.
   - "No duplicate scoring" would need its own bookkeeping.

   With the split, scores are a pure function of (immutable raw text, gold, scorer version). `evaluate` rebuilds *all* derived files every time. Double-counting is impossible by construction, and fixing a scorer means re-scoring old runs offline with no GPU time. The cost is one extra command.
2. **Run identity is a full spec, not a hash of a few fields.**
   - `run.json` contains the suite hash and the exact item set (hash of every `(item_id, item_sha256)`), the complete model and generation configs, prompt versions, batch size, shard count, and the hash of the generation code.
   - On resume, the spec is rebuilt from the inputs. Any difference aborts and names the field, e.g. `generation.max_new_tokens`.
   - Trade-off: editing `runner.py` mid-run blocks resumption. That is intended, because otherwise half a run would come from different code.
3. **Static batches.**
   - Bitsandbytes/SDPA numerics depend on batch composition (plan §6). So the batch that item *i* lands in is fixed by `(sorted order, shard, batch_size)` and never by what already ran.
   - After a crash, only the unfinished members of a batch are re-sent. Every record logs `batch.{pass,index,size}`, so the rare composition change is auditable.
4. **The append-only JSONL with per-record checksums is the database.** I considered SQLite and rejected it:
   - its locking is unreliable on Turing's network filesystem;
   - it is binary, so not greppable;
   - it adds failure modes for no gain at ~3,000 items.
5. **Primary metrics use canonical items only.** This changes the plan, which counted 100 logic items "× 3 renderings":
   - Surface variants are the *same puzzle*. Pooling them would triple n while adding far less information, giving CIs about √3 too narrow.
   - Variants now feed a separate group-level consistency section.
6. **No cross-family composite.** The plan already said this. The report states the reason in place of an "overall" number.
7. **Wall-clock timeouts score 0 even with partial text; token-budget truncation is scored.** A timeout depends on hardware speed. Scoring its partial text would make the same model score differently on a slower node. The token budget is part of the frozen protocol, so it is hardware-independent.
8. **Not built:**
   - a plugin framework or YAML;
   - async/multiprocess scheduling (the GPU is the bottleneck, and one process per GPU is correct);
   - a database;
   - an HF backend that cannot be tested without a GPU (§9).

---

## 2. How the benchmark runner works

```bash
python3 -B -m ultron_eval.runner --suite data/items/ultron-bench-1.0-b1 \
    --model configs/models/fake-mixed.json --gen configs/gen/N.json \
    --split dev --out runs/b2-validation/mixed --batch-size 8
```

1. **Validate the suite** (`suite.py`). Every check exists because its failure would silently corrupt a result:
   - The manifest's self-hash is checked, and every file's SHA-256 and record count.
   - Item schema and types, split, suite name, id format, and variant linkage.
   - Generator/prompt versions equal the code's registry.
   - `render(problem) == prompt` under the current code. This catches a prompt template edited without bumping `prompt_version`.
2. **Build the spec.** Hash it to get `config_hash`, then create or verify `run.json`.
   - Creation is atomic: write a temp file, then `link()` it into place.
   - Two shards launched at the same instant therefore agree on one spec. Code review found one race here, and a test that races two processes found a second.
3. **Policy guards:**
   - The `test` split requires `--approve-heldout "<who/what approved>"`, which is stored in the spec.
   - GPU backends refuse to run without `SLURM_JOB_ID` (login-node guard).
4. **Lock the shard.** An `O_EXCL` lock file records host, pid and session.
   - A lock left by a dead process on the same host is broken automatically and the event is logged.
   - A lock from another host needs `--break-lock`.
5. **Fold existing records into item states:**
   - `completed`/`timeout` are terminal and never regenerated.
   - `error` is retried up to `--max-attempts` (default 3).
   - A torn final line from a crash is moved to `*.torn-N` and truncated off.
6. **Generate in static batches.** Each item gets a seed `derive_seed(gen.seed, item_id, arm)`, so sampling is independent of order, batch and shard. Records are appended and **fsync'd after every batch**. Later passes retry items that hit infrastructure errors in the same session.
7. **Write session events** at start and end: host, CPUs, memory, Python, Slurm env, git commit + dirty flag, code hash, hardware from the backend, and whether a lock was broken or a tail repaired.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | complete |
| 75 | incomplete, stopped, or complete with exhausted errors. Resume or inspect. |
| 2 | configuration or dataset error |

Sharding across 2 GPUs: `--shards 2 --shard 0` and `--shard 1`, which can run concurrently. The union is identical to an unsharded run (tested).

## 3. How inference connects to scoring

```
Request(item_id, task, prompt, seed, attempt)
   │  backend.generate(batch)        ← never sees gold; never scores
   ▼
Generation(item_id, finish_reason ∈ {stop,length,timeout,error}, text, token counts, error)
   │  runner: status = completed | timeout | error;  sealed record appended
   ▼
evaluate: completed → TASKS[task].score(problem, gold, text)  (the B1 scorers, unchanged)
          → category = correct | wrong_answer | invalid:{no_answer,no_marker,parse_error,schema_error}
          timeout → "timeout" (0) · errors exhausted → "error" (0) · never ran → "missing" (0)
```

Example: one real record from the validation run, with the response shortened:

```json
{"item_id": "logic.knights/dev/L0/000", "item_sha256": "883038f8…", "attempt": 1,
 "status": "completed", "finish_reason": "stop", "response": "Working through … FINAL ANSWER…",
 "seed": 11755046542835586028, "batch": {"pass": 0, "index": 0, "size": 8, "wall_s": 0.0002},
 "n_prompt_tokens": 115, "n_output_tokens": 16, "session": "20261009T142651-68779-9a606f",
 "t_end": "2026-10-09T18:26:51.571+00:00", "crc": "b30c6e828009115f", "v": 1}
```

And its counterpart for a truncated zebra item in `eval/scores.jsonl`:

```json
{"item_id": "logic.zebra/dev/L0/000", "category": "invalid:no_answer", "finish_reason": "length",
 "parse_status": "no_answer", "score": 0.0, "lenient_score": 0.0, "attempts": 1,
 "response_sha256": "6a06fce2…", "diagnostics": {"partial": 0.0, "constraints_ok": 0.0, …}}
```

The fake backend can produce all ten outcome types:
- correct, incorrect (well-formed but wrong), malformed, no_marker, truncated, unclosed-think, empty;
- timeout, transient error, persistent error;
- plus a hard kill (`os._exit(137)`) and a KeyboardInterrupt, both injected through environment variables.

A test checks that **every item's category equals the outcome the fake planned for it**. The pipeline is thereby validated against known ground truth, not just "it ran".

## 4. How interruption recovery works

| What happens | What is on disk | What the next invocation does |
|---|---|---|
| `kill -9` / node failure mid-generation | All earlier batches (fsync'd) and a stale lock | Breaks the stale lock (same host, dead pid) and re-sends only the unfinished items |
| Crash mid-`write()` | A torn final line | Moves the bytes to `*.torn-1`, truncates, regenerates that item |
| Slurm time limit (`SIGTERM`) | The current batch finishes and is written | Session ends `stopped` (exit 75); `--resume` continues |
| Ctrl-C (`KeyboardInterrupt`) | Completed batches; the in-flight batch is lost | Session ends `interrupted`; resume regenerates the lost batch |
| CUDA OOM / backend exception | `error` records for that batch | Retried in later passes, up to `max_attempts` |
| Backend returns wrong count, ids or reasons | `error` records naming `BackendContractViolation` | Retried; never trusted |
| Someone edits a record, or bit-rot | A checksum mismatch | **Refuses to run or evaluate.** Nothing is partially trusted. |
| A duplicate terminal record appears | Two outcomes for one item | **Refuses** with `duplicate outcome` |

Tested end to end: a subprocess is hard-killed inside batch 4 and then resumed. The final records equal those of an uninterrupted run, with session ids, timestamps and checksums excluded. The same check covers Ctrl-C, SIGTERM and torn tails.

## 5. Why experiment provenance matters

A future claim like "the distilled student closes 60% of the gap to the teacher on planning" is only true if the runs differ in the model and nothing else. Mismatches that silently break such a claim, and the B2 check that catches each:

| Hazard | Caught by |
|---|---|
| Student evaluated on a rebuilt suite with one generator fix | `suite.sha256` and `item_set_sha256` differ; `compare` refuses |
| Base run with `max_new_tokens=2048`, student run with 4096 | Listed under `differences`. A resume with a changed value is refused. |
| A scorer bug fixed between the two evaluations | `evaluator.code_sha256` differs; `compare` refuses. Re-evaluate both runs, which is cheap. |
| A prompt template edited "slightly" | `render(problem) ≠ prompt` → the suite is rejected |
| One half of a run on a different GPU type | `sessions[].hardware` → report caveat "MIXED HARDWARE" |
| Results from uncommitted code | `git.dirty = true` is recorded in every session |

Each result is traceable to the following, all in `quality.json["provenance"]`:
- model id and revision, plus the full model config (adapter and quantization fields for fine-tuned models);
- dataset name, hash and exact item set;
- prompt versions and chat-format id (for Qwen, the chat-template SHA-256);
- generation config, evaluator version and code hash, generation code hash;
- timestamps per session, and hardware/host/Slurm job per session.

Throughput lives only in `perf.json` and never feeds a capability number.

## 6. How the confidence intervals are calculated

**Per task: the Wilson 95% interval** (binary item scores, n = planned canonical items):

$$\text{centre} = \frac{\hat p + z^2/2n}{1 + z^2/n},\qquad
\text{half-width} = \frac{z\sqrt{\hat p(1-\hat p)/n + z^2/4n^2}}{1 + z^2/n},\qquad z = 1.96$$

Worked example from the real dev run (`fake-oracle70`, planning.blocksworld): k = 7 correct of n = 10.
- p̂ = 0.70 and z²/n = 0.384.
- centre = (0.70 + 0.192)/1.384 = **0.645**.
- half-width = 1.96·√(0.021 + 0.0096)/1.384 = **0.248**.
- The interval is **[39.7%, 89.2%]**.

The naive p̂ ± 1.96·√(p̂(1−p̂)/n) gives [41.6%, 98.4%]: wrongly symmetric, and it can exceed 100% at small n. Wilson stays inside [0, 1] and has near-nominal coverage at small n.

**Per family: the stratified bootstrap.**
1. Resample items *with replacement within each task*, keeping each task's size.
2. Recompute the macro-average.
3. Repeat 10,000 times with a fixed seed.
4. Take the 2.5th and 97.5th percentiles.

Stratifying keeps the macro weighting fixed, so a resample can never make knights count more than zebra.

**Comparing two models: a paired design.** Both runs use the same items.
- McNemar's exact test uses only the discordant pairs: b = items only A solved, c = items only B solved. Its p-value is 2·P(X ≤ min(b,c)) under X ~ Binomial(b+c, ½).
- The paired bootstrap resamples *items*, applying each resample to both runs at once.
- Holm adjustment corrects for testing several tasks.

What these intervals mean, and their limits:
- They quantify **item-sampling uncertainty**: how much the score would move on a fresh draw of items from the same generators.
- They do not include decoding randomness. Arm N is greedy, so it has none. Arm T samples, so the T-arm needs multiple seeds per item before a CI covers seed variance (pilot recommendation, §9).
- **Scale lesson from this run:** at dev n = 8–10 the half-width is about ±25 pp. Comparing the fake-oracle70 and fake-mixed runs gave a knights delta of +25 pp with paired CI [−50, +75] and Holm p = 1.0.
- The dev split therefore validates pipelines and prompts and **cannot** support capability claims. The report says so in its caveats.
- At test n = 40–70 per task, Wilson half-widths at p ≈ 0.6 are ±11–15 pp. Family macros are tighter.

## 7. How this supports ULTRON distillation

| Future step | What B2 already provides |
|---|---|
| Base vs QLoRA fine-tune | A new `configs/models/*.json` with an `adapter` field, then the same runner and `compare`. The paired McNemar test detects ~5 pp changes that unpaired CIs cannot. |
| Distilled student | Another model config, possibly another backend. The suite, scorers and report stay unchanged. |
| Teacher → student gap | Arm T (teacher thinking) vs arm N (student without thinking) on identical items. Distillation success = the N-arm family vector approaching the teacher's T-arm vector, read from `compare` deltas with CIs. |
| Training data from the teacher | Raw teacher outputs are kept verbatim with seeds. Verified-correct traces (`category == correct`) are the candidate SFT data. Training data must come from a **different `global_seed`** suite, never from test items (plan Appendix). |
| RL / preference optimization | The deterministic scorers are already pure functions of (problem, gold, response), so they can serve as reward functions. Lenient vs strict exposes format-reward hacking. |
| Regression gate for each ULTRON version | The same suite hash means comparable vectors over time. Changing the suite forces a new version, so old numbers are never silently re-scored. |

## 8. Failure modes found and assumptions challenged

1. **Variants counted as independent items.** The plan's "100 × 3" would have overstated precision by ~√3. Fixed: canonical-only primary metrics plus group-level consistency.
2. **Batch composition after resume.** Naive resumption re-batches the leftovers, so numerics differ from an uninterrupted run. Fixed: static batches.
3. **Timeouts as a hardware-dependent score.** Fixed: a timeout scores 0 and is reported as its own rate.
4. **Missing items silently dropping out of the denominator.** Fixed: the planned set is always the denominator, and the run is marked INCOMPLETE.
5. **Prompt drift without a version bump.** Fixed: `render(problem) == prompt` is checked at load time.
6. **Concurrent shard creation.** Two real races were fixed:
   - The losing shard crashed on `FileExistsError`. Found by code review.
   - The losing shard's "directory not empty" guard saw the winner's temp file. Found by the new race test, which failed about 1 in 8 full-suite runs before the fix and passed 40/40 after it.
7. **Non-reproducible score files.** The first draft linked scores to records through a checksum that included session and time. Fixed: link through a `response_sha256`.
8. **Under-specified provenance.** The first draft reported only selected model fields, so two different configs with one name and revision were indistinguishable. Fixed: the full config is recorded.
9. **Limit: gold self-check cannot catch a wrong but well-formed gold.** Scoring `gold_response(gold)` against the same gold always gives 1.0. This check catches scorer and format drift only. Wrong gold is caught by B1's independent-solver tests and frozen by the manifest hash.

Items 7 and 8 were caught by the reproducibility and comparison tests during development. The tests themselves were mutation-checked: each of 10 safeguards was disabled in a scratch copy (checksum, duplicate check, spec diff, terminal skip, torn-tail repair, persistence, retry, render check, held-out guard, stale-lock detection). Each mutation made its test fail.

## 9. Recommended GPU pilot design: **NOT LAUNCHED; requires explicit approval**

### Precondition milestone B3 (CPU work, no GPU; needs your go-ahead to start)

1. `backends/hf_nf4.py` implementing the §3 contract:
   - text-only `AutoModelForCausalLM`, NF4 double-quant with bf16 compute, `device_map={'':0}`, SDPA;
   - `apply_chat_template(enable_thinking, reasoning_effort)` with `system_prompt=None`;
   - left padding; stop ids 248044/248046;
   - `MaxTimeCriteria(timeout_s)` → `finish_reason="timeout"`;
   - CUDA OOM → per-item `error`, then retry at half batch, recorded;
   - prompt longer than the context budget → per-item `error`, never silently truncated;
   - `hardware()` → GPU name, memory, driver, CUDA, torch.
2. An env-drift guard: compare the running venv to `configs/env.lock.json` field by field and refuse to start on drift.
3. Unit tests of the backend's pure logic (padding, stop handling, finish-reason mapping, OOM split) against a stub model object. They run on CPU without torch weights.
4. `slurm/pilot.sbatch` and `slurm/score_cpu.sbatch`, using `--signal=TERM@120` so SIGTERM reaches the graceful-stop path.

### Pilot job (Phase D)

Allocation: `--account=$SBATCH_ACCOUNT --partition=$SBATCH_PARTITION --gres=gpu:a30:1 --cpus-per-task=8 --mem=64G --time=02:00:00`. One GPU, within the verified QOS.

| Step | Data | Purpose | Time box (ESTIMATED) |
|---|---|---|---|
| 1 | — | Load: wall time, RSS, GPU memory after load | 15 min |
| 2 | synthetic | Decode sweep at batch sizes {1, 4, 8, 16} × 256 new tokens: tok/s and peak memory | 15 min |
| 3 | 72 dev items, arm N, bs=1 | Reference run | 25 min |
| 4 | same items, arm N, bs=chosen | **Batch invariance** via `compare`: identical-response rate and McNemar | 10 min |
| 5 | 12 dev canonical items, arm T, bs=chosen, 2 seeds | Thinking-length distribution, truncation rate, seed variance | 45 min |
| 6 | CPU job | `evaluate` + `compare`; pilot report | 5 min |

Data scope: **dev only.** B1's dev split has 36 canonical items + 36 variants over the two implemented families. This is the "2 families" deviation from plan §9's "6 families" that `PROGRESS.md` flagged.

Abort and continue rules:
- Every step is a separate run directory, so a time-boxed stop (exit 75) costs nothing. Resume in a follow-up job only if approved.
- If parse rate on real outputs is about 0, the cause is a template or parser bug. Fix it on dev and bump `prompt_version`. That makes a new suite version if prompts change.

Success criteria:
- the model loads;
- strict parse rate is non-trivial on both families;
- the throughput curve and memory ceiling are recorded;
- batch-invariance is measured;
- the end-to-end report is produced.

Decision rule from plan §6: if the identical-final-answer rate is below ~98%, fix the batch size per run and report it as a limitation.

**The pilot produces no capability claims.** At n ≈ 10 per task the CIs are ±25 pp. Its outputs decide the batch size, the arm-T budget, and the scope cuts in plan §10.

---

## 10. Commands

```bash
# tests (B1 + B2): stdlib unittest; set ULTRON_SUITE_DIR to include checks on the real suite
ULTRON_SUITE_DIR=$PWD/data/items/ultron-bench-1.0-b1 python3 -B -m unittest discover -s tests -t .

# fake end-to-end run, evaluation and comparison on the real dev split
python3 -B -m ultron_eval.runner --suite data/items/ultron-bench-1.0-b1 \
    --model configs/models/fake-oracle70.json --gen configs/gen/N.json --split dev \
    --out runs/b2-validation/oracle70 --batch-size 8
python3 -B -m ultron_eval.runner --suite data/items/ultron-bench-1.0-b1 --resume runs/b2-validation/oracle70
python3 -B -m ultron_eval.evaluate runs/b2-validation/oracle70 --suite data/items/ultron-bench-1.0-b1
python3 -B -m ultron_eval.compare runs/b2-validation/oracle70 runs/b2-validation/mixed --allow-incomplete
```
