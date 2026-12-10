# Artifact classification of the ULTRON / VERL-X research code (2026-12-09)

This file records which of the owner's research files are public, which stay private, and why. It covers:

- every tracked file of the private research repository VERLX-Harness, branch `kd/p58-lead` (commit `557d3b8`, 1,958 files);
- the key code files of three later branches;
- three related repositories, at directory level.

No restricted content is quoted here. A per-path table of all private files is kept with the private academic copy.

## Classes

| Class | Meaning |
|---|---|
| **PUBLIC-ALREADY** | Already in the published release (`verlx/` was exported from `kd/p64-d2gate` on 2026-11-09, then reviewed). |
| **PUBLIC-NEW** | Owner research code, tests or job scripts, added here after sanitization. |
| **PRIVATE-ACADEMIC** | Legitimate research material that may go to the instructor in a private submission, but not to the public. |
| **RESTRICTED** | Must not leave custody, even privately: held-out or sealed evaluation items, K = 2 records, the signing log, credentials. |
| **NOT-RESEARCH** | Personal tooling, not a research output. |

## Counts

| Source | PUBLIC-ALREADY | PUBLIC-NEW | PRIVATE-ACADEMIC | RESTRICTED | NOT-RESEARCH |
|---|---|---|---|---|---|
| VERLX-Harness `kd/p58-lead` (1,958 files) | 104 | **85** | 1,402 | 367 (342 of them the held-out pool) | 0 |
| `kd/p81-d2pilot-PROPOSAL` (`251a6a5`): code files new or changed vs `kd/p58-lead` | 0 | 0 | 73 | 20 | 0 |
| `t081/phase2-b10-timeout` (`918fd01`): same scope | 0 | 0 | 147 | 21 | 0 |
| `kd/p78-b8-integ` (`52b167e`): same scope | 0 | 0 | 135 | 21 | 0 |
| ULTRON-Core (directory level) | Stage 1 harness (104 paths) | 0 | AIE-1.0 benchmark, Stage 2A/2B tooling and docs | see note | 0 |
| ULTRON-Research (directory level) | 0 | 0 | proposal sources, research memos | 0 | `.DS_Store` |
| ULTRON-Supervisor (directory level) | 0 | 0 | 0 | 0 | whole repository |

`kd/p78-b8-integ` holds `verlx_harness/kd/drivers.py` at the graded deploy. It is byte-identical to the `kd/p58-lead` copy, and it equals the public file except for one comment that the export reworded.

## Result for this tree

| | Before (published release) | After (this tree) |
|---|---|---|
| Files | 233 | 319 (318 + this file) |
| Python files | 163 | 214 |
| Test modules (`test_*.py`) | 44 | 56 |
| CPU tests run | 640 (289 + 11 + 340) | **801** (289 + 11 + 501) |
| Result | OK (13 skipped) | OK (13 skipped) |

## PUBLIC-NEW (85 files, all under `verlx/`)

### Rules for inclusion

- The file is the owner's own research code, test or job script.
- It imports no protocol module, private tool or private data at module level.
- Its research paths run without them. The only exceptions are two CPU self-test subcommands, `kd_drive.py smoke` and `kd_traces.py synthetic`.
- Its tests pass in this layout.

### Changes made on the way in

Only identifiers and two digests changed:
- job ids became `<job-id>`;
- node names became `<gpu-node>`;
- the `#SBATCH` account, partition and exclusion lines were removed;
- scratch paths became `${KD_SCRATCH}`;
- the held-out superset abbreviation became `<redacted>`;
- the frozen-config digest became `REDACTED-IN-PORTFOLIO-EXPORT`.

Details are in `verlx/PROVENANCE.md`.

**Harness modules (`verlx/verlx_harness/`)**

| File | Purpose |
|---|---|
| `p0.py` | CPU-only P0 qualification gate: runs authored fixtures (positive, negative, timeout, overflow, tampering, malformed) and checks the harness, not a model |
| `p1score.py` | P1 scoring of saved generations through the D0 parse → grade path; never executes model output |
| `devcheck.py` | D0 dev-item validation on authored responses, and P1 prompt export |
| `p3failure.py` | P3 attempt outcomes and failure-cause taxonomy (cause labels never change a denominator) |
| `p3forensics.py` | Reasoning-budget forensics over saved generation traces (loops, truncation inside `<think>`, drafts in reasoning) |
| `p3stats.py` | P3 statistics: deterministic stdlib bootstrap and exact tests, as specified by the P3 pre-registration |

**KD tools (`verlx/tools/`)**

| File | Purpose |
|---|---|
| `kd_drive.py` | Generation driver of the KD study: verified-pool rollouts, development evaluation, per-item outcomes; refuses every unsafe configuration before any model load |
| `kd_traces.py` | Student-trace pipeline: inputs, sliced rollouts, verification ledger, pilot candidates |
| `kd_dev_eval_items.py` | Deterministic selection of development-evaluation items from public CodeContests statements |
| `kd_dev_resume.py` | Resumable one-item-per-job wrapper around `kd_drive.py eval --development` (proposed, never approved) |
| `kd_lineage.py` | Training-side data lineage manifest; refuses held-out-looking inputs |
| `kd_pilot_split.py` | Fit / dev / sentinel split for the calibration pilot from screened rows |
| `kd_sg2_plan.py` | SG-2 student-trace generation plan (CPU; never reads hidden tests) |
| `kd_sg2_sizing.py` | Monte Carlo sizing of SG-2 against the pilot split |
| `lcb_parity.py` | Parity check of the sandbox-split LCB grader against the official checker |

**Benchmark, frontier-comparison and systems tools (`verlx/tools/`)**

| File | Purpose |
|---|---|
| `p2_grade.py` | Executable grading of saved P2 generations (refuses unless the Apptainer sandbox is qualified) |
| `p2_diag_regrade.py` | Diagnostic (non-official) re-grade: lenient parsing, coverage, replay |
| `p2_static_validate.py` | Static validation of generations; never executes model output |
| `p3_analyze.py` | P3 analysis over graded results (per category, tier and cause) |
| `p3_budget_forensics.py` | CLI for the reasoning-budget forensics on the calibration traces |
| `p3inf_analyze.py`, `p3inf1b_analyze.py` | Inference-experiment analyses (stage 1 and 1b) on the dev calibration prompts |
| `p3inf_merge_shards.py` | Merges sharded `hf_continue` outputs with identity and completeness checks |
| `p3inf_probe.py` | GPU probe of cache correctness, memory and speed of the inference path |
| `frontier_run.py`, `frontier_cli_run.py` | Isolated frontier-model contestant runners (API and CLI); every attempt isolated, never billed to an API key |
| `frontier_retry_report.py` | Provider retry and missingness report for frontier runs |
| `gpuperf_bench.py`, `gpuperf_compare.py` | Batched inference throughput of the 27B student, and correctness comparison of two environments |
| `sdgen_bench.py`, `sdgen_compute_model.py`, `sdgen_scope_model.py` | Self-distillation generation benchmark, compute model and scope options for the study design |
| `swepro_qual.py`, `swepro_pilot.py`, `swepro_scan.py`, `swepro_decode_speed.py` | SWE-bench Pro sandbox qualification, 3-instance agent pilot, eligibility scan, long-context throughput |

**Tests (`verlx/tests/`, 12 modules, 161 tests):**
- `test_frontier_cli_run`, `test_gpuperf_batched`, `test_graders_data`, `test_hf_prefill`;
- `test_kd_drive_eval`, `test_kd_lineage`, `test_kd_pilot_split`, `test_kd_sg2_extend_sizing`;
- `test_kd_sg2_plan`, `test_kd_traces_interim`, `test_kdloss`, `test_sdgen`.

**Third party:** `tests/lcb_official/official_lcb_testing_util.py`, the verbatim LiveCodeBench checker, with its MIT `LICENSE`. `lcb_parity.py` uses it.

**Job scripts (`verlx/slurm/`, 35 files).**
- The shared preflight `kd_common.sh`.
- KD: `kd_drive_eval`, `kd_drive_dev_eval`, `kd_drive_dev_eval_resumable`, `kd_traces_gen`, `kd_p2p_check`, `kd_make_seqs_v2`, `kd_make_seqs_v3`, `kd_cputest`.
- Benchmarks: `p1_pilot`, `p2_gen`, `p2_grade_cpu`, `p2_diag_cpu`, `p3cal_gen`, `p3cal_grade_cpu`, `p3inf_gen`, `p3inf1b_gen`, `p3inf_probe`.
- SD-gen and throughput: `sdgen_bench`, `sdgen_cputest`, `gpuperf_bench`, `gpuperf_kernel_build`.
- SWE-bench Pro: eleven `swepro_*` scripts.
- `cpu_shim/` (two empty import shims).

## PUBLIC-ALREADY

These 104 `kd/p58-lead` paths are already in `verlx/`. The reviewed export version, from `kd/p64-d2gate` with its sanitizations, is kept, and the `kd/p58-lead` copy was not used. The Stage 1 harness (`ultron_eval/`, `tests/`, `tools/`, `configs/`, `data/manifests/`, `slurm/`, `docs/stage1/`) comes from ULTRON-Core and is unchanged.

## PRIVATE-ACADEMIC

Every group below can go to the instructor through the private submission. That copy excludes only RESTRICTED items.

| Group | What it contains | Why not public | Sanitized public version possible? |
|---|---|---|---|
| **Protocol modules**: `kd/a4release`, `calibration`, `calpilot`, `c4check`, `qualv2`, `qualv3` | Registered-study rules: A4 release rule, λ calibration, teacher qualification v2/v3, C4 re-check | They encode sealed rule digests, and the owner decided they stay private | No. The rules are digest-bound. Only possible if the owner reclassifies them after K = 2 closes |
| **Protocol-dependent modules**: `kd/analysis` (decision rules), `probes`, `layerdiag`, `trainpilot`, `smoke` | Decision and reading rules, calibration probes, layer diagnostics, training pilot, CPU pipeline smoke | Each carries or imports a sealed rule digest | No, same condition |
| **GPU entry points and tools that need them**: `kd_train`, `kd_teacher`, `kd_teacher_qualv2/3/layerdiag`, `kd_pilot`, `kd_calpilot`, `kd_trainpilot`, `kd_a4release`, `kd_eval`, `kd_cadence_bench`, `kd_split_diag` | Training, teacher scoring, qualification, report builder | Their main research path calls a protocol module. For example, `kd_train` enforces the calibration-rule digest and teacher `score` requires the v3 qualification. Making the import optional would change research behaviour | No |
| `kd_h4`, `kd_screen_inputs`, `kd_data_manifest` | H4 readiness data, input screening, data manifest | One core step needs a private tool (`kd_pilot` helpers, `kd_teacher.read_seqs`) | Yes, if those helpers move into a public module (a code change needing the owner's sign-off) |
| `kd_data_audit` | Read-only data integrity audit | Hard-codes the held-out superset digest and hidden-material digests | No |
| `verlx_harness/p3blueprint.py`, `tools/p3_blueprint.py`; `tools/p3inf_plan.py`, `p3inf1b_plan.py` | P3 slot blueprint; inference-experiment planners | Job ids sit inside digest-bound blueprint content, or are used as data that is checked against run records. Removing them would change outputs | Yes (blueprint regenerated, or ids passed as arguments) |
| **Evaluation item sources and builders**: `tools/v3items/*` (except the confirmation-pool file), `tools/p2items/*`, `tools/build_*` | Dev benchmark items with hidden checks; fixture and item builders | Publishing items contaminates the benchmark | No |
| **Confirmation-pool tooling**: `tools/p3conf_*`, `p3_custody`, `p3_canary_scan`, `p3cal_export`, `p3cal_sync_hidden`, `lcb_adapter` | Pool export, draw, custody, canary scan, hidden-test sync | Pool-specific. Canary strings are secret by design | No |
| **Tests**: 83 test modules, plus 2 real-data helpers | Unit and integration tests of the private modules above | They need a protocol module, a private tool or private data (dev fixtures, P2/P3 runs, frozen config, dated records). Some (`test_kd_dev_resume`, `test_kd_p58_eval`) assert on site identifiers, and editing assertions is not allowed | No, they cannot pass without that material |
| One P3 runner review test module | Runner review tests | Passes without private data, but it was generated by a third-party AI reviewer, and a provider-terms check (November report) is outstanding | Yes, after that check |
| `tests/lcb_fixture/` | Synthetic LCB-format fixture (no LiveCodeBench content) | Used only by private tests | Yes |
| **Data and run records**: `fixtures/dev`, `fixtures/p0`, `p1/`, `p2/`, `p3/`, `p3cal/`, `p3inf/`, `gpuperf/`, `sandbox/records/`, `p3conf/FROZEN_CONFIG_C4096.json` | Dev and P0 fixtures with hidden tests (not held-out), prompts, model outputs (including frontier-model outputs), grades, manifests, GPU and sandbox records | Evaluation items; job ids, node and host details; frozen-config digest | Partial: aggregate results and summaries only |
| **Dated evidence**: `docs/kd_phase5_*`, `docs/kd_readiness_*` | Logs, manifests, job outputs and selection or simulation scripts | Job ids, hosts, held-out-related digests, internal references | Partial |
| **Internal documents**: `docs/*.md` | Planning and run reports, protocols and pre-registrations, GPU ledgers, review records | Internal references, job ids; reviews are private | Yes for planning and protocol docs (by rewriting); no for reviews |
| **Private job scripts**: 30 `slurm/` files | Launchers for the private tools (teacher, training, calibration, the `kd_pilot` leakcheck in grading and pool jobs, confirmation-pool generation), plus their hyper-parameter and exclusion files | Their tools are private | Yes, sanitized like the public ones, once their tools are public |
| `verlx_harness/kd/pins/flashnext_fp8_inventory.json.gz` | Teacher tensor inventory (430 KB) | Size; only a private test used it | Yes |
| **Later branches** (`251a6a5`, `918fd01`, `52b167e`): research launchers, sealed-evaluation, custody and K = 2 code paths, D2-pilot research launcher, draw and grading tooling, their tests and job scripts | Registered-study and custody machinery after 2026-11-10 | Sealed digests and custody code paths; they import protocol modules | No |
| Later branches: `kd/pilot_arms.py` and the D2-pilot / timeout evaluation wrappers | Exploratory D2-pilot evaluation path | They import only public modules. But they are pinned to that branch's job scripts and file digests, and their tests need `sealed_eval`, `smoke` and the frozen config, so they could not be shown to work in this layout | Yes, together with that branch's job scripts |
| **ULTRON-Core**: `benchmarks/ultron-aie-1.0/`, `ultron_eval/aie/`, `tools/aie_*`, `docs/stage2a/`, `docs/stage2b/` | AIE-1.0 benchmark tasks with hidden tests; Stage 2B work in progress | Evaluation items; work not accepted | Code: yes, after file-level review. Tasks: no |
| **ULTRON-Research** | CS541 proposal sources and research memos | Course submission and planning material | Partial |

## RESTRICTED (never leaves custody; not in the private copy either)

| Item | Count | Why |
|---|---|---|
| Held-out P3 confirmation pool (items, oracles, reviews) | 342 files | Held-out evaluation items. File names carry item ids, so the folder is listed only as one entry |
| Pool definition, sealed draw-seed commitment, the pool's item-source module | 3 | Held-out pool definition and sealed seed. Not opened |
| Oracle and review tests of pool items (18), and one tooling test that embeds a pool item id | 19 | Embed or load held-out pool content. Not opened, except for an id-pattern count |
| Held-out selection procedure | 1 | Lists the held-out candidate pool and the proposed draw. Only its key structure was read |
| K = 2 checkpoint manifest (on `kd/p58-lead`, plus its test-fixture copy on two later branches) | 1 + 2 | K = 2 custody record |
| Authorization / signing log | 1 | Signing material |
| Later branches: the same pool tests, item-source module and K = 2 fixture | 20 / 21 / 21 | As above |

No credential, key or token file exists in any of these sources. The gitleaks findings on the private copy are false positives: tokenizer-file digests, an import line and a synthetic test canary. `PRECOMMIT_PROVISIONAL.json` was excluded from every search.

## NOT-RESEARCH

- **ULTRON-Supervisor** (74 files). The owner's multi-agent orchestration and supervisor infrastructure: worker routing, billing gates, launchd jobs. It is not a research output, and it handles worker credentials (manifest class R7).
- **`.DS_Store`** in ULTRON-Research.

## Verification of this tree (2026-12-09)

- **Tests.**
  - Stage 1 under `/opt/anaconda3` Python: 289 tests, OK (12 skipped).
  - Toy demo: 11 tests, OK.
  - `verlx` under the `kd-cpu` venv: 501 tests, OK (1 skipped, Linux-only).
  - An import check of all 36 new modules and tools passes. No protocol module is importable from this tree.
- **gitleaks** (`gitleaks dir`): no leaks found.
- **Sealed-digest prefix scan.** The November tool was not kept as a file, so the scan was rebuilt.
  - The sealed set was taken from the protocol modules, their computed rule digests, the redacted constants and the frozen configuration, across five branches.
  - New files: 0 hits.
  - Release-wide: 0 hits for calibration rules, held-out superset, frozen config and decision rules.
  - 12 hits remain in files of the published release:
    - 11 are the public chat-template digest, which occurs in a protocol module's text but is not sealed;
    - 1 is the published D2-pilot hyper-parameter digest abbreviation in `docs/MODELS.md`.
- **Identifiers.** No `/scratch/<user>`, `/home/<user>`, compute-node host names, institutional e-mail addresses, run-record job ids or hard-coded `--account` values in the new files.
  - The remaining matches are all in the published release:
    - generic `login-0N` names and `example.org` test hosts;
    - two file-size columns in a data provenance table;
    - `--account=$SBATCH_ACCOUNT` placeholders.
