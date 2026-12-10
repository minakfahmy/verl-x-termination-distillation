# S vs D1 evaluation

D1 training completed according to archived Slurm accounting for job `2605087` (`COMPLETED`, exit code `0:0`). Dedicated-key SSH with strict host-key checking succeeded on `login-03`. All 12 files in the archived D1 adapter and merged checkpoint checksum manifest passed verification. The repository identifies this as the supplemental Qwen experiment.

## Models and archived inference

- S is the original Qwen2.5-Coder-1.5B-Instruct at `/scratch/smaheshwari/sandhia-qwen/models/Qwen2.5-Coder-1.5B-Instruct`. Archived inference job `2528353` generated all 20 responses.
- Supplemental D1 is the merged LoRA checkpoint at `/scratch/smaheshwari/sandhia-qwen/distillation/runs/student-2605087/merged`. The adapter is in the sibling `adapter/` directory. Archived inference job `2605202` generated all 20 responses.
- The archived pair verification reports matching prompts and task order, with one greedy BF16 completion per task, a 256-new-token cap and NVIDIA A30 GPUs. The latency measurements exclude model load and reflect the different output lengths. [Archived run report](../../distillation/finish/FINAL_REPORT.md)

## Dataset and scoring

The CodeSearchNet Python v2 full split contained 200 training and 40 validation prompts, split by upstream partition and repository. Teacher-output filtering yielded 196 training and 40 validation examples. The repository documents screening those prompts against the frozen MBPP+ pilot. That screening addresses D1 fine-tuning overlap and leaves base-model pretraining exposure unknown.

The test cases are all 20 entries from `baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl`, in frozen order. This pilot has no verified difficulty or edge-case labels. Ground truth is MBPP+ v0.2.0 canonical Python solutions with base and additional test inputs. The reference code defines the expected behavior, and the CSV preserves it with the test inputs. The published dataset archive and generated pilot subset both matched their documented SHA-256 digests. The subset digest is recorded in [metrics.json](metrics.json).

The repository includes `baseline/evaluate_baseline.py` for generation, `distillation/infer_distilled.sbatch` for D1 inference, `distillation/compare_smoke.py` for pairing and reporting, and `distillation/score_pilot_apptainer.py` with `score_pilot_cpu.sbatch` for isolated EvalPlus v0.2.0 scoring. The comparison unit tests passed (5 tests) and the existing benchmark command built and verified the 20-case subset. Both archived prediction files were retrieved with SCP. The repository verifier checked all 20 prompt hashes, job IDs, decoding settings and both raw and regenerated sample digests against the archived pair evidence. Correctness scoring is pending approval of the evaluation image, bounded output storage and CPU allocation, followed by a passing inert probe and authorization to score. [Scoring runbook](../../distillation/smoke-v4-scoring.md)

## Metrics

| Metric | S Baseline | D1 Trained | Difference |
|---|---:|---:|---:|
| Accuracy (joint base + plus pass@1) | Unmeasured | Unmeasured | Unmeasured |
| Precision | N/A | N/A | N/A |
| Recall | N/A | N/A | N/A |
| F1 score | N/A | N/A | N/A |
| Base-only pass@1 | Unmeasured | Unmeasured | Unmeasured |
| Mean generation time | 4.2555 s | 1.9146 s | ?2.3409 s (55.01% lower) |
| Mean generated tokens | 195.70 | 81.85 | ?113.85 |
| Token cap hits | 8/20 | 0/20 | ?8 cases (?40 percentage points) |

This is code generation. Base and joint base-plus pass@1 measure the fraction of tasks whose single generated program passes the required tests. Classification precision, recall and F1 are undefined for this task. Correctness differences in counts and percentage points, including improvements, regressions, both-pass and both-fail counts, remain unknown. Each net additional pass would be worth 5 percentage points on this pilot.

## Assessment

D1 generated shorter responses and took less time in the archived runs. Correctness is unresolved. D1 is a candidate for isolated correctness testing on the archived matched pair. Evidence of improved correctness is required before advancing it on that basis.

## Cases

[comparison.csv](comparison.csv) contains the full prompts, reference solutions and test inputs. The CSV also contains both raw predictions and their per-case generation times. All cases are pending correctness scoring.

| Case | Expected function | S latency (s) | D1 latency (s) | S result | D1 result |
|---|---|---|---|---|---|
| Mbpp/11 | `remove_Occ` | 6.5504 | 3.0864 | Unscored | Unscored |
| Mbpp/12 | `sort_matrix` | 4.5606 | 2.2713 | Unscored | Unscored |
| Mbpp/14 | `find_Volume` | 3.9357 | 1.2577 | Unscored | Unscored |
| Mbpp/16 | `text_lowercase_underscore` | 1.7074 | 1.3518 | Unscored | Unscored |
| Mbpp/17 | `square_perimeter` | 1.8917 | 0.7375 | Unscored | Unscored |
| Mbpp/18 | `remove_dirty_chars` | 4.4935 | 1.7197 | Unscored | Unscored |
| Mbpp/19 | `test_duplicate` | 5.4873 | 1.5404 | Unscored | Unscored |
| Mbpp/20 | `is_woodall` | 3.9283 | 3.7140 | Unscored | Unscored |
| Mbpp/56 | `check` | 5.5185 | 1.4843 | Unscored | Unscored |
| Mbpp/57 | `find_Max_Num` | 5.4981 | 1.2139 | Unscored | Unscored |
| Mbpp/58 | `opposite_Signs` | 2.6097 | 1.0318 | Unscored | Unscored |
| Mbpp/59 | `is_octagonal` | 3.0200 | 0.9049 | Unscored | Unscored |
| Mbpp/61 | `count_Substrings` | 5.5008 | 3.7220 | Unscored | Unscored |
| Mbpp/62 | `smallest_num` | 1.7756 | 0.2453 | Unscored | Unscored |
| Mbpp/63 | `max_difference` | 5.5095 | 4.3178 | Unscored | Unscored |
| Mbpp/64 | `subject_marks` | 5.1218 | 2.7973 | Unscored | Unscored |
| Mbpp/65 | `recursive_list_sum` | 3.6943 | 0.9964 | Unscored | Unscored |
| Mbpp/66 | `pos_count` | 3.3490 | 0.4676 | Unscored | Unscored |
| Mbpp/67 | `bell_number` | 5.4820 | 2.7956 | Unscored | Unscored |
| Mbpp/68 | `is_Monotonic` | 5.4764 | 2.6365 | Unscored | Unscored |

## Verification commands

On Turing, from the project root, `sha256sum -c distillation/full-200-40-v3/student-checkpoint.sha256` verified the checkpoint files. Locally, `distillation/compare_smoke.py` functions `verified_raw` and `samples_bytes` verified the copied predictions and regenerated the scorer input bytes. See `paired_input_hashes` in metrics.json. The paired correctness runner has not executed.


## Authorization

The project owner explicitly authorized the paired S vs D1 evaluation using their Turing account and allocated project resources. The authorization is recorded from the evaluation conversation.

The scoring runbook requires a designated scoring owner or Turing administrator to vet the exact EvalPlus SIF and its independently approved SHA-256, confirm the CPU allocation, and approve a disposable output location with enforceable storage limits before the inert probe. It requires a passing probe and separate scoring-owner authorization for generated-code execution. Project ownership alone does not establish these permissions. The existing dataset approval covers training and validation selection. The output parent is private, and its dedicated storage bound is unverified.

Status: awaiting a documented scoring-owner designation and a verified bounded output location. The two-stage gate is documented in the project runbook. No published Turing or CS541 requirement for the separate sign-offs was identified. The runbook names who can approve each stage but gives no appointment process or automatic project-owner designation. No probe or correctness job was submitted. Pass@1 and paired correctness outcomes remain unmeasured.


A fresh Turing preflight recomputed the candidate EvalPlus SIF hash and matched the archived SHA-256 (a1ab5e546487660396aa5c2736853d8da7e3113bdd7bf7076e13bbfe65eb375f). Slurm confirmed the cs541 association and that academic is UP and allows cs541. Its QoS caps are 64 CPUs and 250 GiB per user. The batch requests two CPUs and 4 GiB, with actual job limits to be verified by the probe.

The proposed output directory has no dedicated Ceph byte or file quota. The inherited account limits are 20 TiB and 10 million files. The documented attempt to set a dedicated Ceph quota was denied. Slurm reports TmpFS=/tmp and JobContainerType unset, which does not establish a size-limited per-job write area. No enforceable evaluation-specific storage limit was established.

## Scoring preparation

The gate checked the default audit-v4 script paths. The active deployment contains both scoring Python files and the Slurm script under `distillation/full-200-40-v3/`. All three hashes matched the stage manifest. Both Python files parsed, the batch file passed `bash -n`, and Turing reported Apptainer 1.4.1. Twelve local tests passed. The staged scorer's `check_pair` validated the frozen benchmark and both archived sample files for job 2605202, including exact task order and input hashes.

From the Turing project root, the full run uses these settings.

```bash
stage="$PWD/distillation/full-200-40-v3"
export QWEN_SCORING_RUNNER="$stage/score_pilot_apptainer.py"
export EVAL_SIF="$stage/scoring-image-candidate/evalplus-v0.2.0-amd64.sif"
export EVAL_SIF_SHA256=a1ab5e546487660396aa5c2736853d8da7e3113bdd7bf7076e13bbfe65eb375f
export FULL_DISTILLED_JOB=2605202
export FULL_PAIRED="$stage/paired-2605202"
export FULL_PAIR_EVIDENCE="$stage/pair-evidence.json"
export FULL_PAIR_EVIDENCE_SHA256=c23f93392a29491f2ae41fd25c141616ba4963b25cfce01bae7a2ae816a1dc09
```

The remaining probe decision covers this SIF, the cs541 academic CPU allocation and an enforceably bounded output location. The runner's 64 MiB per-file limit does not impose an aggregate quota. After a passing probe, the scoring owner separately authorizes scoring and reviews the run evidence. The paired reporter uses both result files to compute base and base-plus pass@1 and paired outcomes. Latency uses the archived inference timings. Live container isolation and correctness remain untested.
