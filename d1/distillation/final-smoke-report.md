# Qwen knowledge distillation smoke experiment

**Status: training and both inference arms completed on Turing. MBPP+ correctness is unmeasured.** Execution status, losses and completion counts below are from the user's Turing record. The scoring host and approved benchmark test asset have yet to be supplied for this evaluation.

## Objective and method

Test whether sequence-level distillation from a larger coding model can run end to end and compare the original and distilled student on a small held-out pilot. The teacher is Qwen2.5-Coder-7B-Instruct at revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`. Both models are Qwen2 decoder-only causal language models. The original Qwen2.5-Coder-1.5B-Instruct student has 28 layers, hidden size 1,536, 12 attention heads and two key/value heads. Only LoRA parameters were trained before the adapter was merged into a separate student copy. [Pinned teacher configuration](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/c03e6d358207e414f1eca0bb1891e29f1db0e242/config.json)

The approved smoke set contains eight train and four validation prompts from the corresponding CodeSearchNet Python v2 partitions. The exact prompts, hashes, file-level evidence and pilot overlap review are in [smoke v4](smoke-subset-review-v4.md). Preserve the [12-task attribution ledger and source notices](smoke-v4-attribution.md). The GPLv2 `lss` source is excluded. Frozen MBPP+ tasks were held out.

[Training config](config.json) uses BF16, rank 16, alpha 32, dropout 0.05 and LoRA on the four attention projections. It uses a 1,024-token limit, one epoch, AdamW at 0.0001, accumulation of eight, and seed 541. Loss is teacher-completion cross-entropy with the user prompt masked.

| Stage | Job | Observed or supplied result |
| --- | --- | --- |
| Teacher train | 2599771 | 8 accepted examples |
| Teacher validation | 2599772 | 4 accepted examples |
| Student LoRA | 2599785 | Train CE 0.27946091230579223, validation CE 0.29524644315242765 |
| Baseline inference | 2528353 | 20 generations |
| Distilled inference | 2599850 | 20 generations |

Jobs ran on WPI Turing. The recorded training stack was Python 3.12.3, Torch 2.6.0+cu124, Transformers 4.51.3, PEFT 0.15.2 and Accelerate 1.6.0. The original checkpoint was preserved. The adapter and merged checkpoint are under `distillation/runs/student-2599785/`. Record the actual GPU model and peak Torch memory from the verified student audit and available Slurm accounting. Inference GPU telemetry is optional evidence for the direct Slurm job; missing utilization stays unreported.

## Evaluation and results

Use the frozen 20-task MBPP+ manifest, SHA-256 `d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f`. Both arms used the same prompt hashes and one greedy BF16 generation per task with a 256-token cap. The user reports different generated text on all 20 paired tasks. The scoring procedure binds both sample files to the raw outputs and uses the same extraction, EvalPlus v0.2.0, approved pinned test subset, and timeout policy for both arms. [Scoring handoff](smoke-v4-scoring.md)

The publisher's MBPP+ v0.2.0 standard asset matched all frozen IDs and entry points. The exact uncompressed pilot test file has SHA-256 `7442f720e3502ed2ab8764d58c6ed5eadfe3f09f3bff81582130e3e3f6fc1242`. Sample SHA-256 values from the Turing record are `6a03a935877dc335c3bc3dd036ac5847dd333d5649b815c21d079fafef4d1b4f` for the baseline and `baeba962a6263f215a2bb80dda8fbeef8710643d29390e2af563b6c8a96bd086` for the distilled student. The scoring runner checks these before mounting inputs. The Apptainer isolation probe, SIF approval and correctness run remain pending.

The archived subset digest `d32c089722ef72e9037ab5f06eccaf39d684e49704afddf32088b1f88645042d` was reproduced exactly from the same records and task order by sorting JSON keys and writing LF-terminated rows. The selected scoring input preserves the publisher's row bytes. EvalPlus **0.2.0** is the selected harness with an explicit MBPP+ **data v0.2.0** override. The 0.3.1 reference is an alternative and supplies no results for this experiment.

| Measure | Original student | Distilled student | Distilled minus original |
| --- | ---: | ---: | ---: |
| Base correct / pass@1 | Unmeasured | Unmeasured | Unmeasured |
| MBPP+ base-and-plus correct / pass@1 | Unmeasured | Unmeasured | Unmeasured |

After isolated scoring, generate the comparison with the paired outcomes, percentage-point deltas, timeout or failed-test categories, input hashes, scoring evidence, and runtime provenance. A training loss or changed output does not demonstrate improved correctness.

## Limitations and next steps

The 8/4 smoke split and 20-task pilot are small. The pilot is a paired check, with five percentage points per task, and cannot establish general improvement. The full 200/40 experiment is separate and remains incomplete. Its working shortfall is 118 train and 24 validation after excluding confirmed GPLv2 rows. Refill from same-partition sources, verify file-level licenses and screen benchmark overlap before authorizing the full run.

## Submission checklist

- [x] Preserve the completed teacher, LoRA and inference jobs, attribution, frozen manifest and sample hashes.
- [ ] Approve the pinned benchmark and vetted EvalPlus 0.2.0 SIF. Archive the accepted compute-node inert probe and scoring authorization.
- [ ] Score both arms in the verified sandbox, resolve infrastructure failures, and archive the two result files, Slurm accounting, probe and execution evidence.
- [ ] Generate the paired report and append the measured base and MBPP+ comparison to this report. Review the paired outcomes, limitations and available hardware records before submitting. The separate 200/40 run remains out of scope for finishing this smoke evaluation.

### Archive and submission

For a submission before scoring approval, include this report, the attribution ledger, scoring runbook, training configuration and CPU scoring template. Describe training and inference as complete and correctness as blocked. Preserve the raw generations and samples privately at the recorded Turing paths. No approved SIF, site isolation evidence or benchmark-use approval was found in the local workspace.

After scoring, add the comparison report, paired-input evidence, teacher/student audit summaries, approved SIF digest and build provenance, approved probe and scoring execution records, isolation logs, Slurm accounting, and both evaluator result JSON files. Include the frozen prompt manifest or its digest and the publisher data release and subset digests. Distribute benchmark tests or model responses only if the approval permits it. Keep checkpoints, SIF files, personal credentials and home directories outside the submission archive.

Create a fresh staging directory with just these materials, then archive it from its parent directory. **Turing Bash**, with `SUBMISSION_DIR` set to the staged directory and `SUBMISSION_ARCHIVE` set to a fresh output filename outside that directory:

```bash
(set -euo pipefail; set -o noclobber; tar -C "$SUBMISSION_DIR" -czf - . > "$SUBMISSION_ARCHIVE"; sha256sum "$SUBMISSION_ARCHIVE"; tar -tzf "$SUBMISSION_ARCHIVE")
```
