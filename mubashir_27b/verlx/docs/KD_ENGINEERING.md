# Teacher-student distillation library (`verlx_harness/kd`): engineering record

Design record of the distillation library in this export. It was written during the CS541 project and condensed
for the portfolio export (2026-11-10); see `../PROVENANCE.md` for what is and is not included. The export holds the
library and its CPU tests. The GPU entry points (the training and teacher-scoring command-line tools, the job
launchers) and the registered-study modules are not included.

## Modules

| Module | Role | Key guarantees (tested) |
|---|---|---|
| `kd/fp8.py` | block-FP8 → BF16 dequant; per-tensor FP8 n-gram rows | multiply convention, identical to transformers 5.17 `Fp8Dequantize` on 128-aligned shapes; gather == `Concatenate` + `FP8Embedding.forward` |
| `kd/ckpt.py` | mmap safetensors; per-layer mapping; validation; provenance; pins; header-only index | mapping and shapes pass on the REAL 131-shard inventory (48/48 layers, 0 unexpected tensors, n-gram 320,001,536 × 160 in 128 shards); missing / truncated / unexpected / mis-shaped / non-finite tensors refused by name |
| `kd/teacher.py` | layer-streamed teacher forward + scoring | equals a resident transformers model on a tiny qwen4_exp (≤ 2e-5 fp32) for every output and micro-batching; one layer resident at a time; n-gram hashing buffers checked against the config; p(`</think>`) exact even outside the top-k |
| `kd/scorestore.py` | resumable per-sequence score files + ledger | single-writer process-crash recovery (torn ledger line, lost / corrupt file; not power-loss or concurrent writers: jobs take a per-store lock); manifest identity (revision + hashes) must match to resume; exact position vectors; content hash reproducible for identical numerical execution (same device, dtype, batching) |
| `kd/losses.py` | CE, KL over top-k + exact `</think>` bucket + tail, close BCE | exact at k = V; ≤ full KL; identical to `kdloss.kd_kl_topk` when `</think>` ∈ top-k; gradient = p_S − p_T for every singleton bucket (top-k ids and `</think>`), and p_S(j)·[1 − P_T(tail)/P_S(tail)] for a tail token j, so it equals softmax − p_T only when the buckets cover the vocabulary (tested at k = V); the optimum reproduces the teacher's p(`</think>`) |
| `kd/trainer.py` | S / D1 / D2 adapter trainer | adapter-only gradients and checkpoints; base weights unchanged; exact gradient accumulation; step-exact resume from durable, hash-verified checkpoints with fallback; reproducible; example content hash and exact position vectors verified; chunked checkpointed LM head == full logits |
| `kd/termination.py` | D2 candidates, ranking, probing, records | t* = the earliest passing candidate AMONG THE TOP-c PROBED (not the earliest passing point anywhere); failures logged as premature, never trained on; batched == sequential for the same answers and verdicts; leakage guard; sealed StopRecords verified on every read |
| `kd/sandbox.py` | verifier interface | refuses without a qualified isolated backend; per-call IsolationRequired → `blocked_isolation`, never a model failure; cache keyed by tests digest + sandbox record; fake verifiers refused for training labels |
| `kd/dataset.py` | provenance, licences, dedup, families, splits, contamination, matched arms, eval manifests | NC / unknown licences refused; held-out benchmark sources refused; family-disjoint split; 13-gram screen; write-once read-only manifests with tamper detection |
| `kd/pipeline.py` | stages + synthetic CPU pilot; sdgen-row adapter | full S/D1/D2 pipeline runs on CPU; pass-2 prefix consistency 4.8e-7 |
| `kd/synth.py` | tiny checkpoints in the real FP8 layout | used only by tests and dry runs |
| `kd/arm_names.py` | canonical arm names | A2 = S, A3 = D1, A4 = D2; T0 / T0-F baselines; internal ids unchanged; grep test over KD docs and code |
| `kd/drivers.py` | rollout and sealed-test evaluation drivers | the frozen C4096 runner path (`hf_continue` fresh plan, chunked prefill + KV carry + ceiling); resumable; per-item termination / closure / correctness / tokens / latency |

**Arm names.** Internal ids S / D1 / D2 are the keys of manifests, stores, run hashes and attestations; reports print
study labels A2 (S) = verified self-training control, A3 (D1) = conventional teacher distillation, A4 (D2) =
termination-aware teacher distillation, with T0 / T0-F as inference-only baselines (`kd/arm_names.py`).

## Design decisions

1. **Layer-major streaming with transformers' own pre-layer code.** A capture module stands in for the decoder
   stack and records the exact inputs of layer 0 (embeddings, causal + recurrent masks, 4-D mrope positions, PLE
   ids). The real decoder layers then run on them. This avoids re-implementing masks and positions (the most likely
   source of silent errors) and makes exactness testable against the resident model.
2. **No transformers `dequantize=True` loading.** Measured on a synthetic checkpoint: transformers' dequantising
   loader reports the n-gram `weight_scale` as UNEXPECTED and leaves the table unscaled (raw FP8 values), while its
   FP8Embedding module (the non-dequant path, sm_89+ only) multiplies by it. The custom loader follows
   FP8Embedding. A real-teacher qualification check (NLL / top-1 agreement on known text) is the test of this convention on the
   real weights.
3. **n-gram table resident in host RAM** (47.7 GiB; random access); streamed layers dequantised on the GPU (FP8
   crosses PCIe, BF16 does not).
4. **KL buckets = top-64 ∪ {`</think>`} ∪ tail** for D1 and D2 alike. Without the close bucket, `</think>` is usually in
   the tail at reasoning positions, and the teacher's termination probability would be blurred into the tail mass.
   Pre-registered λ = 0.5, τ = 1, k = 64 are unchanged; τ ≠ 1 is a documented top-k-renormalised approximation.
5. **Per-token normalisation over the optimizer step** (sum over micro-batches / tokens in the step), so
   accumulation is exact and D2's shorter examples are not up-weighted relative to D1.
6. **Budget-closed pool examples** (verified at t_B): the 29-token C4096 cue is replaced by the model's own
   `</think>\n\n`, keeping the forced answer (`budget_closure="plain"`). The report §6.6 says the student must
   learn to emit closure itself; the cue alternative is kept as an option. (A pre-registration choice.)
7. **Batched D2 probing**: the GPU stage answers all top-3 candidates; the sandbox grades them; t* = the
   earliest pass. This equals sequential probing (tested). It costs at most 2 extra answers per example and removes
   any need for GPU and sandbox in one job.
8. **Hidden tests only in the CPU sandbox job.** Leakage screening (prompts, reasoning, probe inputs, D2
   inputs vs. hidden tests and reference solutions) runs there before grading. GPU stages never read hidden material.

## Independent reviews

The library went through three rounds of independent code review before any GPU use (0 Critical findings in each
round). The fixes, each with a regression test, include: complete-sequence leakage screening with clearances that
bind problem, token-sequence hash, tokenizer and hidden-material digests; verdict binding (one verdict per probe,
answer hash equal to the hash of the graded text, expected sandbox record, fake verifiers refused); teacher-store
identity (revision, close id, k, tokenizer hash) bound into the training run identity; exact position vectors and
example content hashes checked by the trainer; durable checkpoints (fsync, atomic LATEST pointer, sha256 sidecars,
fallback to the previous checkpoint); kernel flocks on never-deleted lock files instead of stale-lock reclamation;
and refusal of real runs without a qualified environment. Inherent limits stay documented: approval fields are
operator declarations, not cryptographic authentication, and custody of published digests is procedural.

## Defects found and fixed by the CPU tests (evidence for the review)

- The n-gram placeholder was restored as 1 × 1 after a pass, so every second scoring pass failed its shape check.
  That would have broken every multi-pass GPU run.
- A torn ledger line from a crash glued the next entry onto itself, losing a finished sequence. The ledger now
  starts a new line first.
- safetensors writes its header map in a nondeterministic order, so file hashes are not reproducible. Added a
  canonical content hash.
- The run identity included the checkpoint's filesystem path, so a moved checkpoint could not resume. Identity is
  now the revision + hashes.
- Duplicate problem rows in the hidden-tests file overwrote each other in the leakage screen, dropping hidden texts.
  They now merge.
- The multi-store teacher lookup returned the pass-1 record for a shortened D2 example. The token-hash check
  refused it; the lookup is now key-priority first.
- Exact dedup was punctuation-sensitive.

## Status (as of the export)

- Engineering qualification on A30 GPUs is done (two-GPU host-staged placement, 12k-token memory test,
  deterministic resume); see the top-level README, section 8. No distillation outcome data exists.
- The teacher-score qualification, the lambda calibration and the D2 release gate belong to the registered study and
  are not part of this export. Real D2 training stays withheld in code (`kd/withhold.py`).
- The experimental gradient-diagnostics schema 5 is not exported; the trainer accepts schema 3 only.
