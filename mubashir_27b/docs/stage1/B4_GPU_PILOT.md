# ULTRON Stage 1 · Milestone B4: First GPU Pilot (Phase D), 2026-10-09

Slurm job **<job-id>**: 1× NVIDIA A30 24 GB (<gpu-node>), 8 CPUs, 64G, `--time=01:36:00`. The walltime was overridden on the command line to the authorized 96-minute cap; the script's own value is 1h40. Code `66fa75d` came from `~/scratch/ultron/code-66fa75d`, a byte-identical `git archive`: all 63 files were hash-compared before submission. The job used the dev split only, canonical items only, ran inference only, and made no weight writes.

Raw outputs: `turing:~/scratch/ultron/runs/pilot-d1-<job-id>`, made read-only after the run. There is a local copy in `runs/pilot-d1-<job-id>/` (gitignored), which includes the job log.

**Scope warning.** n = 8 (arm N) and n = 4 (arm T) dev items. **No capability claims** follow from these numbers. They validate the machinery and calibrate cost.

## 1. Pre-flight (all passed)

| Check | Result |
|---|---|
| Account limits | <account> → <partition> QOS: 2 GPU / 64 CPU / 250G per user; the job requests 1 / 8 / 64G |
| Active jobs | none (no Resume AI or ULTRON jobs running) |
| Deployment | `DEPLOYED_COMMIT` 66fa75d1…; 63/63 files identical to the local `git archive 66fa75d` |
| Dependencies | `envcheck`: 0 problems, 0 non-critical diffs; package-set sha256 equals the lock |
| Model | no file modified since 2026-09-22; in-job full SHA-256 **32/32** (28 s) before any inference |
| Data | `--split dev --no-variants`; the test split is code-gated (`--approve-heldout`); the suite dir is read-only |
| Isolation | new `runs/pilot-d1-<job-id>` (the script refuses an existing dir) |
| Duplicates | one `sbatch --test-only`, then exactly one submission |

## 2. Results (MEASURED unless marked ESTIMATE)

**Runtime.** 35 min 11 s wall, about 0.59 GPU-h; expected 35–50 min, cap 96. Every step returned rc 0. MaxRSS was 38.1 GiB (under 64G).

**Model loading.** Succeeded 4 of 4 times, at 24.6–27.8 s each. All tensors were on cuda:0, with 16.44 GiB allocated after load (17,653,780,480 B). The fused DeltaNet/conv kernels are absent, so transformers falls back to its PyTorch path, as expected.

**Probe:** 594-token padded prompt, 256 forced new tokens, greedy, stop tokens disabled.

| bs | tok/s (aggregate) | speed-up | torch peak alloc | peak reserved |
|---|---|---|---|---|
| 1 | 8.31 | 1.0× | 16.87 GiB | 17.03 GiB |
| 2 | 18.18 | 2.2× | 17.26 GiB | 17.42 GiB |
| 4 | 29.06 | 3.5× | 18.07 GiB | 18.33 GiB |
| 8 | 47.87 | 5.8× | 19.69 GiB | 20.13 GiB |

There were no OOMs. Device memory from `nvidia-smi` (which includes the CUDA context) peaked at 20,905 / 24,576 MiB. Mean GPU utilisation across the whole job, including load and hashing, was 64%. The bs=1 probe (8.31) is lower than the in-run bs=1 rate (9.68) because the first generation includes warm-up.

**Arm N (greedy, no thinking, max_new 2048), 8 items, 2 per task.**

| | bs=1 | bs=4 |
|---|---|---|
| Output tokens | 9,044 (mean 1,130; range 476–2,048) | 10,142 |
| Generation wall | 935 s | 397 s |
| Aggregate tok/s | 9.68 | 25.56 (2.6×) |
| Per-item latency p50 / max | 116 s / 211 s | batch wall 116 / 280 s |
| Peak torch alloc | 16.85 GiB | 17.89 GiB |
| Score | 7/8 | 7/8 |
| Errors / timeouts / OOM | 0 / 0 / 0 | 0 / 0 / 0 |

The one failure is `logic.zebra/dev/L3/001`. In **both** runs it was truncated at 2,048 tokens (`finish=length`, `invalid:no_marker`). This is a token-budget failure, not a wrong answer.

**Batch-size consistency, investigated.**
- **Token-identical responses: 0/8.** The first divergence falls at tokens 35, 43, 74, 136, 173, 205, 556 and 652.
- **Item-level scores: 8/8 agree.** McNemar has 0 discordant pairs, and every task delta is 0.
- **Cause.** The evidence points to bf16/NF4 kernels that are not batch-invariant, not to a padding or masking bug:
  - Rows with **zero** left padding also diverge: zebra L3 at token 43, recovery L3 at token 173.
  - Every split point is a near-tie paraphrase, e.g. `" **Knight**: Always…"` vs `" Knights always…"`, or `" Case A"` vs `" Scenario A"`.
  - Rows with up to 315 pad tokens still produce coherent, correct text.
- **Plan gate.** Plan §6 asks for ≥ ~98% answer agreement. The measured 8/8 is consistent with that, but n = 8 cannot certify it: the Wilson 95% lower bound is about 0.68.
- **Not yet measured:** whether a repeat of the *same* configuration (same bs, same batch composition) reproduces tokens exactly.

**Arm T (thinking, effort low, sampling T=1.0/top-p 0.95/top-k 20, bs=1, max_new 8192), 4 items (L0, L0, L0, L1).**
- **Score:** 4/4. All four stopped normally; there were 0 truncations and 0 errors.
- **Output tokens:** mean 1,135 (935–1,571). About 50% of that is thinking. The thinking share is an ESTIMATE from the character length before `</think>`, divided by 4.
- **Throughput and latency:** 9.54 tok/s. Latency p50 109 s, max 165 s.
- **Comparison with arm N:** on these 4 items, arm N was also 4/4 correct. Thinking cost about the same number of total tokens as N's long non-thinking replies. **No quality difference is measurable at this n.**

**Evaluation pipeline, end to end.**
- `evaluate` ran on all 3 runs: status complete, Wilson CIs, family macros, and `scores.jsonl`/`quality.json`/`perf.json`/`report.md`.
- `compare` refused nothing. It identified `execution.batch_size` as the only config difference.
- Provenance fields are present: config hashes, session, host, git, and the model/quantization description.

## 3. Cost model for the full baseline (ESTIMATES from measured rates; basis 410 items/arm)

| Arm / setting | Tokens (ESTIMATE) | Rate (measured) | GPU-h (ESTIMATE) |
|---|---|---|---|
| N, bs=1 | 410 × 1,130 ≈ 463k | 9.68 | ≈ 13.3 |
| N, bs=4 | same | 25.56 | ≈ 5.0 |
| N, bs=8 | same | ≈ 42 (probe 47.9 × 0.88 straggler factor seen at bs=4) | ≈ 3.1 |
| T, bs=1 | 410 × 1,135 ≈ 465k | 9.54 | ≈ 13.5 (likely a lower bound: harder levels were not sampled) |

The B3 estimate of ~31 GPU-h for arm T assumed 2,500 tokens per reply; on easy items the pilot measured about 1,135. The B3 estimate for arm N assumed 400 tokens; the pilot measured about 1,130, so the arm-N cost is roughly 2.8× higher than estimated.

At bs=8 with 4,096 max new tokens, the ESTIMATED peak is about 19.7 GiB + 8 × 3,840 × 64 KiB ≈ 21.6 GiB of the 23.6 GiB available. This is tight and not measured.

## 4. Limitations

- n is tiny, and arm T sampled only L0/L1 items.
- The GPU paths for timeouts, OOM recovery and resume were not exercised: none triggered.
- There was one load per step, and per-step wall time includes about 26 s of load.
- Same-configuration rerun determinism is unmeasured.
- Arm T's thinking-token split is an estimate.
- `gpu-usage.csv` samples every 10 s.

## 5. Recommended full-baseline configuration (proposal; needs approval)

- **Arm N:**
  - Raise `max_new_tokens` from 2048 to **4096**. This bumps the gen-config version; 1/8 items was truncated at 2048.
  - Use a **fixed bs = 8** with deterministic batch composition, recorded in the config hash. This assumes the B5 repeatability check passes. If it fails, the fallback is bs = 1 at about 13 GPU-h.
- **Arm T:** unchanged (bs = 1, 8192 tokens).
- **Hardware:** 2 × A30 shards (the QOS cap), estimated at about 8–9 h of wall time for both arms, compared with the 48 h limit.
- **Fused kernels:** keep `fla`/`causal-conv1d` out. They would change numerics and the env lock.

## 6. Next milestone: B5 (not started)

B5 covers determinism and budget calibration. It has a CPU part and one small GPU job.
- **CPU:** gen config N v2 (4096 tokens), plus a documented batch-size policy.
- **GPU (needs approval):** about 30 min on 1× A30:
  - repeat bs=1 and bs=8 on the same 8 dev items, twice each, to measure same-configuration token reproducibility;
  - one bs=8 run at 4096 tokens to measure peak memory under long generation.

The full baseline should wait until B5 passes and is approved.
