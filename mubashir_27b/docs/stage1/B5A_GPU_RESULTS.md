# ULTRON Stage 1 · Milestone B5A: GPU Results (job <job-id>), 2026-10-10

**Status:** complete. One job was submitted by the user; nothing was resubmitted. B5B has **not** started.
Design, hypotheses, criteria and decision rules: `B5A_REPEATABILITY.md` (pre-registered; unchanged after the run).

**Labels.** MEASURED = read from raw artifacts of job <job-id>. ESTIMATE = derived from measurements plus stated assumptions.
**Scope.** All runs use the 8 + 4 B4 **dev** items. No held-out item was read. Every rate has n ≤ 8; nothing here certifies agreement rates or capability.

---

## 1. Job and provenance (MEASURED)

| Field | Value |
|---|---|
| Slurm job | **<job-id>**, `<partition>`, account `<account>`, node **<gpu-node>** (same node as B4 <job-id>) |
| Resources | 1× A30 (24,576 MiB, ECC; 23.60 GiB visible to torch), 8 CPU, 64G |
| Runtime | **1 h 17 min 22 s** (1.29 GPU-h) of the 1 h 30 min cap; no step skipped; MaxRSS 39.7 GiB |
| Steps | verify 0, probe8 0, probe4 0, n4-a 0, n4-b 0, t-r 0, n1 0 (all rc 0) |
| Code | deploy `code-1966c71`, 73/73 files identical to `git archive 1966c71` (checked before submit) |
| Generation code | `41b804c7…` in every run (== B4) |
| Model | 32/32 SHA-256 vs upstream `Qwen/Qwen3.8-27B @ 1d4bf0f` in-job (29.2 s); chat template `c3cf9e34…` |
| Stack | torch 2.14.0+cu130, transformers 5.17.0, bitsandbytes 0.50.2, driver 595.71.05; env lock hash matches |
| Integrity | 28 generation records CRC-verified; local copy == Turing (57/57 files SHA-256); Turing dir made read-only |
| Log | no warnings, tracebacks, OOMs or kills |

Runtime exceeded the 55–60 min estimate because the bs8 gate failed and triggered the unplanned probe4 (10.5 min). The bs4 runs also took 12.3 min each, as one straggler batch ran all 4096 steps.

Raw artifacts: `turing:~/scratch/ultron/runs/b5a-<job-id>` (read-only) and local `runs/b5a-<job-id>/` (gitignored, includes `job.log`).

## 2. Acceptance criteria (mechanical, `acceptance.txt`)

| ID | Verdict | Evidence |
|---|---|---|
| C1 model load | PASS | 32/32; one clean load per run (25.3 s) |
| C2 memory | PASS **at bs4** | bs8 gate FAILED (headroom 0.18 < 1.00 GiB); bs4 gate passed (3.81 GiB); 0 OOM records |
| C3 within-job repeat (bs4) | PASS | 8/8 token-identical, two fresh processes |
| C4 cross-job bs1 vs B4 | PASS | 8/8 token-identical on the common 2048 prefix (zebra L3 censored for answers) |
| C5 cross-job arm T (seeded sampling) | PASS | 4/4 token-identical |
| C6 bs1 vs bs4 | INFORMATIVE | tokens 0/8, parsed answers 8/8, correctness 8/8 (Wilson 95% lower bound 0.68) |
| C7 truncation @4096 | INFORMATIVE | `logic.zebra/dev/L3/001` length-capped in n1, n4-a, n4-b |
| C8 throughput stability | PASS | same-work decode-rate difference 0.03% |
| C9 provenance | PASS | one commit, one gen-code hash, one host, frozen config hashes |

An extra comparison ran because P = 4: **B4 n-bs4 vs B5A n4-a gives 8/8 token-identical** on the 2048 prefix, so batched greedy decoding is reproducible across jobs too.

## 3. Memory (MEASURED unless marked)

| Shape | Peak allocated | Predicted (B5A §4.3) | Peak reserved | Device max (nvidia-smi) | Gate headroom |
|---|---|---|---|---|---|
| bs8, P = 768, 4096 forced | 20.88 GiB | 20.39 (+494 MiB, 2.4%) | **22.92 GiB** | **23,737 MiB (23.18 GiB)** | 0.18 GiB → FAIL |
| bs4, P = 768, 4096 forced | 18.66 GiB | 18.45 (+219 MiB, 1.2%) | 19.29 GiB | 20,043 MiB | 3.81 GiB → PASS |
| bs4 runs (natural, P ≤ 508) | 18.58 GiB | — | 19.17 GiB | 19,923 MiB | — |
| bs1 runs | 16.88 GiB max | — | 17.08 GiB | 17,779 MiB | — |

**Why bs8 failed: the allocator, not the tensors.**
- Reserved minus allocated grew from 0.45 GiB (B4, 256-step probe) to **2.04 GiB** at bs8 × 4096. At bs4 it was 0.63 GiB.
- At device level the bs8 probe left only about 0.4 GiB of the usable 24,164 MiB. That is a real near-OOM, not an accounting artifact.
- The torch allocator can release cached blocks and retry before raising OOM, so bs8 might survive a single batch. Fragmentation over about 50 batches is untested. The pre-registered gate counts reserved memory for exactly this reason. I have not relaxed it after seeing the data.

**KV-cache behaviour.**
- bs1: the KV-cache model holds within 4%. zebra L3 grew 453 MiB, against a model prediction of 435 MiB for 148 MiB DeltaNet state plus 4604 × 64 KiB.
- bs > 1: there is a systematic extra cost of about 3× one attention layer's full KV tensor (bs4 ≈ 219 MiB ≈ 2.9 × 76 MiB; bs8 ≈ 494 MiB ≈ 3.3 × 152 MiB).
- **Hypothesis (unverified):** the growing cache is reallocated by concatenation, so old and new tensors briefly coexist. The freed blocks also cannot be reused at the next larger size, which would explain the growing reserve.
- Peak memory at both shapes was in the decode phase, as predicted. The prefill-only peaks of B4 did not carry over.

## 4. Repeatability (MEASURED)

| Comparison | Kind | Tokens | Text | Parsed answer | Correct |
|---|---|---|---|---|---|
| bs4 a vs b (within job) | same-config | 8/8 | 8/8 | 8/8 | 8/8 |
| B4 n-bs1 vs n1 (cross job) | budget, 2048 prefix | 8/8 | 7/7 | 7/7 | 7/7 |
| B4 n-bs4 vs n4-a (cross job) | budget, 2048 prefix | 8/8 | 7/7 | 7/7 | 7/7 |
| B4 t-bs1 vs t-r (seeded sampling) | same-config | 4/4 | 4/4 | 4/4 | 4/4 |
| n1 vs n4-a | batch-size | 0/8 | 0/8 | 8/8 | 8/8 |

**Conclusions.**
- With batch size, batch composition, code, stack and node held fixed, generation is bitwise deterministic. That held across two jobs on two days, for greedy decoding at bs1 and bs4, and for seeded sampling at bs1.
- Batch size changes the trajectory, not just the wording: knights L0 used 1111 tokens at bs1 and 1785 at bs4.
- Answers and correctness agreed in 8/8 items. That is consistent with high answer-level agreement, but n = 8 cannot establish it: the Wilson 95% lower bound is 0.68.
- **Not tested:** cross-node determinism. Both jobs ran on <gpu-node>, so C4 and C5 confirm cross-*job* reproducibility only.

## 5. Throughput, latency, variability (MEASURED)

| Run | Tokens (mean/item) | Generation wall | Output tok/s | Decode steps/s | Per-batch latency |
|---|---|---|---|---|---|
| n1 (bs1) | 11,092 (1,387) | 1,152 s | 9.63 | 9.57–9.65 | 50–425 s |
| n4-a (bs4) | 12,190 (1,524) | 705.6 s | 17.28 | 6.95 (4096-step batch) / 7.52 | 589 s / 116 s |
| n4-b (bs4) | identical | 705.3 s | 17.28 | 6.95 / 7.52 | 589 s / 116 s |
| t-r (T, bs1) | 4,541 (1,135) | 473 s | 9.60 | 9.57–9.65 | 97–164 s |
| probe8 (forced) | 32,768 | 762.8 s | 42.96 | 5.37 | — |
| probe4 (forced) | 16,384 | 597.8 s | 27.41 | 6.85 | — |

- **bs4 vs bs1 on these 8 items:** 1.63× faster wall time, not the 3× that the B4 tok/s figures implied.
  - In the straggler batch, zebra L3 forced all 4 rows through 4096 steps.
  - Only 57% of that batch's row-steps produced real tokens.
- **Runtime variability:** about 0.03% on identical work (C8); the bs1 per-batch spread is 0.8%.
  - GPU clock reached 1440 MHz in every step.
  - Temperature stayed at or below 65 °C and power at or below 191 W, with no sign of throttling.
- Long-context decode is slower than the 256-step probe: bs8 ran 5.37 steps/s against B4's 6.0, about 10% slower, which matches risk 6.

## 6. Truncation and thinking mode

- **zebra L3/001 (arm N, thinking off) hit 4096 in all three runs.**
  - It is not a degenerate loop: 204–234 distinct lines out of 234–249.
  - The text is genuine case analysis. At bs4 it was writing its final recap; at bs1 it was still mid-search.
  - Raising 2048 to 4096 fixed nothing for this item; it needs more budget or thinking mode.
  - On dev, 1/8 = 12.5% of items were truncated (Wilson 95% interval 2–47%).
- **Arm T (thinking on, effort low, 4 easy L0/L1 items):**
  - 4/4 correct and none truncated, at 935–1571 tokens.
  - The thinking share of response characters was 62–82%. That is a character ratio, not a token count.
  - Fully reproducible under fixed seeds.

## 7. Decision (pre-registered table, `B5A_REPEATABILITY.md` §7)

- Two rows apply.
  - "C2 fails at 8, passes at 4": **arm N uses N v2 at bs 4**. C3 was evaluated at bs4 and passed.
  - C4 and C5 passed, so the "generate once, store token IDs" fallback is not forced. Storing token IDs is still recommended, because cross-node determinism is untested.
- No OOM occurred, so the OOM rule was not triggered.

## 8. Recommended B5B configuration (proposal; needs approval)

| Setting | Value | Basis |
|---|---|---|
| Arm N | `configs/gen/N-v2.json` (greedy, 4096, timeout 2400 s), **bs = 4**, fixed item-ID-order composition, `--max-attempts 1` | gate: bs8 headroom 0.18 GiB; bs4 3.81 GiB; C3 PASS |
| Arm T | `configs/gen/T.json` v1, bs = 1, seeded | C5 PASS; sampling streams are tied to the batch |
| Stack | identical: gen code `41b804c7…`, env lock, `expandable_segments:True`, A30 / <partition> | determinism is only shown for this stack |
| Placement | pin nodes if Slurm allows (`--nodelist`), or record per-shard hosts and treat cross-node agreement as unverified | C4/C5 were same-node only |
| Monitoring | per-batch peak reserved memory (already recorded); stop the shard if reserved exceeds 21.5 GiB | fragmentation drift is unmeasured |
| Truncation policy | **user decision, before any held-out run**: (a) keep 4096 and score a truncation as 0, reporting the truncation rate, or (b) a per-task budget for zebra L3+ (e.g. 8192; bs4 × 8192 memory is unmeasured, ESTIMATE ≈ 19.9 GiB allocated at P = 768 plus an unmeasured allocator reserve). It must not be tuned on held-out results | C7 |
| Never | bs8, mixing batch sizes within a run, retrying OOM at the same shape | — |

## 9. Updated GPU cost (ESTIMATES; basis 410 items per arm, as in B4 §3)

| Arm / setting | GPU-h | Assumptions |
|---|---|---|
| N, bs4, 4096 | **≈ 10–11** (range 6–17) | central: measured effective 17.3 tok/s at 1,524 tok/item, or 41% of batches containing a truncated row; low: no stragglers; high: every batch runs 4096 steps |
| N, bs1 (reference) | ≈ 16.4 | 1,387 tok/item at 9.63 tok/s |
| T, bs1, 8192 | ≈ 13.5 (lower bound) to 30 | 1,135 tok/item measured on easy items only; 2,500 tok/item on hard levels is plausible |
| **Full baseline (N bs4 + T)** | **≈ 24–41 GPU-h** | ≈ 12–21 h wall on the 2-A30 cap |

This replaces B4's arm-N bs8 ≈ 3.1 GPU-h and bs4 ≈ 5.0 GPU-h. Those figures assumed 2048 tokens and no stragglers.

## 10. Limitations and remaining risks

1. n = 8 (arm N) and n = 4 (arm T): agreement and truncation rates have wide intervals. No statistical equivalence is claimed.
2. Cross-node determinism is untested (same node as B4).
3. Arm T covered only easy items; its cost and length on L2/L3 are unmeasured, and it is the dominant cost uncertainty.
4. Fragmentation over many batches in one process is unmeasured. The bs4 margin is 3.8 GiB, but bs8 showed the reserve growing superlinearly with shape.
5. The KV transient at bs > 1 is explained by hypothesis only (§3).
6. The truncation rate on held-out data, where harder items may be more common, is unknown. Stragglers drive bs4 cost.

## 11. Next recommended milestone

**B5B decision gate (no GPU).**
1. The user approves the §8 configuration and the truncation policy.
2. Shard planning: 2 × A30, deterministic item partition, per-shard time budgets from §9.
3. A CPU dry run of the B5B job script.

Only then comes the B5B full intelligence baseline, which needs a separate explicit authorization.
