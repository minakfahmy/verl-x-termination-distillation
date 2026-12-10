# Methods

The full description is in the final report: §3, Table 1, and Appendices B–E.

## Metrics (all MBPP tracks; the 27B track uses the same definitions)
| Metric | Definition |
|---|---|
| Natural stop | The model wrote `</think>` itself within the thinking budget. |
| U | Natural stop **and** correct. |
| F | Correct when a forced stop is allowed. `</think>` was appended only if the model had not stopped by the budget. Forcing was *not* applied on every attempt. |
| Premature | Natural stop but wrong. |
| Closure gap | F − U. |

More natural stopping is **not** better code by itself. The trade-off between U, F and premature stops is the point of the study.

## Arms
| Arm | Training data | Loss | Where |
|---|---|---|---|
| T0 | none | none | 4B, 1.7B, 0.6B (no matched T0 at 27B) |
| S | Student's own verified (test-passing) traces | CE | 27B, 4B, 1.7B, 0.6B |
| D1 | The same rows, in the same order | 0.75 CE + 0.25 bucketed forward KL (teacher top-k + `</think>` bucket + tail). Top-64 at 27B and 4B; top-16 at 0.6B/1.7B. | 27B, 4B, 1.7B, 0.6B |
| D1 (efficiency pilot) | Teacher-generated responses to CodeSearchNet prompts | CE on teacher outputs (sequence-level distillation) | [Sandhia's repository](https://github.com/Sandhia21/d1) (see `sandhia_d1/`) |
| D2-pilot | Same rows as D1 | D1 loss with the `</think>` CE weight ×4/3 | 27B |
| Revised D2 | Rows cut at a teacher-shortlisted earlier stop (≥ 64-token spacing, ≥ 4 candidates, top-3 shortlist, no floor) | D1 loss | 4B |
| Verification-only D2 | Rows cut at the earliest line end where a forced answer passes the training tests (≥ 64 apart, ≥ 64 in, ≥ 32 before the stop) | D1 loss | 0.6B, 1.7B |

**The registered D2 (27B, A4) was withdrawn and never trained.**
- Its planned teacher-floor rule (p(`</think>`) ≥ 10⁻³ at an allowed candidate) was infeasible: the teacher's stop probability at allowed candidates was negligible.
- No D2 variant above is the registered D2, and none tests H1.

## Shared MBPP protocol (4B, 1.7B, 0.6B)
**Tasks:** 50 MBPP sanitized test tasks (`results/final_tasks.json` in [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation) = `data/final_tasks.json` in Janhavi's course code package (not public), sha256 `63eff33f…`).

**Decoding:**
- 512 thinking tokens, then 512 answer tokens;
- greedy, one attempt.

**Grading:** first fenced Python block against MBPP's tests, with a 3-second timeout.

**Statistics:**
- exact McNemar on paired counts (4B, recomputed from the per-problem files);
- paired bootstrap with 10,000 resamples and seed 0 (Janhavi's pipeline).

**Training:** 4B used LoRA r 16, α 32, AdamW at lr 1e-4, one epoch, seed 0.
