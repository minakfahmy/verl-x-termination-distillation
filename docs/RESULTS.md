# Results and verification level

**Sources:** the final report (Table 3, §5) and the per-track files named below.

All numbers are counts. Results are compared only within a track and never pooled.

| Track | Source in this repository | Verification level |
|---|---|---|
| 27B (10 CodeContests tasks, exploratory) | `mubashir_27b/reports/ULTRON_Exploratory_Report_public.pdf`; `mubashir_27b/docs/RESULTS_AND_STATUS.md` | Graded by the team's sandboxed grader from archived evidence |
| 4B T0/S/D1 | `results/T0_S_D1_metrics.json` in [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation), `*_evaluation*.jsonl` | Re-graded independently from the saved outputs. Natural-stop counts were rechecked from the files on 2026-12-09. |
| 4B revised D2 | `results/D2_revised_metrics.json` in [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation), `d2_revised_evaluation.jsonl` | As reported by the author. Not re-graded with the common grader. |
| 1.7B / 0.6B | `README.md` in Janhavi's course code package (not public) | As reported by the author. Raw outputs not available. |
| Efficiency pilot | `README.md` in [Sandhia's repository](https://github.com/Sandhia21/d1); her repository `evaluation/s_vs_d1/metrics.json` | Author's archived measurements. Correctness not scored. |

## Counts
| Track | Arm | Natural | U | F | Premature | Gap |
|---|---|---:|---:|---:|---:|---:|
| 27B (of 10) | S / D1 / D2-pilot | 2 / 3 / 2 | 2 / 3 / 2 | 7 / 7 / 7 | 0 / 0 / 0 | 5 / 4 / 5 |
| 4B (of 50) | T0 / S / D1 / revised D2 | 5 / 5 / 8 / 50 | 2 / 3 / 4 / 31 | 36 / 35 / 35 / 31 | 3 / 2 / 4 / 19 | 34 / 32 / 31 / 0 |
| 1.7B (of 50) | T0 / S / D1 / verif.-only D2 | 3 / 6 / 7 / 46 | 3 / 5 / 6 / 24 | 28 / 31 / 32 / 24 | 0 / 1 / 1 / 22 | 25 / 26 / 26 / 0 |
| 0.6B (of 50) | T0 / S / D1 / verif.-only D2 | 7 / 19 / 9 / 48 | 4 / 11 / 7 / 19 | 25 / 24 / 30 / 20 | 3 / 8 / 2 / 29 | 21 / 13 / 23 / 1 |

## Qualified statements
- **D1 − T0 in F:**
  - **0.6B:** +10 percentage points (25 → 30).
  - **1.7B:** +8 points (28 → 32).
  - These are Janhavi's observations, as reported, and are **not** established improvements: significance was not established.
  - **4B:** −2 points (36 → 35), not significant.
  - We cannot attribute these changes to distillation.
- **4B, revised D2 vs. D1:**
  - U rose from 4 to 31 (p = 1.5 × 10⁻⁸);
  - F fell from 35 to 31 (−8 points; CI −20 to +4; p = 0.34);
  - premature stops rose to 19.
- **Efficiency pilot:**
  - mean generation time fell 55% (4.256 s → 1.915 s);
  - tokens fell from 195.7 to 81.85;
  - cap hits fell from 8/20 to 0/20;
  - **no correctness result.**
- **27B:**
  - no matched T0;
  - stop-token up-weighting showed no change in stopping on 10 tasks;
  - the registered K = 2 evaluation was not completed.
