# Reproducibility guide

This repository is a **code submission, not a complete reproduction package**. The table separates three things:
1. what was actually run and checked for this submission (2026-12-09, on a CPU-only Mac);
2. what can be run with the right hardware;
3. what cannot be rerun from this repository.

No GPU training or evaluation was launched for this submission.

## Checked for this submission
| Component | Command (run from the track directory) | Result |
|---|---|---|
| 27B Stage 1 harness | `python -m unittest discover -s tests -t .` | 289 tests, OK (12 skipped) |
| 27B toy method demo | `python -m unittest discover -s examples/termination_kd_demo` | 11 tests, OK |
| 27B distillation library | `cd verlx && python -m unittest discover -s tests` | 340 tests, OK (1 skipped) |
| Sandhia unit tests | `python -m unittest discover -s distillation/tests -t distillation/tests` | 40 of 42 pass here. The 2 errors need review-data files kept in her repository; all 42 pass on her full repository at the pinned commit. |
| Janhavi and Mina scripts | Python syntax parse of all `.py` files and of the notebook's code cells | All parse |
| Mina saved outputs | Count `natural` in `results/*_evaluation*.jsonl` | T0 5, S 5, D1 8, D2 50, matching her metrics files |
| Shared task file | sha256 of `results/final_tasks.json` in [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation) and `data/final_tasks.json` in Janhavi's course code package (not public) | Identical (`63eff33f…`) |

**Environment:**
- Python 3.13.5, torch 2.12.0 and transformers 4.57.6 for the Stage 1 harness and the demo;
- transformers 5.17.0 for `verlx`.

**Module paths:** every suite above was run inside the consolidated layout, so the relative imports and paths work there.

## Runnable with GPUs (not rerun here)
| Track | Needs | Entry points |
|---|---|---|
| 27B | 24 GB A30-class GPUs; `Qwen/Qwen3.8-27B` at the pinned revision; the 173 GB FP8 teacher; Slurm | `mubashir_27b/docs/REPRODUCE.md`, `mubashir_27b/slurm/`, `mubashir_27b/verlx/slurm/` |
| 0.6B / 1.7B | One 24 GB GPU per run; Qwen3-0.6B/1.7B/8B; MBPP from Hugging Face | `README.md` in Janhavi's course code package (not public). `turing_term.py`, then `turing_d2.py`. Set your own Slurm account. |
| 4B | One GPU with enough memory for Qwen3-4B training and for Qwen3-8B scoring | [Mina's repository](https://github.com/minakfahmy/verl-x-termination-distillation) (see `mina_4b/`): `generate_s_rollouts.py` → `train_s.py` → `score_d1_teacher.py` → `prepare_d1.py` → `train_d1.py` → `inspect_d2_stops.py` → `probe_d2.py` → `score_d2_teacher.py` → `train_d2.py` → `evaluate_*.py` |
| Efficiency pilot | A30 GPU; Slurm; the CodeSearchNet archive; her train and validation JSONL (in her repository) | `README.md` in [Sandhia's repository](https://github.com/Sandhia21/d1) |

## Cannot be rerun or re-verified from this repository
- **Registered K = 2 evaluation:** not completed. Its materials are restricted and are not here.
- **Registered D2:** withdrawn and never trained.
- **0.6B / 1.7B results:** the raw outputs and adapters were not provided, so the counts are as reported.
- **4B trained-arm re-evaluation:** the adapters and teacher-score tensors are not included, so this needs retraining.
- **Efficiency-pilot correctness:** never scored. The per-case outputs are in Sandhia's repository.
- **Bit-exact retraining:** none of the tracks guarantees it. 0.6B/1.7B use non-deterministic kernels, and each arm was run once.

## Safety note
Janhavi's and Mina's graders execute model-generated code in a subprocess with a timeout, with no network or filesystem isolation. Run them only inside an isolated container or VM.
