# Reproduction guide

## 1. CPU checks (any machine, no weights downloaded)
```bash
git clone https://github.com/machackgo/ULTRON-VERLX && cd ULTRON-VERLX
python3 -m venv .venv && . .venv/bin/activate
pip install torch transformers peft safetensors numpy
python -m unittest discover -s tests -t .                     # Stage 1 harness
python -m unittest discover -s examples/termination_kd_demo   # toy re-implementation of the method
(cd verlx && python -m unittest discover -s tests)             # distillation library
```
The exact counts from the release check are in `docs/RELEASE_CHECK.md`. On macOS, the Seatbelt sandbox tests (about 30) must run under a plain interpreter that is not a virtual environment (for example an Anaconda or python.org install); from any virtual environment they fail, because the sandbox profile admits only `sys.prefix`. On other systems they skip.

## 2. GPU environment (as used on the cluster)
- **Python:** 3.11.
- **Pinned packages:** `env/ultron-gpu-py311.lock.txt` (80 exact pins: torch 2.14.0, transformers 5.17.0,
  peft 0.21.0, bitsandbytes 0.50.2, accelerate 1.15.0, safetensors 0.8.0, …). Install with
  `pip install -r env/ultron-gpu-py311.lock.txt`, and adapt the CUDA wheels to your GPU.
- **Extra pins for the student's linear-attention layers:** `flash-linear-attention==0.5.2`, `causal-conv1d==1.7.0` and
  `einops==0.8.1`, as enforced by `verlx/slurm/kd_pins.json`.
- **Hardware:** NVIDIA A30 (24 GiB):
  - one GPU for streamed teacher scoring;
  - two GPUs with host-staged placement for 12k-token adapter training.

## 3. Models and data
- **Student:** `Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- **Teacher:** `Qwen/Qwen3.8-Flash-Next-FP8@236dfdf285828023ca3bcd3f37366c58a3469b13`.
- **Training data:** verified solutions to public programming problems (CodeContests training split and related public
  sources). The data-source study (`docs/data/DATA_SOURCES_PROVENANCE_20261028.md`) lists URLs, revisions and file hashes of
  the public sources considered, both training and evaluation candidates.
- **Released adapters, their training configuration and loading code:** `docs/MODELS.md`.

## 4. Re-running training: what this release does and does not allow
- **The library implements all three arms** (`verlx/verlx_harness/kd/trainer.py`):
  - S: λ = 1;
  - D1: λ CE + (1 − λ) bucketed KL;
  - D2: D1 on stop-shortened examples;
  - D2-pilot reweighting: `TrainConfig.close_weight`.
- **The released adapters' exact configuration** is listed in `docs/MODELS.md`.
- **The GPU command-line entry points and research-window drivers that launched the runs are not included.** They
  import the registered study's protocol modules (see `verlx/PROVENANCE.md`).
- **The library is a 2026-11-09 snapshot** that predates the research runs. Its trainer accepts diagnostic schema 3
  only, whereas the research runs recorded schema 5.
- **What this means:** this release lets you study and reuse the method and load the trained adapters. It does not
  re-run the original training jobs byte for byte.

## 5. Evaluation
- **Harness:** the sandboxed grader (`verlx/verlx_harness/graders/`, `verlx/sandbox/`) and the Stage 1 harness are
  included.
- **Test material:** the project's held-out test items are not public. Use public benchmarks for your own evaluation.
