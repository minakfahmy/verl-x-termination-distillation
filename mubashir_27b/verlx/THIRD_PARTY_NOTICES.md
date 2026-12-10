# Third-party notices

## LiveCodeBench (MIT)

`verlx_harness/graders/lcb.py` ports the execution and comparison logic of LiveCodeBench
(https://github.com/LiveCodeBench/LiveCodeBench, commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`, files
`lcb_runner/evaluation/testing_util.py`, `compute_code_generation_metrics.py`, `pass_k_utils.py`,
`lcb_runner/utils/extraction_utils.py`, `lcb_runner/benchmarks/code_generation.py`), with the deviations listed in
the module docstring. Embedded strings taken from the original include the `import_string` prefix of standard
imports and the stdin/stdout driver helpers. LiveCodeBench is licensed under the MIT License, Copyright (c) 2024
LiveCodeBench; the full licence text is in `third_party/LiveCodeBench-LICENSE`.

## Model metadata (`verlx_harness/kd/pins/`)

These files hold metadata only, no weights:

- `qwen38_pins.json`: file names, sizes and git blob hashes of the Hugging Face repositories `Qwen/Qwen3.8-27B`
  (student, revision `1d4bf0f2ff`) and `Qwen/Qwen3.8-Flash-Next-FP8` (teacher, revision `236dfdf285`), as listed by
  the Hugging Face API.
- `flashnext_fp8_config.json`: the teacher's `config.json` at the same revision.
- `flashnext_ngram_buffers_real.json`: a few n-gram hashing buffer values read from two shard headers of the same
  revision (no weights).

Model licences (reviewed for the 2026-12-04 release): the student `Qwen/Qwen3.8-27B` is Apache-2.0; the teacher
`Qwen/Qwen3.8-Flash-Next-FP8` is under the Qwen community licence 1.0, whose notice and conditions apply to adapters
trained on its outputs (shipped with each such adapter on Hugging Face, see `docs/MODELS.md`). Only metadata from
these repositories is recorded here; because the pins include the teacher's `config.json`, the Qwen community licence
1.0 text is included as `third_party/Qwen-community-1.0-LICENSE.txt`. No model weights are distributed in this repository.
