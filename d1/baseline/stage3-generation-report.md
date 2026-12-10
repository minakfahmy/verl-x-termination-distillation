# Individual Qwen baseline evaluation report

**Status:** NOT_EVALUATED. This is an unchanged BF16 Qwen2.5-Coder-1.5B-Instruct baseline, not a distilled model.

## Provenance
- Manifest: `baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl`
- Manifest SHA256: `d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f`
- Raw generations: `baseline/runs/eval-2528353/raw_outputs.jsonl`
- Raw output SHA256: `77b8cff79d364a44affffb63bbadaec63081b18197e66a54ea704d355ee5591a`
- Verified BF16 smoke run: Slurm job 2528025 (one prompt only)
- Approved dataset name, version, split, prompt policy, and GPU Slurm job: **record separately from team approval and actual logs**

## Generation results
- Tasks in manifest: **20**
- Raw outputs: **20**; missing: **0**
- Successful generations: **20**; generation errors: **0**
- EOS among successful generations: **12**, 60.00%
- Token cap among successful generations: **8**, 40.00%
- Mean generated tokens (includes EOS): **195.7000**
- Mean generation time in seconds (excludes model load): **4.2555**

## Correctness
- Scorer status: **NOT_EVALUATED**
- pass@1: **NOT MEASURED**
- Scorer passing tasks: NOT MEASURED
- Scorer errors: NOT MEASURED

## Stopping and completion (independent rubric)
- Rubric status: **NOT_REVIEWED**
- Task completion: **NOT MEASURED**
- Premature stopping: **NOT MEASURED**
- Overlong reasoning: **NOT MEASURED**

**Important:** EOS does not establish correct or complete code. Token cap does not itself establish overlong reasoning.

**Research scope:** Individual, supplemental Qwen study; separate from the team's untested central D2-versus-D1 hypothesis.
