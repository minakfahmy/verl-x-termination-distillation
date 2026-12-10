# Score the completed smoke v4 inference

The original and distilled inference jobs were 2528353 and 2599850. Reuse the staged 20+20 samples. Job 2599850 was submitted directly, so its provenance comes from live `sacct` and the validated existing outputs. Its run directory needs no changes.

## 1. Verify and hash the existing pair

**Windows PowerShell** from the project directory:

```powershell
scp .\distillation\compare_smoke.py .\distillation\score_pilot_apptainer.py .\distillation\score_pilot_cpu.sbatch 'smaheshwari@turing.wpi.edu:/scratch/smaheshwari/sandhia-qwen/distillation/audit-v4/'
```

**Turing Bash** in an authenticated session:

```bash
set -euo pipefail
set -o noclobber
cd /scratch/smaheshwari/sandhia-qwen
audit_python="$PWD/.venv-kd-smoke/bin/python"
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
base=baseline/runs/eval-2528353/raw_outputs.jsonl
new=distillation/runs/merged-eval-2599850/raw_outputs.jsonl
pair=distillation/audit-v4/paired-2599850
pair_evidence=distillation/audit-v4/paired-2599850-evidence.json
verification=$("$audit_python" -B distillation/audit-v4/compare_smoke.py verify-pair \
  --manifest "$pilot" --baseline-raw "$base" --distilled-raw "$new" \
  --distilled-job 2599850 --paired-dir "$pair")
printf '%s\n' "$verification"
if [[ -f "$pair_evidence" ]]; then
  diff -u "$pair_evidence" <(printf '%s\n' "$verification")
else
  printf '%s\n' "$verification" > "$pair_evidence"
fi
```

This read-only validation of the original inputs checks Slurm completion, all task IDs, policy and prompt hashes, and byte-for-byte sample reconstruction. The separate evidence captures SHA-256 for the manifest, both raw files and both staged samples. It records the number of differing outputs without classifying correctness. Reuse existing matching evidence. Expected baseline sample SHA-256 is `6a03a935877dc335c3bc3dd036ac5847dd333d5649b815c21d079fafef4d1b4f`; expected distilled sample SHA-256 is `baeba962a6263f215a2bb80dda8fbeef8710643d29390e2af563b6c8a96bd086`.

## 2. Pin the benchmark and authorize the sandbox

Use the publisher's **MBPP+ data v0.2.0** `MbppPlus.jsonl.gz` asset and **EvalPlus harness v0.2.0**. The harness defaults to MBPP+ v0.1.0, so the runner uses an explicit override. The publisher's standard v0.2.0 asset was fetched locally as inert bytes. All 20 task IDs and entry points matched the frozen manifest and had nonempty base and plus inputs. The alternate OriginFmt and NoExtreme assets are outside this workflow. [Official MBPP+ v0.2.0 assets](https://github.com/evalplus/mbppplus_release/releases/expanded_assets/v0.2.0) · [Pinned harness](https://github.com/evalplus/evalplus/tree/v0.2.0)

| Asset | Verified digest |
| --- | --- |
| Published gzip SHA-256 | `af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63` |
| Exact uncompressed 20-task subset SHA-256 | `7442f720e3502ed2ab8764d58c6ed5eadfe3f09f3bff81582130e3e3f6fc1242` |
| Archived sorted-key subset SHA-256 | `d32c089722ef72e9037ab5f06eccaf39d684e49704afddf32088b1f88645042d` |
| EvalPlus subset MD5 | `bb87bc43a441645687d940b67ad0babc` |

Both hashes were reproduced from the official standard asset in frozen manifest order. The first subset preserves the publisher's row bytes. Applying `json.dumps(row, sort_keys=True, ensure_ascii=False)` and appending one LF per row produces the archived hash exactly. This establishes the same task order and decoded content for the matching archive digest. Both remain separate byte artifacts. The runner mounts the publisher-row subset, whose SHA-256 and MD5 are recorded above. The distinct EvalPlus **0.3.1** reference is an alternative harness version. There is no evidence that either arm was scored with it. This protocol selects **harness 0.2.0** with an explicit **data v0.2.0** override. Preserve historical version references as written.

**Turing Bash** for inert staging, in the project session above. Reuse the publisher file if present. If login-node download is disallowed, stage the same verified asset from a permitted transfer host.

```bash
source_asset=distillation/audit-v4/MbppPlus-v0.2.0.jsonl.gz
source_sha=af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63
if [[ ! -e "$source_asset" ]]; then
  curl --fail --location --silent --show-error \
    https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz \
    --output "$source_asset"
fi
benchmark=distillation/audit-v4/mbppplus-pilot-20.jsonl
"$audit_python" -B distillation/audit-v4/compare_smoke.py benchmark \
  --manifest "$pilot" --dataset "$source_asset" \
  --approved-source-sha256 "$source_sha" --out "$benchmark"
```

**Turing Bash**, to compare the actual on-disk archive against the publisher-derived subset without writing either file. Set `ARCHIVED_BENCHMARK` to the existing archive path.

```bash
"$audit_python" -B distillation/audit-v4/compare_smoke.py compare-benchmarks \
  --manifest "$pilot" --archived "$ARCHIVED_BENCHMARK" --publisher "$benchmark" \
  --archived-sha256 d32c089722ef72e9037ab5f06eccaf39d684e49704afddf32088b1f88645042d \
  --publisher-sha256 7442f720e3502ed2ab8764d58c6ed5eadfe3f09f3bff81582130e3e3f6fc1242
```

### Verify Turing isolation using inert inputs

Apptainer 1.4.1 availability is user-confirmed. Its `none` network configuration normally creates a loopback-only namespace, but this has not been verified on Turing. A scoring owner or Turing administrator must authorize a CPU compute allocation, a specific vetted local SIF with EvalPlus 0.2.0 and an independently approved SIF SHA-256, and an isolated disposable output area with bounded storage. The owner should record the OCI source digest or image build provenance. Validate the actual runtime and cgroup delegation using the inert probe below. The runner requires a Slurm job cgroup, private network/PID/mount/IPC namespaces, loopback-only networking, read-only root and input mounts, private writable output, zero effective capabilities and no-new-privileges, at most two CPUs, 4 GiB of memory with no swap, and at most 128 processes. User and site binds and host environment are suppressed. Failed controls block scoring. If site policy cannot grant the controls, use a course-approved isolated VM or rootless Docker scoring host, with no shared home, project directories, credentials or checkpoints. [Apptainer networking](https://apptainer.org/docs/user/1.4/networking.html) · [Apptainer execution options](https://apptainer.org/docs/user/1.4/cli/apptainer_exec.html)

**Turing Bash**, only after authorization for the CPU probe. Set `EVAL_SIF` to the approved absolute SIF path, `EVAL_SIF_SHA256` to its independently approved digest, and `PROBE_OUTPUT` to a fresh directory in approved bounded storage. The [CPU batch template](score_pilot_cpu.sbatch) requests account `cs541`, partition `academic`, one node, two CPUs and 4 GiB RAM. Confirm these are the authorized allocation values. This mode mounts only inert inputs.

```bash
export EVAL_SIF EVAL_SIF_SHA256
SCORING_OUTPUT="$PROBE_OUTPUT" sbatch --parsable --time=00:05:00 distillation/audit-v4/score_pilot_cpu.sbatch probe
```

Inspect `$PROBE_OUTPUT/probe/container.log`. A successful probe records the actual namespace and cgroup settings. A namespace, mount or limit failure is an isolation blocker. Do not retry with a weaker configuration on Turing.

### Score only after independent authorization

**Turing Bash**, only after the probe passes and the scoring owner approves the actual isolation, benchmark and SIF. Required values are `QWEN_SCORING_APPROVAL` (the scoring approval reference), `SCORING_OUTPUT` (a fresh directory in approved bounded storage), and the approved SIF path and digest above. Use the CPU allocation approved for both arms. This CPU job checks the archived probe hash, runs a fresh inert probe and verifies isolation and mounted data hashes again before each arm.

```bash
export EVAL_SIF EVAL_SIF_SHA256 QWEN_SCORING_APPROVAL SCORING_OUTPUT
QWEN_PROBE_EVIDENCE="$PROBE_OUTPUT/execution.json" sbatch --parsable distillation/audit-v4/score_pilot_cpu.sbatch score
```

The output directory must be new. A failed or interrupted attempt leaves its evidence intact. Review logs and resolve infrastructure failures before publishing. The scoring owner verifies the approved image, dataset, both sample hashes and result hashes and returns the two EvalPlus result JSON files and a trusted `scoring-evidence.json`. Under Apptainer, `image_digest` is the pinned SIF SHA-256 prefixed by `sha256:`. Keep `execution.json` and each container log, and include the execution file digest:

```json
{
  "approval_reference": "<record>",
  "scoring_owner": "<reviewer>",
  "image_digest": "sha256:<64 hex characters>",
  "harness_revision": "v0.2.0",
  "execution_sha256": "<execution.json hash>",
  "dataset_sha256": "<subset hash>",
  "dataset_evalplus_md5": "<subset MD5 from staging tool>",
  "manifest_sha256": "d1fdbfc6bed50c3394d93460033d0d6e64296967a304da894e296aecda56fe0f",
  "arms": {
    "baseline": {"samples_sha256": "<hash>", "results_sha256": "<hash>", "infrastructure_errors": 0},
    "distilled": {"samples_sha256": "<hash>", "results_sha256": "<hash>", "infrastructure_errors": 0}
  }
}
```

The zero counts above are required for a publishable comparison. Enter them only after verification. Use the actual arm results from `$SCORING_OUTPUT/{baseline,distilled}/samples_eval_results.json`.

## 3. Generate the paired report from verified results

**Turing Bash** in the existing project session, after trusted scoring artifacts return:

```bash
accounting=distillation/audit-v4/scoring-2599850-accounting.txt
sacct -j 2528353,2599771,2599772,2599785,2599850 -P \
  -o JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS,TRESUsageInMax > "$accounting"
```

**Turing Bash**. Use the verified teacher and student audit JSON paths from the execution runbook. Set the two result paths and scoring evidence path to the returned files. The GPU snapshot option is omitted because the direct job may have none.

```bash
report=$("$audit_python" -B distillation/audit-v4/compare_smoke.py report \
  --manifest "$pilot" --baseline-raw "$base" --distilled-raw "$new" --distilled-job 2599850 \
  --paired-dir "$pair" --inference-evidence "$pair_evidence" --benchmark "$benchmark" \
  --baseline-results "$BASELINE_RESULTS" --distilled-results "$DISTILLED_RESULTS" \
  --scoring-evidence "$SCORING_EVIDENCE" --accounting "$accounting" \
  --scoring-execution "$SCORING_OUTPUT/execution.json" \
  --teacher-audit distillation/audit-v4/teacher-2599771-2599772.json \
  --student-audit distillation/audit-v4/student-2599785.json \
  --teacher-revision c03e6d358207e414f1eca0bb1891e29f1db0e242)
printf '%s\n' "$report" > distillation/audit-v4/comparison-2599850.md
```

Archive the generated comparison alongside the [research report](final-smoke-report.md). Required result coverage is 20 paired task outcomes. The final MBPP+ metric requires success on both base and plus tests. Distinguish a scorer-reported timeout or failed test from unmeasured causes and from infrastructure failures.
