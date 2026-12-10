# Qwen smoke v3 sign-off and Turing runbook

## Human decisions to record

- [ ] **File-level license and attribution.** Review the 12 pinned source links in [the v3 subset](smoke-subset-review-v3.md). The source evidence covers 11 distinct files from six repositories. The pinned-file hashes and MIT root notice hashes match the recorded evidence, and the inspected commit trees had no nested license or conflicting header along the retained paths. Confirm coverage of the selected code and original docstrings, including any incorporated third-party material. Retain the full copyright and permission notices with copies or substantial portions and keep an attribution record mapping task ID to source path, commit and notice. Keep attribution alongside the run artifacts so the approved prompt bytes stay fixed. The GPL v2 `lss` source is excluded. [MIT license text](https://spdx.org/licenses/MIT.html)
- [ ] **Prompt quality and semantics.** Confirm all 12 exact prompt texts. `fast_exponentiation2` is consistent on the specified domain: for `q >= 2`, the source's initial result of 1 gives the correct answer for exponent zero, and binary exponentiation handles positive exponents. The discrepant `q = 1` case is outside v3. For `histogram`, confirm ordinary truthy callables are intended, or explicitly approve the prompt's broader treatment of a callable that evaluates false. The archived source uses a truthiness check. For `to_triplets`, confirm identity passthrough and the stated first-element restrictions.
- [ ] **MBPP+ separation.** `anagrams` was flagged against `Mbpp/62` but groups strings by character multiset instead of finding a numeric minimum. It also differs from the duplicate-existence predicate in `Mbpp/19`. `to_triplets` was flagged against `Mbpp/65` but preserves or groups input and does no recursive flatten-and-sum. `histogram` produced no automated flag. Manually confirm that a full keyed frequency table is distinct enough from `Mbpp/19` and the positive-only count in `Mbpp/66`. Record accept/reject and the rationale for all three. Reverify any edited prompt.
- [ ] **Freeze the reviewed selection.** Record reviewer, date and explicit approval for the exact v3 review-file hash on Turing, its 8/4 split, attribution and the overlap decisions. Record any separate approval to acquire the teacher, provision a student environment and submit each GPU job. Verification alone does not supply approval.

## 1. Verify the copy and plan the manifests now

Use Bash on Turing. Copy [smoke_manifest.py](smoke_manifest.py) into the same remote `distillation/` directory if it is not already there. Set `BASE_PYTHON` to the absolute path of the confirmed baseline interpreter. The first command only verifies and reports two deterministic prospective manifest hashes. Review order is preserved, prompt line endings are normalized to LF, and the emitted UTF-8 JSONL has exactly `task_id` and `prompt` in every row.

| Item | Locally verified SHA-256 |
| --- | --- |
| v3 review file (raw bytes) | `ae978b0af405f76115374f2eddbfc4a78d5fc24ebcbd1d6d8337155cba262434` |
| Prospective train manifest (8 rows) | `772c2fea7968c1fa2710946f396692a462bc165e0328f09dcd113d87f7bc17e6` |
| Prospective validation manifest (4 rows) | `f1f6fd69a7ca5bbbbec8847ba8c43f297aa8651d0970c5c9846dd54d31270963` |

The copied Turing file has not been checked here. Compare its dry-run hashes with this table. If only the review-file hash differs because of CRLF/LF conversion, record the exact Turing file hash in the approval after confirming both prospective manifest hashes and the reviewed evidence.

```bash
set -euo pipefail
cd /scratch/smaheshwari/sandhia-qwen
: "${BASE_PYTHON:?Set the verified baseline Python executable}"
review=distillation/smoke-subset-review-v3.md
pilot=baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl
"$BASE_PYTHON" -B distillation/smoke_manifest.py --review "$review" --pilot "$pilot"
bash -n distillation/teacher_generate.sbatch
bash -n distillation/train.sbatch
```

Only after recorded human sign-off, set `APPROVED_REVIEW_SHA256` from that approval record and export into a new directory. Compare the hashes with the approved dry run. The hash binds the export to the signed-off bytes.

```bash
: "${APPROVED_REVIEW_SHA256:?Use the hash in the human sign-off record}"
smoke=distillation/manifests/smoke-v3
"$BASE_PYTHON" -B distillation/smoke_manifest.py --review "$review" --pilot "$pilot" \
  --approved-review-sha256 "$APPROVED_REVIEW_SHA256" --out-dir "$smoke"
sha256sum "$smoke/train.jsonl" "$smoke/validation.jsonl"
```

## 2. Provision the approved teacher and isolated student runtime

Check for an existing approved complete local checkpoint first. The proposed teacher pin is `c03e6d358207e414f1eca0bb1891e29f1db0e242`. Its weights total about 15.2 GB. Make room for the staging directory, download cache if used, and the merged student. If acquisition is approved and the snapshot is missing, use the already available `huggingface_hub` on a permitted transfer host or Turing host with egress. Stage outside the baseline under a new path. If egress is unavailable on Turing, transfer the verified directory there and repeat the integrity check. [Pinned Qwen file listing](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/tree/c03e6d358207e414f1eca0bb1891e29f1db0e242)

```bash
export TEACHER_REV=c03e6d358207e414f1eca0bb1891e29f1db0e242
export KD_TEACHER_DIR="$PWD/checkpoints/qwen2.5-coder-7b-instruct-$TEACHER_REV"
df -h "$PWD"

# Only after acquisition approval, and only if the snapshot is missing.
test ! -e "$KD_TEACHER_DIR"
"$BASE_PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
    revision=os.environ["TEACHER_REV"],
    local_dir=os.environ["KD_TEACHER_DIR"],
    allow_patterns=["*.safetensors", "*.json", "merges.txt", "LICENSE"],
)
PY
```

Use publisher commit-tree metadata to verify every required file. Fetch only the metadata on a permitted host and retain a copy beside the approval record. The verifier checks SHA-256 for LFS shards and Git blob hashes for small files. If the metadata or hashes cannot be obtained, checkpoint verification remains blocked.

```bash
export TEACHER_METADATA="$PWD/teacher-tree-$TEACHER_REV.json"
curl --fail --silent --show-error \
  "https://huggingface.co/api/models/Qwen/Qwen2.5-Coder-7B-Instruct/tree/$TEACHER_REV" \
  -o "$TEACHER_METADATA"
"$BASE_PYTHON" - <<'PY'
import hashlib, json, os
from pathlib import Path

p = Path(os.environ["KD_TEACHER_DIR"])
meta = {entry["path"]: entry for entry in json.loads(Path(os.environ["TEACHER_METADATA"]).read_bytes())}
shards = {f"model-{n:05d}-of-00004.safetensors" for n in range(1, 5)}
required = shards | {"LICENSE", "config.json", "generation_config.json", "tokenizer.json",
                     "tokenizer_config.json", "merges.txt", "vocab.json", "model.safetensors.index.json"}
index = json.loads((p / "model.safetensors.index.json").read_bytes())
assert set(index["weight_map"].values()) == shards
for name in sorted(required):
    file, entry = p / name, meta[name]
    assert file.stat().st_size == entry["size"], name
    if entry.get("lfs"):
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = entry["lfs"]["oid"]
    else:
        data = file.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        expected = entry["oid"]
    assert actual == expected, name
assert json.loads((p / "config.json").read_bytes())["model_type"] == "qwen2"
print("Verified pinned teacher files")
PY
"$BASE_PYTHON" -c 'import sys, torch, transformers, safetensors; assert sys.version_info[:3] == (3,12,3); assert torch.__version__ == "2.6.0+cu124"; print(torch.__version__, transformers.__version__, safetensors.__version__)'
"$BASE_PYTHON" -c 'import os; from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained(os.environ["KD_TEACHER_DIR"], local_files_only=True, trust_remote_code=False); assert t.chat_template and t.eos_token_id is not None'
```

Use the existing interpreter unchanged for teacher generation. For training, prefer an already verified separate interpreter with compatible PEFT. Otherwise, after package approval, build a new scratch venv with a hash-pinned offline wheelhouse containing the verified baseline stack and compatible PEFT plus its dependencies. Pin PyTorch to the verified CUDA build and hold the working Transformers version unless the separate training environment is explicitly validated with a different one. A fresh isolated venv avoids changes to baseline packages and avoids relying on whether an existing baseline venv exposes its packages to another venv. `KD_TRAIN_LOCK` is a fully resolved hashed lockfile for Linux and Python 3.12.3, not a request to install the latest PEFT. [Python venv documentation](https://docs.python.org/3.12/library/venv.html) · [PEFT installation documentation](https://huggingface.co/docs/peft/en/install)

```bash
: "${KD_WHEELHOUSE:?Path to approved offline wheelhouse}"
: "${KD_TRAIN_LOCK:?Path to approved hashed training requirements}"
KD_VENV="$PWD/.venv-kd-smoke"
test ! -e "$KD_VENV"
"$BASE_PYTHON" -m venv "$KD_VENV"
KD_TRAIN_PYTHON="$KD_VENV/bin/python"
"$KD_TRAIN_PYTHON" -m pip install --no-index --find-links "$KD_WHEELHOUSE" --require-hashes -r "$KD_TRAIN_LOCK"
"$KD_TRAIN_PYTHON" -m pip check
"$KD_TRAIN_PYTHON" -c 'import sys,torch,transformers,peft,safetensors; assert sys.version_info[:3] == (3,12,3); assert torch.__version__ == "2.6.0+cu124"; print(torch.__version__,transformers.__version__,peft.__version__,safetensors.__version__)'
```

## 3. Submit only the authorized smoke jobs

The teacher script requests one BF16 GPU via `gpumem:24G`, four CPUs, 32 GB RAM and 30 minutes. The student requests `gpumem:16G`, four CPUs, 24 GB RAM and 30 minutes. Both target the confirmed `cs541` account and `academic` partition. Verify scratch is writable and record job authorization before setting the approval flag. [Turing resource guidance](https://docs.turing.wpi.edu/best-practices/resource_allocation/)

```bash
export QWEN_DISTILLATION_APPROVED=YES  # Set only for the authorized jobs.
export KD_PYTHON="$BASE_PYTHON"
export KD_MANIFEST="$PWD/$smoke/train.jsonl"
train_job=$(sbatch --parsable distillation/teacher_generate.sbatch)
export KD_MANIFEST="$PWD/$smoke/validation.jsonl"
val_job=$(sbatch --parsable distillation/teacher_generate.sbatch)
train_id=${train_job%%;*}
val_id=${val_job%%;*}
sacct -X -j "$train_id,$val_id" -o JobID,State,ExitCode
```

Wait for both teacher jobs to report `COMPLETED` and `0:0`. Verify their archived manifests against the approved manifest hashes before joining. Generation is greedy BF16 with a 512-token cap. At least one clean completion per split must survive the join and fit the student’s 1,024-token context. Check counts, filtering reasons and representative outputs before proceeding.

```bash
train_run="distillation/runs/teacher-$train_id"
val_run="distillation/runs/teacher-$val_id"
cmp "$smoke/train.jsonl" "$train_run/manifest.jsonl"
cmp "$smoke/validation.jsonl" "$val_run/manifest.jsonl"
export KD_DATA_DIR="$PWD/distillation/data/smoke-v3-$train_id-$val_id"
"$BASE_PYTHON" -B distillation/prepare_data.py \
  --train-manifest "$train_run/manifest.jsonl" --train-raw "$train_run/raw_outputs.jsonl" \
  --validation-manifest "$val_run/manifest.jsonl" --validation-raw "$val_run/raw_outputs.jsonl" \
  --evaluation-manifest "$pilot" --out-dir "$KD_DATA_DIR"
cat "$KD_DATA_DIR/provenance.json"
```

After the student job is authorized, set `KD_STUDENT_DIR` to the verified local baseline checkpoint with its safetensors and tokenizer. Set `KD_TRAIN_PYTHON` to the separate verified training interpreter. The default run is one epoch with accumulation of eight, so eight usable training examples yield one optimizer update.

```bash
: "${KD_STUDENT_DIR:?Set the exact verified baseline checkpoint path}"
: "${KD_TRAIN_PYTHON:?Set the verified isolated training interpreter}"
export KD_STUDENT_DIR KD_PYTHON="$KD_TRAIN_PYTHON"
export KD_CONFIG="$PWD/distillation/config.json"
student_job=$(sbatch --parsable distillation/train.sbatch)
student_id=${student_job%%;*}
sacct -X -j "$student_id" -o JobID,State,ExitCode
# After COMPLETED and 0:0
student_run="distillation/runs/student-$student_id"
test -d "$student_run/adapter"
test -d "$student_run/merged"
cat "$student_run/metrics.json"
```

Smoke success means finite train and validation losses, a saved adapter and merged model, and provenance for the exact inputs. This run measures pipeline readiness.
