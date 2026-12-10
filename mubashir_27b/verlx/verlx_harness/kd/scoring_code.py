"""The scoring-code digest a J-T1 qualification binds (independent review R1 H2, Phase 5.6).

Before: qual_identity bound `code_commit`, so ANY later commit (a trainer fix, a doc) made every passing J-T1 report
refuse the scoring run. Now it binds `scoring_code_sha256`: a digest over a FIXED list of files that determine the
teacher scores a store holds, or the checks that decide whether those scores are admitted. `code_commit` is still
recorded (informational) in the reports and store manifests.

SCORING_FILES, and why each is on it:
  verlx_harness/kd/teacher.py          StreamedTeacher forward, micro-batching (plan_groups / make_batches), records,
                                       validate_scores: produces every stored number
  verlx_harness/kd/fp8.py              block-FP8 -> bf16 dequantisation of every teacher weight
  verlx_harness/kd/ckpt.py             checkpoint tensor -> parameter mapping, layer state, pins / provenance
  verlx_harness/kd/pins/qwen38_pins.json  the pinned teacher revision and file hashes ckpt verifies against
  verlx_harness/kd/layerdiag.py        fp32 kwargs, Recorder and structural checks used by the J-T1 arms and c4check
  verlx_harness/kd/losses.py           kl_buckets: the KL_b statistic C3 / C4 and c4check measure
  verlx_harness/kd/qualv2.py           J-T1 arms (F, P, F32), student KL_b, C4 rule (gated in c4check)
  verlx_harness/kd/qualv3.py           the J-T1 v3 criteria (what "qualified" means)
  verlx_harness/kd/c4check.py          B-3 fidelity re-check of stored scores
  verlx_harness/kd/scorestore.py       run_scoring super-batching (batch composition changes bf16 rounding), the
                                       record format, put / get checks
  verlx_harness/kd/signals.py          the admission checks real training applies to stored signals
  tools/kd_teacher.py                  score / c4check entry points, real_preflight, check_qual, qual_identity
  tools/kd_teacher_qualv3.py           the J-T1 v3 runner (how the report is produced)
  slurm/kd_common.sh                   the environment every real teacher job runs in (python, threads, preflight)
Deliberately NOT on it: trainer / kd_train / calpilot / trainpilot / probes / analysis / drivers / eval code, the
data tools (clearance, isolation, screening, dataset, student_traces, ...) and docs. They decide which rows are
scored or how scores are used, never the score values; their own manifests and digests bind them. Settings that
change scores without a file change (dtype, attn, k, micro_batch_tokens, offloading, GPU class, teacher files) are
separate keys of qual_identity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCORING_FILES = (
    "verlx_harness/kd/teacher.py", "verlx_harness/kd/fp8.py", "verlx_harness/kd/ckpt.py",
    "verlx_harness/kd/pins/qwen38_pins.json", "verlx_harness/kd/layerdiag.py", "verlx_harness/kd/losses.py",
    "verlx_harness/kd/qualv2.py", "verlx_harness/kd/qualv3.py", "verlx_harness/kd/c4check.py",
    "verlx_harness/kd/scorestore.py", "verlx_harness/kd/signals.py", "tools/kd_teacher.py",
    "tools/kd_teacher_qualv3.py", "slurm/kd_common.sh",
)


class ScoringCodeError(RuntimeError):
    pass


def file_digests(root=REPO, files=SCORING_FILES) -> dict:
    out = {}
    for rel in files:
        p = Path(root) / rel
        if not p.is_file():
            raise ScoringCodeError(f"scoring-code file missing: {rel}")
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def scoring_code_sha256(root=REPO, files=SCORING_FILES) -> str:
    """sha256 over 'path<TAB>sha256(file)' lines in the fixed list order (byte content, not mtime or git state)."""
    d = file_digests(root, files)
    return hashlib.sha256("".join(f"{k}\t{d[k]}\n" for k in files).encode()).hexdigest()
