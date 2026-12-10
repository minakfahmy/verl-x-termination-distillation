"""Assemble the approved v3 Turing transfer directory."""

from hashlib import sha256
from pathlib import Path


def main():
    base = Path(__file__).resolve().parents[1]
    export = base / "manifests/full-200-40"
    review = base / "full-dataset-review/final-approval-v3"
    stage = base / "finish/full-200-40-v3-cs541-20261127"
    sources = [
        export / "train.jsonl", export / "validation.jsonl", export / "provenance.json",
        review / "review-packet.json", review / "batch-attestation.json",
        base / "finish/full-approval.json", base.parent / "baseline/evaluate_baseline.py",
        *(base / name for name in (
            "smoke_manifest.py", "prepare_data.py", "check_smoke_run.py",
            "refill_full_dataset.py", "audit_licenses.py", "build_review_packet.py",
            "prepare_manifests.py", "compare_smoke.py", "teacher_generate.sbatch",
            "score_pilot_apptainer.py", "score_pilot_in_container.py",
            "score_pilot_cpu.sbatch", "submit_distilled_eval.sh", "infer_distilled.sbatch",
        )),
    ]
    payload = {}
    for source in sources:
        data = source.read_bytes()
        if source.suffix in (".sh", ".sbatch"):
            data = data.replace(b"\r\n", b"\n")
        payload[source.name] = data
    expected = {
        "train.jsonl": "08ec0daf09dbe88de25fbb9c0c088e2a55605d0c5084b7c0257f6ab7b3f67e69",
        "validation.jsonl": "52ab179430a7f982ca4dc5da153da305cac3be8c35e3ea30edc6b935e7beed05",
        "provenance.json": "76079c8a4de4150b62ffa45601b4f5a64b7d0a2c18f8f8ba9af5eb015410e824",
        "review-packet.json": "915c4865db7e6c9ce36e9aa9fd0c810a0e8b9848e5402aa3f3dfe66f4fb01c3b",
        "full-approval.json": "337c1a2546035aa5557fc9b8b3f30dd5755ffcc45061dedb997cae5e1a9c8e4f",
        "batch-attestation.json": "195e426b53d8c79d423d76e6c9891e1773f4f72f0ffe820092f5ae009c2b135b",
    }
    for name, digest in expected.items():
        if sha256(payload[name]).hexdigest() != digest:
            raise ValueError(f"{name} differs from the approved export")
    stage.mkdir()
    for name, data in payload.items():
        (stage / name).write_bytes(data)
    checksums = "".join(f"{sha256(data).hexdigest()}  {name}\n"
                        for name, data in sorted(payload.items()))
    (stage / "SHA256SUMS").write_bytes(checksums.encode("ascii"))
    print(f"Staged {len(payload)} files and SHA256SUMS in {stage}")


if __name__ == "__main__":
    main()
