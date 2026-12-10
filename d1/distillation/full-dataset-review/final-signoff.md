# Full dataset sign-off

The [targeted final review](targeted-sign-off.md) supersedes the earlier packet below. Sign the [v2 unsigned approval form](final-approval-v2/approval-pending.json) against the [v2 review packet](final-approval-v2/review-packet.json). Earlier approval forms bind different prompt bytes.

## Previous approval packet

Use the [final approval decision sheet](final-approval/decision-sheet.md) for the ten exceptions from the amended audit. The [exact review packet](final-approval/review-packet.json) has 200 training and 40 validation rows. The [unsigned approval form](final-approval/approval-pending.json) binds all 240 rows to their prompt hashes and to the packet SHA-256. The [reserve evidence](final-approval/reserve-evidence.json) records pinned source and notice hashes for the four replacements. Use the pinned MIT notices for attribution and explicitly acknowledge that their text hashes differ from the archive catalog. Publisher archives supply corroborating path evidence within their exported scope.

Record the four replacement decisions, four amended-contract decisions, two flagged MBPP+ decisions, and the `prune_empty_node` decision. Sign the remaining unchanged rows in batches by exact scope. Preserve the three pinned MIT notices covering the four reserves and applicable upstream copyright lines. Copy the unsigned form to `approved-full-selection.json` only for recording genuine decisions. Keep unresolved rows pending.

Validate the completed approval record without writing manifests from the project root in **Windows PowerShell**.

```powershell
py -3.12 -B distillation/refill_full_dataset.py --review-packet distillation/full-dataset-review/final-approval/review-packet.json --approved-selection distillation/full-dataset-review/approved-full-selection.json --check-approval
```

After validation and explicit authorization to export, run the same command with `--out-dir distillation/manifests/full-200-40` in place of `--check-approval`. Transfer the two manifests and `provenance.json` to a fresh Turing run directory and verify the transferred manifest hashes against provenance. Follow the [Turing handoff](../full-dataset-handoff.md) with the new packet and output directory, the verified teacher checkpoint, and explicit Slurm authorization.

## Previous amended audit

Use the [amended batch sign-off](amendment-final/batch-signoff.md) for current decisions. The sections below record the earlier audit. The amended draft has 191 training and 39 validation candidates ready for human sign-off, with 9 training and 1 validation candidate held. All approvals are PENDING.

1. Review the proposed `pl` → `prune_empty_node` training swap and its clarified object protocol. The pinned implementation relies only on a mutable branch list, the node's methods collection and the ancestor ID set. The fetched source and MIT notice matched the cached hashes. Preserve the copyright notices for Byron Clark (2010–2012) and Thomas Gläßle (2013–2019) and the full MIT notice where applicable.
2. Resolve the three W&B rows together against the same pinned tree. The API rate-limited the query and the publisher archive omitted vendored source required for the check. `split_lines` needs the vendored component's own notice. Review the Azure notice once for `explode_azure_storage_url`. It identifies MIT-licensed azure-storage-python material, but the inspected function span does not identify whether it derives from that material. Document notice applicability and retain the third-party notice where applicable.
3. Confirm the four held contracts and two semantic pairs in the amended batch sign-off. The held validation row is `execute`. The existing validation reserve needs a self-contained tile/state contract before it can be proposed. No other clean training reserve remains after the proposed swap.
4. Review the sign-off batches by exact task IDs and prompt hashes. Resolve every exception and bind genuine decisions to a refreshed export-eligible packet before running the export commands below.

To reproduce the pending draft from cached notice evidence in a fresh directory, run from the project root in **Windows PowerShell**.

```powershell
py -3.12 -B distillation/amend_full_selection.py --review-dir distillation/full-dataset-review --pilot baseline/manifests/mbppplus-v020-candidate20/manifest.jsonl --notice-cache distillation/full-dataset-review/amendment-final/notice-checks.json --out-dir distillation/full-dataset-review/amendment-reproduced
```

## Historical audit

This review concerns the supplemental Qwen 7B-to-1.5B experiment. The team's registered D2-versus-D1 hypothesis remains separate.

| State of the original selection | Train | Validation |
| --- | ---: | ---: |
| Pinned source and root notice evidence retrieved | 200 | 40 |
| Clean automated screen, recommend accept after review | 95 | 16 |
| Recommend revise | 35 | 11 |
| Hold for evidence | 69 | 13 |
| Recommend reject for confirmed license conflict | 1 | 0 |
| Human approved | 0 | 0 |
| Still pending, excluding the recommended rejection | 199 | 40 |

All rows were checked against the frozen MBPP+ manifest, including ID, normalized names, lexical similarity and conservative concept screening. No automated pilot flags were found. The split/repository separation and duplicate checks passed for the selected rows and the proposed swap. Close semantic equivalence and complete input/output contracts remain human decisions.

## Smallest remaining review set

1. **One exclusion and one swap.** Exclude `pl`, whose pinned [pstat.py header](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/lib/bx_extras/pstat.py#L1-L6) expressly declares GPLv2. The export gate excludes this file along with the prior `stats.py` conflict. Replace it with the existing train reserve `prune_empty_node`, pending human approval. The proposed swap preserves 200/40 and passed the same split, duplicate and pilot screens. The validation reserve remains on hold.
2. **Commits, rather than individual tree requests.** GitHub rate-limited 73 training and 16 validation tree lookups. The [batch index](final-screen/batch-index.json) groups the affected rows, including the validation reserve, by pinned repository commit. Inspect the 36 unique groups using an authorized authenticated GitHub session, or rerun the reviewer with `GH_TOKEN` already set in the environment. Keep the full-license coverage decision pending where a tree remains unavailable. Review the [Azure third-party notice](https://github.com/Azure/blobxfer/blob/3eccbe7530cc6a20ab2d30f9e034b6f021817f34/THIRD_PARTY_NOTICES.txt) against the pinned `explode_azure_storage_url` implementation.
3. **Prompt fixes.** The [decision sheet](final-screen/decision-batches.md) gives the exact prompt and reason for each of the 46 revision recommendations, including unclear contracts, dependency assumptions and source-span context. These can overlap the tree groups. Recheck any altered prompt against the pilot and the full selected set. The current export packet binds unchanged prompt bytes, so incorporate revisions in a new checked packet before approval.
4. **Batch sign-off.** The [batch index](final-screen/batch-index.json) defines five clean batches by exact task IDs and prompt SHA-256 values. Review the factual evidence in [findings.json](final-screen/findings.json). Record file, nested and vendored notice coverage and the reviewer’s semantic and quality decisions for the batch scope. The index hashes are reproducible identifiers for these decisions. Approval must come from the reviewer. Keep any exception outside the approved batch.

## Export and transfer only after approval

The approval JSON must identify the reviewer, approval reference, exact `review-packet.json` SHA-256 and each approved row's task ID, split, prompt hash and substantiated license, quality and overlap evidence. Use the field names in the [full execution handoff](../full-dataset-handoff.md). For batch decisions, reference the reviewed batch digest in each applicable row's evidence. The proposed replacement is already available in the refill packet. The export requires exactly 200 train and 40 validation rows and refuses duplicates or either confirmed GPLv2 file.

**Windows PowerShell**, only after the genuine approval record exists:

```powershell
py -3.12 -B .\distillation\refill_full_dataset.py --review-packet .\distillation\full-dataset-review\review-packet.json --approved-selection .\distillation\full-dataset-review\approved-full-selection.json --out-dir .\distillation\manifests\full-200-40
```

**Turing Bash**, prepare a fresh manifest directory from the project root:

```bash
cd /scratch/smaheshwari/sandhia-qwen
mkdir distillation/manifests/full-200-40
```

**Windows PowerShell**, only after successful export, copy the exact approved bytes:

```powershell
scp .\distillation\manifests\full-200-40\train.jsonl .\distillation\manifests\full-200-40\validation.jsonl .\distillation\manifests\full-200-40\provenance.json 'smaheshwari@turing.wpi.edu:/scratch/smaheshwari/sandhia-qwen/distillation/manifests/full-200-40/'
```

**Turing Bash**, compare these digests to the approved provenance before using the manifests:

```bash
sha256sum distillation/manifests/full-200-40/train.jsonl distillation/manifests/full-200-40/validation.jsonl
```

Preserve the audit and approval record with the applicable source notices. Follow the handoff's teacher and student commands only after separate GPU authorization.
