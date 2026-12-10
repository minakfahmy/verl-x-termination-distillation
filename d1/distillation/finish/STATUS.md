# Full experiment status

| Stage | Verified locally or supplied execution record | Remaining gate |
| --- | --- | --- |
| Dataset | Exact v2 SHA-256, 200/40, cached pinned-source and root-license evidence on all 240, duplicate and partition screens, and 20-task overlap screen | Reviewer signs 10 regular batches and 11 single-row exceptions. The approval record is unsigned. |
| Teacher and student smoke | Turing jobs 2599771, 2599772 and 2599785 completed. Train/validation CE and checkpoints are documented in the smoke report. | Preserve completed runs. |
| Full training | Existing scripts, stage-specific audit, and transfer/submission commands prepared | Authorized export and transfer, teacher and student GPU allocation, and review of actual filtered teacher outputs. |
| Baseline and distilled inference | Original job 2528353 and smoke distilled job 2599850 each produced 20 outputs. Full workflow reuses the historical baseline under its fixed raw SHA-256. | One new authorized inference job for the full merged student. |
| Correctness | Local staging and hash checks tested. No generated solution was executed. | Institutionally approved benchmark use, vetted SIF and hash, authorized bounded CPU allocation, accepted inert probe, and separate scoring authorization. |
| Report | Research report records the available smoke measurements and marks missing metrics as NOT MEASURED. | Append verified full counts, losses, job records and paired correctness after execution. |

[Dataset review](REVIEW_REQUIRED.md) · [Exact commands](COMMANDS.md) · [Research report](FINAL_REPORT.md)

Local checks passed for 39 CPU-only tests, 11 Bash command blocks and five job scripts. The four baseline file hashes and smoke v4 review hash matched the prior recorded values. The packet audit reproduced all 21 scopes. The existing `approved-full-selection-v2.json` still contains 240 pending decisions, with the reviewer and approval reference empty.
