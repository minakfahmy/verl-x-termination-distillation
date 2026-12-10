# Dataset sign-off

Use the [v3 decision sheet](../full-dataset-review/final-approval-v3/decision-sheet.md) and [v3 attestation](../full-dataset-review/final-approval-v3/batch-attestation-pending.json) for the current 200/40 candidate. The v2 review below records the prior scope.

## Prior v2 review

The audit found 200 train and 40 validation prompts, 240 unique URL-derived IDs, no prohibited `stats.py` or `pstat.py` rows, no source-AST or near-description duplicates, and no shared repositories across splits. Every row has a requested function signature and cached pinned source and notice hashes. Automated checks do not establish standalone implementability or legal scope.

| Scope | Decision required |
| --- | --- |
| Eight regular train batches (190 rows), two regular validation batches (39 rows) | Confirm contract quality, applicable MIT source coverage and attribution, and semantic separation for each batch. Cross-reference the exact batch scope and documented evidence. |
| `wrap`, `dict_factory`, `distance_to_end`, `split_extension` | Confirm replacement contracts and MIT notice coverage. GraphQL attribution differs, ORB differs only by newline encoding, and Trimesh copyright year differs. Retain pinned text. |
| `is_autosomal`, `write_graph`, `get_volumes_from`, `execute` | Confirm the intentionally narrowed contracts, including file writes and caller-supplied object assumptions. |
| `max_interval_intersec`, `absolute_abundance` | Decide the two semantic flags. The tasks compute interval overlap and per-sample abundance, while the flagged pilot tasks compute a minimum and count positives. |
| `prune_empty_node` | Confirm the exact replacement for GPLv2 `pl`, the clarified object contract, and the pinned MIT notice. |

Review the [exact cases](../full-dataset-review/final-approval-v2/decision-sheet.md), [targeted findings](../full-dataset-review/targeted-sign-off.md), [source and notice ledger](../full-dataset-review/final-approval-v2/reserve-evidence.json), and [prior scope evidence](../full-dataset-review/amendment-final/notice-checks.json). The [batch scopes](batch-scopes.json) list exact IDs. The [approval evidence](approval-evidence.json) ties each ID to exact prompt bytes, source evidence and automated results. Consult the [v2 packet](../full-dataset-review/final-approval-v2/review-packet.json) for full prompts.

Copy [batch-attestation-pending.json](batch-attestation-pending.json) using the first Windows command in [COMMANDS.md](COMMANDS.md). Fill in your identity and actual approval reference. For each of 21 entries, retain its scope hash, mark the decision `APPROVED` only if you accept that whole scope, and record the three evidence fields. Use references to the reviewed findings with concrete decisions for license and attribution, prompt quality, and pilot separation. If a row remains unresolved, leave its batch pending and revise the selection or scope before export. The tool expands genuine attestations to exporter rows, checks the packet and prompt bindings, and writes a new approval file without overwriting the existing unsigned record.
