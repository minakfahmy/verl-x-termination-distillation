# Targeted review before human sign-off

The supplemental Qwen dataset retains 200 training and 40 validation candidates. The GPLv2 `pl` row remains excluded. The proposed `prune_empty_node` replacement remains pending.

| Prompt | Pinned-source finding and recommendation |
| --- | --- |
| `wrap` | The conditional expression returns an empty string for either `None` or an empty string. A nonempty string is surrounded by the supplied prefix and suffix. Use the clarified wording. |
| `is_autosomal` | Keep the intentional restriction to canonical chromosome strings. The source effectively tests integer conversion, including after stripping certain characters. It accepts some out-of-scope strings such as `chr23`, so the revised prompt does not claim it validates arbitrary chromosomes. |
| `split_extension` | Checked the full pinned `trimesh/util.py`. It casts the filename to a string, matches the first literal case-sensitive suffix from `special`, and otherwise takes the final period-separated component. A preceding period is unnecessary for a special match. A trailing period can yield an empty string. |
| `absolute_abundance` | Require a nonempty genome mapping and equal-length records aligned to the same ordered positive sample totals. The first record field holds the count. The source adds the raw remainder from 100, and the prompt now explicitly preserves that behavior. Confirm semantic separation from Mbpp/66, which counts positive elements. |
| `write_graph` | Uses indexed adjacency, optional indexed labels, and mark sets in the narrowed contract. It creates or truncates the named file, writes DOT in text mode and returns None. The prompt specifies label indexing and directed/undirected marking. |
| `get_volumes_from` | Uses attributes and supplied naming callables, so the task can be implemented against lightweight inputs. It returns ordered mount strings, appends `:ro` to read-only uses, and calls neither Docker nor the filesystem. The prompt describes both inclusion branches and the attached-name variants. |

Confirm the revised contracts and two recorded MBPP+ judgments. Confirm which pinned MIT notices apply to the reserves and retain the applicable copyright and permission notices. Record the replacement and remaining batch decisions in the v2 approval form. Every form field representing approval remains unsigned.

## Replacement notice evidence

The [reserve ledger](final-approval-v2/reserve-evidence.json) contains the full pinned and catalog notice texts, SHA-256 values, and unified diffs. The catalog text came from the verified local archive through the existing opcode-restricted parser. The pinned notices include MIT permission terms, and the checked source headers and ancestor notices in the publisher archives show no superseding terms for the four paths. Recommend applying the following pinned notices, subject to human confirmation of scope and attribution.

| Candidate | Selected file and notice finding |
| --- | --- |
| `wrap` | GraphQL `graphql/language/printer.py`. The pinned MIT notice names Facebook, Inc. and its affiliates, Syrus Akbary, and Christoph Zwerschke. The catalog uses GraphQL Contributors and different project labels. The changed lines concern attribution. |
| `dict_factory` | ORB `orb/core/connection_types/sql/sqlite/sqliteconnection.py`. The Bites of Code MIT text is identical after converting the pinned notice from CRLF to LF. |
| `distance_to_end`, `split_extension` | Trimesh `trimesh/util.py`. Both functions share the pinned MIT notice with Michael Dawson-Haggerty's 2015 copyright. The catalog lists 2019. The diff is confined to that year. |

## Approval and export

Packet SHA-256 `393e2e3d3604dc8dfecdc6c539c0c7c97bcffb3a1e558fdc2674cdd192d941a9`. Use the [decision sheet](final-approval-v2/decision-sheet.md) for exact IDs and revised prompt hashes. Copy the [unsigned form](final-approval-v2/approval-pending.json) to `approved-full-selection-v2.json` only to record genuine reviewer decisions.

**Windows PowerShell**, check the completed form without writing manifests.

```powershell
py -3.12 -B distillation/refill_full_dataset.py --review-packet distillation/full-dataset-review/final-approval-v2/review-packet.json --approved-selection distillation/full-dataset-review/approved-full-selection-v2.json --check-approval
```

**Windows PowerShell**, after that check passes and export is authorized.

```powershell
py -3.12 -B distillation/refill_full_dataset.py --review-packet distillation/full-dataset-review/final-approval-v2/review-packet.json --approved-selection distillation/full-dataset-review/approved-full-selection-v2.json --out-dir distillation/manifests/full-200-40
```
