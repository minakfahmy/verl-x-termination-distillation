# Provenance: `mubashir_27b/`

| | |
|---|---|
| Author | Mohammed Mubashir Uddin Faraz (GitHub `machackgo`), with AI coding assistants (disclosed in the report's Appendix K) |
| Source | https://github.com/machackgo/ULTRON-VERLX, branch `main` |
| Commit | `674ebeaf103424f11a260d035886472e6edcdcf7` ("Add the teammates' small-model MBPP results…") |
| Method | `git archive` of the whole tree at that commit. All files are byte-identical, except that the upstream `README.md` was renamed `ULTRON_VERLX_README.md`. `README.md` and this file were added. |
| Licence | Apache-2.0 (`LICENSE`, `NOTICE`; third-party notices in `verlx/THIRD_PARTY_NOTICES.md`) |
| Release review | Imported as the already-published public release (233 files). On 2026-12-09 it was expanded with 85 files from the private research repository (see below). |
| Imported | 2026-12-09 |

## Expansion (2026-12-09)

- **Source:** private repository VERLX-Harness, branch `kd/p58-lead`, commit `557d3b8887551c2a9b43b9db62b3b01bf97a41ff`, read with `git show` only.
- **Added:** 85 files under `verlx/`: 6 harness modules, 30 tools, 12 test modules, 35 job scripts, and a verbatim third-party checker with its MIT licence (`verlx/tests/lcb_official/`).
- **Changes on the way in:** only identifiers and two redacted digests. Every changed code string was checked by an AST comparison; the list is in `verlx/PROVENANCE.md`.
- **Classification of every source file:** see `ARTIFACT_CLASSIFICATION.md`.
- **Test results in this layout:** 289 + 11 + 501 = 801 tests, all OK (12 + 0 + 1 skipped).

**Documentation edit (2026-12-09).** In `ULTRON_VERLX_README.md` and `CONTRIBUTORS.md`, the AI-assistant product name was removed from the AI-assistance sentence. The disclosure itself is unchanged.
