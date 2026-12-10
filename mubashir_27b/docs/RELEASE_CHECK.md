# Release check (2026-12-04)

## Tests (macOS, Python 3.11, torch 2.15.0, transformers 5.17.0, peft 0.21.0)

| Suite | Command | Result |
|---|---|---|
| Stage 1 harness | `python -m unittest discover -s tests -t .` | 137 tests, OK, 8 skipped |
| Toy re-implementation | `python -m unittest discover -s examples/termination_kd_demo` | 11 tests, OK |
| Distillation library | `cd verlx && python -m unittest discover -s tests` | 340 tests, OK, 1 skipped (Linux-only container test) |

With transformers 4.57 the three `test_kd_trainer` classes error at import (`Qwen3_5ForCausalLM` missing), so use
transformers ≥ 5.17.

## Content checks run before publication
- **Secrets:** gitleaks over the full tree; 0 findings.
- **Personal and site data:** a search for cluster user names, e-mail addresses, Slurm accounts, cluster host names,
  job ids and private-key or token patterns. The Stage 1 manifests, Slurm scripts and notes had their user paths, host
  names, job ids and Slurm account replaced by placeholders (`<user>`, `<gpu-node>`, `<job-id>`, `SBATCH_ACCOUNT`).
  What remains is synthetic test values, container mount paths and generic login-node names (`login-01`) in code
  comments. The report PDF also names the WPI Turing cluster and carries the lead author's WPI e-mail.
- **Digests:** every 64-hex string was checked against the project's private authorization records. The one match is
  the public base model's file-tree digest. The held-out-superset and frozen-configuration digests stay redacted, as in
  the reviewed export (`verlx/PROVENANCE.md`).
- **Excluded categories** (see `docs/RESULTS_AND_STATUS.md`):
  - held-out items, pools and fixtures;
  - protocol modules and the GPU entry points that import them;
  - custody records, outputs and grades;
  - private reviews;
  - teammates' work;
  - credentials.
- **Independent review:** a separate reviewer checked the exact tree before publication, with verdict
  GO-WITH-FIXES. Its blockers (cluster identifiers in Stage 1 files; a report PDF quoting withheld protocol details) and
  minor points were fixed, or the item was removed, before the push.
- **Report (added 2026-12-04, second commit):** the intermediate report's public version was rebuilt from its
  LaTeX source with the redactions listed in `docs/RESULTS_AND_STATUS.md`. Text extraction finds none of the removed
  digests, job ids or pool details, and the page count is unchanged (11).
- **History:** the first commit is a fresh single commit (no earlier history). The second commit adds the public report
  and these documentation updates. There are no tags, releases or LFS objects.

## Update of 2026-12-06 (third commit)
- **Stage 1 completed from the private `ULTRON-Core` repository** (commit `a18fb43`).
  - **How.** 100 files were selected and copied fresh, with no history: 63 are new or changed, and 37 equal the first commit's files.
  - **What it adds:** the Hugging Face inference backend that the library's GPU paths import (`ultron_eval/backends/hf.py`), repeatability and memory gates, the B5B / B5C protocols, scorers and results, a macOS Seatbelt sandbox, and their tests.
  - **Excluded:** the AIE-1.0 benchmark (hidden probes, reference solutions, frozen splits), its tools and tests, and the Stage 2A / 2B planning documents.
  - **Redaction.** User names, scratch paths, node names, job ids, login hosts and the Slurm account were replaced by the same rules as in the first commit. The redaction script reproduces the first commit's redactions exactly on the nine files the two share.
- **Tests (macOS 26.6):**

  | Suite | Interpreter | Result |
  |---|---|---|
  | Stage 1 harness | Python 3.13.5, torch 2.12.0, transformers 4.57.6 | 289 tests, OK, 12 skipped |
  | Toy re-implementation | Python 3.11.14, torch 2.15.0, transformers 5.17.0 | 11 tests, OK |
  | Distillation library | Python 3.11.14, torch 2.15.0, transformers 5.17.0 | 340 tests, OK, 1 skipped |

  The Seatbelt tests (about 30) must run under a plain interpreter, not a virtual environment: the sandbox profile admits only `sys.prefix`. From a virtual environment they fail; with the Anaconda install they pass.
- **Digests changed by redaction.** In this public copy the B5C evaluator code digest is `03676b18…`, not the frozen `6acb2001…`. The only difference is a job id redacted in a comment of `ultron_eval/sandbox.py`, so `tools/b5b.py` reports that mismatch on the public copy. The digests of `configs/b5b/protocol.json` and `configs/b5c/protocol.json` also differ from the frozen ones, because their node name, Slurm account and partition are redacted; the generation-code digest is unchanged (`abdc7a91…`).
- **Content checks.** gitleaks over the full tree found 0 leaks. The identifier search found no user name, cluster host, job id, node name, Slurm account or partition, or local path in the added files, after an independent review caught the account and partition in two configs, three Stage 1 notes and one test stub, which are now replaced by `<account>` and `<partition>`.
- **Documentation.**
  - The S and D1 adapters are listed with their revisions.
  - The README was rewritten.
  - The exploratory report was added (public version; independent pre-publication review, its fixes applied).
