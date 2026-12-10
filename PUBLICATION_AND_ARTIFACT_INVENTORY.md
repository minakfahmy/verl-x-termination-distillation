# Publication and artifact inventory (2026-12-09)

Where every research artifact of the ULTRON / VERL-X project lives, who can access it, and why.

## 1. Code
| Artifact | Location | Visibility | Notes |
|---|---|---|---|
| 27B implementation (training, teacher scoring, FP8 loading and dequantisation, bucketed KL, deterministic two-GPU QLoRA, checkpoint recovery, tensor integrity, sandbox, graders, evaluation harness, statistics, P0–P3 pilot tooling, GPU benchmarks, SWE-bench Pro pilot tools, 35 sanitized Slurm job scripts) | [`mubashir_27b/`](mubashir_27b/) | **Public** (Apache-2.0) | 319 files, 214 Python files, **801 CPU tests** (Stage 1 289, toy demo 11, KD library 501), all passing. Classification: [`mubashir_27b/ARTIFACT_CLASSIFICATION.md`](mubashir_27b/ARTIFACT_CLASSIFICATION.md) |
| 27B protocol modules (calibration, decision rules, qualification gates, release rules) and the GPU entry points that depend on them; 83+ internal test modules; dev and P0 fixtures; run records (P1–P3, GPU benchmarks, sandbox) | private research repository `VERLX-Harness` | **Private: academic submission** | They encode sealed rule commitments, need private data, or contain cluster identifiers. Included in the instructor's private copy (§4). A sanitized public version is possible only after the registered study is formally closed |
| Held-out confirmation pool (342 files), seed commitment, held-out selection procedure, K = 2 records and checkpoints manifest, authorization (signing) log | private research repository | **Restricted** (not shared, even privately) | Sealed evaluation and custody material. Disclosed here by category only |
| Stage 1 baseline harness | [`mubashir_27b/ultron_eval/`](mubashir_27b/ultron_eval/) | Public | The AIE-1.0 benchmark tasks and Stage 2A/2B tooling stay private (benchmark integrity) |
| Research planning: proposal, technical design, memos | private repositories `ULTRON-Research` and `ULTRON-DOCUMENTATION` | Private: academic submission on request | Superseded plans and internal notes |
| Mina Fahmy: 4B code and saved outputs | [her repository](https://github.com/minakfahmy/verl-x-termination-distillation); documentation in [`mina_4b/`](mina_4b/) | Her repo is public, with no licence yet | Full copy in the private team repository and the Canvas ZIP |
| Janhavi G. Belnekar: 0.6B/1.7B code | course code package; documentation in [`janhavi_0.6b_1.7b/`](janhavi_0.6b_1.7b/) | Private: academic submission | Full copy in the private team repository and the Canvas ZIP |
| Sandhia Maheshwari: efficiency-pilot code | [her repository](https://github.com/Sandhia21/d1); documentation in [`sandhia_d1/`](sandhia_d1/) | Her repo is public, with no licence yet | Full copy in the private team repository and the Canvas ZIP |
| Complete team repository (all four tracks' code, history) | `machackgo/CS541-ULTRON-Final-Project-Private` | **Private: academic submission** | Snapshot in the Canvas ZIP |
| Planned work: RL (GRPO/RLVR, RLAIF), adaptive FAST/THINK/DEEP routing, agentic inference | design notes only (private) | — | **Not implemented as experiments.** Small development pilots only; listed as future work |

## 2. Models (Hugging Face)
Collection: https://huggingface.co/collections/MOHDMUBASHIR/ultron-verl-x-termination-aware-distillation

| Repository | Type | Size | Stage / experiment | Visibility | Licence | Notes |
|---|---|---|---|---|---|---|
| [ULTRON-27B-S](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-S) | LoRA adapters (safetensors), 3 seed pairs, step 295 | 1.40 GB | S (verified self-training) | Public | Apache-2.0 + Qwen notice | Released under signed entries 57/58 |
| [ULTRON-27B-D1](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D1) | LoRA adapters, 2 seed pairs, step 295 | 0.93 GB | D1 (bucketed-KL distillation) | Public | Apache-2.0 + Qwen community licence | Pair 2 incomplete, not released |
| [ULTRON-27B-D2](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2) | adapter + 1 resumable checkpoint (.pt) | 1.87 GB | D2-pilot | Public | same | The .pt is a pickle; use the safetensors adapter |
| [ULTRON-Pilot-Models](https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models) | adapters + 11 checkpoints (.pt) | 18.69 GB | engineering and pilot runs | Public | same | Pickles alongside safetensors adapters |
| [ULTRON-27B-Intermediate-Adapters](https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters) | 41 adapters (safetensors only) | 19.15 GB | intermediate steps | Public | same | The weights-only alternative to the checkpoints repo |
| [ULTRON-Intermediate-Checkpoints](https://huggingface.co/MOHDMUBASHIR/ULTRON-Intermediate-Checkpoints) | 43 optimizer checkpoints (.pt) + adapters | 79.43 GB | intermediate steps (resumable) | Public, **gated** (manual) | same | Pickles: gated on purpose; use Intermediate-Adapters |
| ultron-k2-archive-private | dataset: K = 2 records, checkpoints | 10.28 GB | registered K = 2 run | **Private: restricted** | — | Custody (entry 57) |
| ultron-archive-research | dataset: research records, configs, environment specs | 5.84 GB | archive | **Private** | — | Contains environment files and cluster records: not publishable as a whole |
| ultron-archive-owner-only | dataset: owner records, encrypted backups | 0.04 GB | archive | **Private** | — | Owner only |
| ultron-archive-models | (empty) | 0 | — | Private | — | Unused |

- **Base models are not re-uploaded.** Student: `Qwen/Qwen3.8-27B` @`1d4bf0f2`. Teacher: `Qwen/Qwen3.8-Flash-Next-FP8` @`236dfdf2`. Load the base model, then apply an adapter (see each model card).
- **Teammates' models:** none on Hugging Face yet. They will be linked when the authors publish them.

## 3. Reports and results
| Artifact | Location | Visibility |
|---|---|---|
| Final report (co-authored, 4 pages + appendices A–K, including the AI-use disclosure in Appendix K) | Canvas submission; private team repository | Course / private |
| Exploratory 27B report and the public intermediate report | [`mubashir_27b/reports/`](mubashir_27b/reports/) | Public |
| Per-track results with verification levels | [README §6](README.md#6-results), [`docs/RESULTS.md`](docs/RESULTS.md) | Public |

## 4. Instructor access to private material
1. **Canvas ZIP:**
   - the final report;
   - the complete team implementation (all four tracks);
   - the private academic copy of the 27B research code: everything except restricted items, with one personal identifier redacted.
2. **GitHub:** read access to `machackgo/CS541-ULTRON-Final-Project-Private`, granted on request. The owner runs `gh api -X PUT repos/machackgo/CS541-ULTRON-Final-Project-Private/collaborators/<instructor-github-username> -f permission=pull`.
3. **Hugging Face private archives:** shared on request through a temporary private organization or a direct file transfer. Restricted K = 2 custody material is excluded.
