# Model weights

**Hugging Face collection:** https://huggingface.co/collections/MOHDMUBASHIR/ultron-verl-x-termination-aware-distillation

Only the 27B track has published weights. All are LoRA adapters for the 4-bit NF4 student `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.

| Adapter | Link | Revision |
|---|---|---|
| S: verified self-training, seed pairs 0–2, step 295 | https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-S | `d3243120642ef618445bff7becd5c3bffc3bac55` |
| D1: teacher distillation, λ = 0.75, seed pairs 0–1, step 295 | https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D1 | `fad7f10558a8958bd65e6f53d98d6a0ba1e1cb1a` |
| D2-pilot: `</think>` CE ×4/3, step 295 | https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2 | `f5e4cd27fc8edcea07ecabee2594eb500f6388d7` |

Pilot and intermediate adapters, and the training configuration, are listed in `mubashir_27b/docs/MODELS.md`.

The registered K = 2 evaluation of these adapters was **not completed**. Their model cards report no outcome.

**Teammates' models (status 2026-12-09):**

| Track | Owner | Hugging Face | Status |
|---|---|---|---|
| 4B S / D1 / revised D2 adapters | Mina Fahmy | none found | Kept by the author. A copy exists in the team lead's files but is **not** redistributed without her permission |
| 0.6B / 1.7B adapters | Janhavi Gajanan Belnekar | none found | Unavailable (not provided) |
| Distilled Qwen2.5-Coder-1.5B (efficiency pilot) | Sandhia Maheshwari | none found | On the course cluster; not released |

When a teammate publishes a model on their own account, add the link here and to the collection. Their weights are never re-uploaded under the team lead's account.
