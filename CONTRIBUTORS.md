# Contributors

WPI CS/DS 541 Deep Learning, Fall 2026, team ULTRON. Each member's responsibilities below follow the final report (Appendix J) and the code in this repository.

| Member | GitHub | In this repository | Original code | Research contribution |
|---|---|---|---|---|
| **Mohammed Mubashir Uddin Faraz** (team lead) | [`machackgo`](https://github.com/machackgo) | [`mubashir_27b/`](mubashir_27b/): full implementation | [ULTRON-VERLX](https://github.com/machackgo/ULTRON-VERLX) | 27B track: S, D1 and D2-pilot QLoRA training of Qwen3.8-27B; layer-streamed FP8 teacher scoring and qualification; bucketed KL; deterministic two-GPU training and checkpoint recovery; evaluation harness and sandboxed grader; exploratory 27B comparison; Hugging Face releases; team coordination and report assembly |
| **Mina Fahmy** | [`minakfahmy`](https://github.com/minakfahmy) | [`mina_4b/`](mina_4b/): methodology and results | [verl-x-termination-distillation](https://github.com/minakfahmy/verl-x-termination-distillation) | 4B track on Qwen3-4B-Thinking-2507: T0, S, D1 and revised-D2 training and evaluation; teacher scoring; stop-candidate inspection and probing; the shared 50-task MBPP file and protocol |
| **Janhavi Gajanan Belnekar** | [`Janhavi30052002`](https://github.com/Janhavi30052002) (see note) | [`janhavi_0.6b_1.7b/`](janhavi_0.6b_1.7b/): methodology and results | course code package (private submission) | 0.6B and 1.7B tracks (T0, S, D1, verification-only D2) with the Qwen3-8B teacher; Part 1 Qwen2.5-Coder baseline; paired-bootstrap statistics; independent re-grading of the 4B answers |
| **Sandhia Maheshwari** | [`Sandhia21`](https://github.com/Sandhia21) | [`sandhia_d1/`](sandhia_d1/): methodology and results | [d1](https://github.com/Sandhia21/d1) | Distillation-efficiency track (Qwen2.5-Coder-1.5B student, 7B teacher): data preparation and licence screening, teacher generation, student training, distilled inference, paired efficiency evaluation, EvalPlus scoring preparation and sandbox isolation testing (functional correctness not yet scored) |

## About GitHub's Contributors panel
GitHub's sidebar lists the accounts that authored or co-authored commits **in this repository**. It does not list the research team.
- **Teammates.** Their code and commit histories are in their own repositories (linked above), so they do not appear there.
- **The AI assistant.** AI coding assistants helped prepare this release, under the team lead's direction and review. Their use is disclosed in the final report's AI-use appendix and in the README. On 2026-12-09 the AI co-author lines were removed from the messages of the two original commits. Each commit's files, authors and dates were left unchanged, and the disclosure itself is unchanged.

The table above is the authoritative record of who did the research.

## How the GitHub identities were verified
- **machackgo:** the repository owner.
- **minakfahmy:** profile name "Mina K. Fahmy". This account owns `minakfahmy/verl-x-termination-distillation`, the source of the 4B track (documented in `mina_4b/`), and invited the team lead to it.
- **Sandhia21:** the account the team lead gave. Profile name "Sandhia Maheshwari"; owner of `Sandhia21/d1`, the source of the efficiency track (documented in `sandhia_d1/`). Her commits in that repository are linked to a second account, `sandhia2024`.
- **Janhavi30052002 (note):** profile name "Janhavi Belnekar", with an M.S. in AI at Worcester Polytechnic Institute in the profile README. Janhavi has not yet confirmed this username herself.

## Commit history and attribution
- This public repository contains the 27B implementation and the team documentation. **Teammates' code is not copied here.** It stays in their own repositories, which hold their own commit histories:
  - Mina: https://github.com/minakfahmy/verl-x-termination-distillation
  - Sandhia: https://github.com/Sandhia21/d1
  - Mubashir: https://github.com/machackgo/ULTRON-VERLX
  - Janhavi: a course code package, not public.
- GitHub's Contributors graph counts only commits made in this repository. Teammates are welcome to open pull requests, for example to edit the description of their track.
- No commit here is attributed to anyone who did not make it.

`mubashir_27b/PROVENANCE.md` records the exact source, commit and file-level exclusions of the 27B code.
