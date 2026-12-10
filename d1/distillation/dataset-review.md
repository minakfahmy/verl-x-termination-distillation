# CodeSearchNet dataset review

The proposed training and validation prompts, reserve rows, rejection reasons, and pilot matches are in [dataset-review-packet.json](dataset-review-packet.json). All license and semantic decisions are pending human review.

| Upstream partition | Proposed | Reserve | Rejected after prompt filtering | Shortfall |
| --- | ---: | ---: | ---: | ---: |
| train | 200 | 62 | 50 | 0 |
| validation | 40 | 78 | 4 | 0 |

## Repository shortlist

The shortlist uses repositories confined to one upstream split and with MIT-like root license documents and agreeing URL and record commits. Mixed documents, missing licenses, nested-only signals, and unresolved revisions were excluded. The links below cover the exact revisions in the proposed rows. The JSON also retains license text hashes, source paths and URLs, and repositories with no rows in the proposed batch.

### Train

| Repository | Archive rows | Prompt filter passes | Proposed | Commit-pinned license to verify |
| --- | ---: | ---: | ---: | --- |
| jilljenn/tryalgo | 159 | 67 | 30 | [89a4dd9655e7 LICENSE](https://github.com/jilljenn/tryalgo/blob/89a4dd9655e7b6b0a176f72b4c60d0196420dfe1/LICENSE) |
| orbingol/NURBS-Python | 190 | 37 | 23 | [b1c6a8b51cf1 LICENSE](https://github.com/orbingol/NURBS-Python/blob/b1c6a8b51cf143ff58761438e93ba6baef470627/LICENSE) |
| bxlab/bx-python | 158 | 22 | 19 | [09cb72528480 LICENSE](https://github.com/bxlab/bx-python/blob/09cb725284803df90a468d910f2274628d8647de/LICENSE) |
| knipknap/exscript | 208 | 20 | 11 | [72718eee3e87 COPYING](https://github.com/knipknap/exscript/blob/72718eee3e87b345d5a5255be9824e867e42927b/COPYING) |
| bcbio/bcbio-nextgen | 1682 | 19 | 18 | [6a9348c0054c LICENSE.txt](https://github.com/bcbio/bcbio-nextgen/blob/6a9348c0054ccd5baffd22f1bb7d0422f6978b20/LICENSE.txt) |
| wandb/client | 512 | 19 | 15 | [7d08954ed567 LICENSE](https://github.com/wandb/client/blob/7d08954ed5674fee223cd85ed0d8518fe47266b2/LICENSE) |
| PMEAL/OpenPNM | 320 | 18 | 11 | [0547b5724ffe LICENSE](https://github.com/PMEAL/OpenPNM/blob/0547b5724ffedc0a593aae48639d36fe10e0baed/LICENSE) |
| acorg/dark-matter | 189 | 18 | 12 | [c78a1bf26266 LICENSE](https://github.com/acorg/dark-matter/blob/c78a1bf262667fa5db3548fa7066c4ec14d0551d/LICENSE) |
| pyvisa/pyvisa | 142 | 18 | 10 | [b8b2d4371e1f LICENSE](https://github.com/pyvisa/pyvisa/blob/b8b2d4371e1f00782856aa9176ff1ced6bcb3798/LICENSE) |
| KnowledgeLinks/rdfframework | 230 | 15 | 11 | [9ec32dcc4bed LICENSE.md](https://github.com/KnowledgeLinks/rdfframework/blob/9ec32dcc4bed51650a4b392cc5c15100fef7923a/LICENSE.md) |
| MartinThoma/hwrt | 213 | 15 | 10 | [725c21a3d0f5 LICENSE](https://github.com/MartinThoma/hwrt/blob/725c21a3d0f5a30b8492cbc184b3688ceb364e1c/LICENSE) |
| SBRG/ssbio | 412 | 15 | 14 | [e9449e64ffc1 LICENSE](https://github.com/SBRG/ssbio/blob/e9449e64ffc1a1f5ad07e5849aa12a650095f8a2/LICENSE) |
| robotools/fontParts | 233 | 15 | 6 | [d2ff106fe95f LICENSE](https://github.com/robotools/fontParts/blob/d2ff106fe95f9d566161d936a645157626568712/LICENSE) |
| christophertbrown/bioscripts | 173 | 14 | 10 | [83b2566b3a57 LICENSE](https://github.com/christophertbrown/bioscripts/blob/83b2566b3a5745437ec651cd6cafddd056846240/LICENSE) |

### Validation

| Repository | Archive rows | Prompt filter passes | Proposed | Commit-pinned license to verify |
| --- | ---: | ---: | ---: | --- |
| ihgazni2/elist | 149 | 56 | 12 | [8c07b5029bda LICENSE](https://github.com/ihgazni2/elist/blob/8c07b5029bda34ead60ce10335ceb145f209263c/LICENSE) |
| hobson/aima | 233 | 10 | 2 | [3572b2fb9203 LICENSE.txt](https://github.com/hobson/aima/blob/3572b2fb92039b4a1abe384be8545560fbd3d470/LICENSE.txt) |
| swharden/SWHLab | 201 | 10 | 5 | [a86c3c65323c LICENSE](https://github.com/swharden/SWHLab/blob/a86c3c65323cec809a4bd4f81919644927094bf5/LICENSE) |
| CxAalto/gtfspy | 156 | 9 | 6 | [bddba4b74faa LICENSE.txt](https://github.com/CxAalto/gtfspy/blob/bddba4b74faae6c1b91202f19184811e326547e5/LICENSE.txt) |
| Jammy2211/PyAutoLens | 293 | 9 | 4 | [91e50369c7a9 LICENSE](https://github.com/Jammy2211/PyAutoLens/blob/91e50369c7a9c048c83d217625578b72423cd5a7/LICENSE) |
| ManiacalLabs/BiblioPixel | 143 | 9 | 4 | [fd97e6c651a4 LICENSE](https://github.com/ManiacalLabs/BiblioPixel/blob/fd97e6c651a4bbcade64733847f4eec8f7704b7c/LICENSE) |
| tonyfischetti/sake | 32 | 8 | 3 | [b7ad20fe8e71 LICENSE](https://github.com/tonyfischetti/sake/blob/b7ad20fe8e7137db99a20ac06b8da26492601b00/LICENSE) |
| pybel/pybel-tools | 255 | 6 | 3 | [3491adea0ac4 LICENSE](https://github.com/pybel/pybel-tools/blob/3491adea0ac4ee60f57275ef72f9b73da6dbfe0c/LICENSE) |
| GaryLee/cmdlet | 27 | 5 | 1 | [5852a63fc2c7 LICENSE.txt](https://github.com/GaryLee/cmdlet/blob/5852a63fc2c7dd723a3d7abe18455f8dacb49433/LICENSE.txt) |

## Checks required before approval

1. Open each proposed source URL and the corresponding license at the exact commit. Confirm MIT covers the file and docstring, including file-level notices, nested terms and vendored code. Record commit-pinned evidence and retain notices.
2. Review prompt self-containment, expected inputs and outputs, and any project context or embedded solutions. Treat reserve rows as replacements requiring the same checks.
3. Compare the behavior of every proposed prompt with all 20 frozen MBPP+ tasks. The script compares exact IDs, normalized function names, duplicate descriptions, and task-specific concept patterns. Different wording and behaviorally equivalent implementations can escape these checks. Review split separation by problem family as well.
4. Record individual review decisions. The provisional counts measure candidates for review. License approval and semantic clearance remain pending.
