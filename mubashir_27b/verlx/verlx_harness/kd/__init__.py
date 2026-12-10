"""Teacher-student distillation infrastructure for the CS541 study (design:
ULTRON-Research teacher-distillation-20261024 report, sections 3-7).

Modules
    fp8          block-FP8 -> BF16 dequantisation, per-tensor FP8 row lookup, synthetic quantiser for tests
    ckpt         checkpoint index: tensor -> model-parameter mapping per decoder layer, validation, provenance
    teacher      layer-streamed teacher forward (one decoder layer resident at a time) and scoring outputs
    scorestore   resumable, hash-checked on-disk store of teacher top-k scores
    trainer      S / D1 / D2 adapter trainer (CE, top-k KL, closure weighting, accumulation, resume)
    termination  D2 stop-point candidates, teacher ranking, verified probing, leakage guard, records
    dataset      provenance, licences, duplicates, families, splits, contamination, matched arms, manifests
    sandbox      verifier interface; the only route to executing generated code is the qualified sandbox

CPU-tested only. Nothing here downloads weights or submits jobs.
"""
