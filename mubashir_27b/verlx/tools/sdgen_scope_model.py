#!/usr/bin/env python3
"""Scope options for the CS541 study (docs/SDGEN_SCOPE_OPTIONS.md; owner: opus): A termination only (coding),
B coding training + math held-out transfer, C two-domain training. Builds on tools/sdgen_compute_model.py
(coding rates and inputs are MEASURED/DERIVED there). Every math input below is ASSUMED: no math generation
of this model on this harness exists yet; the yield pilot (gate G-1) replaces them.
Run: python3 tools/sdgen_scope_model.py [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdgen_compute_model as cm  # noqa: E402

BENCH_GPU_H = 4.3 + 1.0                      # throughput bench J1-J3 + QLoRA memory probe
PROBE_PREFILL_S = cm.PROBE_PREFIX_TOKENS / cm.v("prefill_tok_s_kern")
TRAIN_TOKENS_PER_EXAMPLE = {"code": 9000, "math": 6000}     # code DERIVED: A2 natural-closure mean ~6.8k, budget-closed A3 ~11.5k (STAGE1B rows); math ASSUMED
SCEN = {
    #             path            code yield  math yield  math tok/sample  train tok/s  train GPUs  trained len  fail+recovery  hp allowance
    "conservative": ("B1_kern", 0.15, 0.20, 10000, 120, 2, 1.00, 0.30, 0.15),
    "realistic": ("B2_kern_offload", 0.25, 0.35, 8000, 180, 1, 0.90, 0.20, 0.10),
    "optimistic": ("C_split2", 0.40, 0.55, 6000, 250, 1, 0.80, 0.10, 0.05),
}
N_MATCHED = 250            # A2 = A3 examples per training domain (coding: design B of the compute study)
TEST = {"items": 100, "samples": 2, "models": 3}           # A0(+A1 inline), A2, A3
DEV_GENS = 100             # per evaluated domain, one checkpoint check
PILOT = {"problems": 60, "rollouts": 2}                     # per domain, G-1 (reused as training data)
QUEUE_EFF = {"conservative": 0.6, "realistic": 0.75, "optimistic": 0.9}


def domain_cost(dom, s, train_domain: bool, eval_domain: bool, n_matched=N_MATCHED):
    path, ycode, ymath, mtok, tr_tok_s, tr_gpus, tlen, *_ = SCEN[s]
    rate = cm.PATHS[path]["useful_tok_s_per_gpu"]
    tok = cm.v("gen_tokens_per_sample") if dom == "code" else mtok
    y = ycode if dom == "code" else ymath
    out = {"gen": 0.0, "probe": 0.0, "verify_cpu_h": 0.0, "train_tokens": 0, "base_eval": 0.0, "student_eval": 0.0,
           "samples": 0}
    if train_domain:
        samples = max(math.ceil(n_matched / y), PILOT["problems"] * PILOT["rollouts"])
        out["samples"] = samples
        out["gen"] = samples * tok / rate / 3600
        probes = n_matched * {"conservative": 4, "realistic": 3, "optimistic": 2}[s]
        ans = cm.PROBE_ANSWER_TOKENS if dom == "code" else 200          # math answers are short (ASSUMED)
        out["probe"] = probes * (PROBE_PREFILL_S + ans / cm.PROBE_DECODE_TOK_S) / 3600
        out["verify_cpu_h"] += (samples + probes) * (1.0 if dom == "code" else 0.05) / 3600
        out["train_tokens"] = n_matched * TRAIN_TOKENS_PER_EXAMPLE[dom] * cm.EPOCHS
    if eval_domain:
        gens = TEST["items"] * TEST["samples"]
        prem = gens * cm.PREMATURE_PROBE_SHARE * cm.PREMATURE_PROBE_TOKENS
        out["base_eval"] = (gens * tok + prem) / rate / 3600                           # A0 + A1 (inline)
        out["student_eval"] = ((TEST["models"] - 1) * (gens * tok * tlen + prem) + DEV_GENS * tok * tlen) / rate / 3600
        out["verify_cpu_h"] += (TEST["models"] * gens + DEV_GENS) * (1.0 if dom == "code" else 0.05) / 3600
    return out


def option(name, s):
    _, _, _, _, tr_tok_s, tr_gpus, _, fail, hp = SCEN[s]
    if name == "A":
        doms = {"code": (True, True)}
        adapters = 2
    elif name == "B":
        doms = {"code": (True, True), "math": (False, True)}
        adapters = 2
    elif name == "C":
        doms = {"code": (True, True), "math": (True, True)}
        adapters = 2           # mixed-domain A2 and A3, matched per domain stratum
    else:
        raise ValueError(name)
    parts = {k: 0.0 for k in ("gen", "probe", "train_tokens", "base_eval", "student_eval", "verify_cpu_h")}
    samples = {}
    for d, (tr, ev) in doms.items():
        c = domain_cost(d, s, tr, ev)
        samples[d] = c.pop("samples")
        for k in parts:
            parts[k] += c[k]
    train_gpu_h = adapters * parts.pop("train_tokens") / tr_tok_s / 3600 * tr_gpus
    transfer = parts["base_eval"] + parts["student_eval"] if name == "B" else 0.0
    if name == "B":   # report math eval as the transfer line, not inside the coding eval lines
        mc = domain_cost("math", s, False, True)
        parts["base_eval"] -= mc["base_eval"]
        parts["student_eval"] -= mc["student_eval"]
        transfer = mc["base_eval"] + mc["student_eval"]
    core = BENCH_GPU_H + parts["gen"] + parts["probe"] + train_gpu_h + parts["base_eval"] + parts["student_eval"] + transfer
    hp_h = hp * (train_gpu_h + parts["student_eval"])
    fail_h = fail * core
    total = core + hp_h + fail_h
    wall = total / 2 / QUEUE_EFF[s] / 24
    jobs = (math.ceil((parts["gen"] + parts["probe"]) / 12) + math.ceil((parts["base_eval"] + parts["student_eval"]
            + transfer) / 12) + adapters + 4 + math.ceil(fail * 10))
    return {"option": name, "scenario": s, "samples": samples,
            "bench_and_memory_probe": round(BENCH_GPU_H, 1), "data_generation": round(parts["gen"], 1),
            "sufficiency_probes": round(parts["probe"], 1), "verification_cpu_core_h": round(parts["verify_cpu_h"], 1),
            "qlora_training": round(train_gpu_h, 1), "baseline_eval": round(parts["base_eval"], 1),
            "student_eval": round(parts["student_eval"], 1), "transfer_eval": round(transfer, 1),
            "hyperparameter_allowance": round(hp_h, 1), "failure_recovery_allowance": round(fail_h, 1),
            "total_gpu_h": round(total), "wall_days_2gpu": round(wall, 1), "slurm_gpu_jobs": jobs}


KD_TEACHER_FWD_OVERHEAD = 1.33   # ASSUMED: student fwd+bwd+recompute ~3 forward passes, +1 teacher forward (no grad)


def kd_option(s):
    """Option B plus T3: termination-aware logit KD from a privileged-context teacher that is the SAME frozen NF4
    base with the adapter disabled (no extra weights). Adds one adapter (KD training overhead) and one more
    evaluated student on code and on math. Teacher logits are computed online in the training step (chunked KL);
    no logit storage."""
    b = option("B", s)
    _, _, _, mtok, tr_tok_s, tr_gpus, tlen, fail, hp = SCEN[s]
    one_adapter = b["qlora_training"] / 2
    kd_train = one_adapter * KD_TEACHER_FWD_OVERHEAD
    one_student_code = b["student_eval"] / 2      # student_eval covers 2 trained models (+ dev checks)
    one_student_math = b["transfer_eval"] / 3     # transfer_eval covers 3 generation sets
    core = (b["total_gpu_h"] - b["hyperparameter_allowance"] - b["failure_recovery_allowance"]
            + kd_train + one_student_code + one_student_math)
    hp_h = hp * (b["qlora_training"] + kd_train + b["student_eval"] + one_student_code)
    fail_h = fail * core
    total = core + hp_h + fail_h
    return dict(b, option="B+KD", qlora_training=round(b["qlora_training"] + kd_train, 1),
                student_eval=round(b["student_eval"] + one_student_code, 1),
                transfer_eval=round(b["transfer_eval"] + one_student_math, 1),
                hyperparameter_allowance=round(hp_h, 1), failure_recovery_allowance=round(fail_h, 1),
                total_gpu_h=round(total), wall_days_2gpu=round(total / 2 / QUEUE_EFF[s] / 24, 1),
                slurm_gpu_jobs=b["slurm_gpu_jobs"] + 3)


# T4: external teacher Qwen3.8-Flash-Next (FP8 172.8 GiB) used as a SCORER on Turing (forward only, layer-streamed,
# per-layer FP8->BF16 dequant), never as a generator. ASSUMED until the teacher-runner probe: GPU-h to validate the
# runner and score every training sequence (top-k logits + p(</think>) per position) for all arms.
T4_SCORING_GPU_H = {"conservative": 25.0, "realistic": 8.0, "optimistic": 3.0}
T4_KD_OVERHEAD = 1.10      # stored top-k teacher logits: no teacher forward during training (ASSUMED)


def t4_option(s, with_ce_control: bool):
    """Option B data and evaluation, with teacher-scored soft targets. Arms: T0 (+forced inline), D1 standard teacher
    KD, D2 termination-aware teacher KD, and optionally S = the same data with CE only (isolates the teacher's
    contribution). Two or three adapters; each trained student is evaluated on code and math."""
    b = option("B", s)
    _, _, _, mtok, tr_tok_s, tr_gpus, tlen, fail, hp = SCEN[s]
    one_adapter = b["qlora_training"] / 2
    n_kd, n_ce = 2, (1 if with_ce_control else 0)
    train = one_adapter * (n_kd * T4_KD_OVERHEAD + n_ce)
    one_student_code, one_student_math = b["student_eval"] / 2, b["transfer_eval"] / 3
    extra = n_kd + n_ce - 2
    student_eval = b["student_eval"] + extra * one_student_code
    transfer = b["transfer_eval"] + extra * one_student_math
    core = (b["bench_and_memory_probe"] + b["data_generation"] + b["sufficiency_probes"] + train
            + b["baseline_eval"] + student_eval + transfer + T4_SCORING_GPU_H[s])
    hp_h = hp * (train + student_eval)
    fail_h = fail * core
    total = core + hp_h + fail_h
    return dict(b, option="T4" + ("+S" if with_ce_control else ""), qlora_training=round(train, 1),
                student_eval=round(student_eval, 1), transfer_eval=round(transfer, 1),
                teacher_scoring=T4_SCORING_GPU_H[s], hyperparameter_allowance=round(hp_h, 1),
                failure_recovery_allowance=round(fail_h, 1), total_gpu_h=round(total),
                wall_days_2gpu=round(total / 2 / QUEUE_EFF[s] / 24, 1), slurm_gpu_jobs=b["slurm_gpu_jobs"] + 4 + n_ce)


# FINAL design (docs/SDGEN_FINAL_DESIGN in the report): PAIRED examples. One verified pool: each rollout closed at
# its natural closure (if it passes) or at the budget with a passing probe answer. S, D1 and D2 use the SAME
# examples; D2 shortens each to the earliest teacher-ranked candidate whose probe answer passes. Pool yield is
# therefore P(verified closure), about 0.78 on dev (P3 C4096 pass@1); planning values below are lower (ASSUMED).
FINAL = {   # yield, candidates probed per example, scoring GPU-h, S/D1 tokens per example, D2 tokens per example
    "conservative": (0.30, 4, 25.0, 10300, 9000),
    "realistic": (0.50, 3, 8.0, 10300, 7500),
    "optimistic": (0.70, 2, 3.0, 10300, 6500),
}


def final_option(s, with_s=True, with_math=True, n=N_MATCHED):
    path, _, _, mtok, tr_tok_s, tr_gpus, tlen, fail, hp = SCEN[s]
    y, cands, scoring, tok_full, tok_d2 = FINAL[s]
    rate = cm.PATHS[path]["useful_tok_s_per_gpu"]
    tok = cm.v("gen_tokens_per_sample")
    rollouts = max(math.ceil(n / y), PILOT["problems"] * PILOT["rollouts"])
    gen = rollouts * tok / rate / 3600
    probe = n * cands * (PROBE_PREFILL_S + cm.PROBE_ANSWER_TOKENS / cm.PROBE_DECODE_TOK_S) / 3600
    tr = lambda t, f: n * t * cm.EPOCHS / tr_tok_s / 3600 * tr_gpus * f          # noqa: E731
    train = tr(tok_full, T4_KD_OVERHEAD) + tr(tok_d2, T4_KD_OVERHEAD) + (tr(tok_full, 1.0) if with_s else 0.0)
    gens = TEST["items"] * TEST["samples"]
    prem = gens * cm.PREMATURE_PROBE_SHARE * cm.PREMATURE_PROBE_TOKENS
    students = 3 if with_s else 2
    base_eval = (gens * tok + prem) / rate / 3600
    student_eval = (students * (gens * tok * tlen + prem) + DEV_GENS * tok * tlen) / rate / 3600
    math_eval = ((1 + students) * gens * mtok * (1 if True else tlen)) / rate / 3600 if with_math else 0.0
    core = BENCH_GPU_H + 3.0 + gen + probe + scoring + train + base_eval + student_eval + math_eval  # +3 teacher probe
    hp_h = hp * (train + student_eval)
    fail_h = fail * core
    total = core + hp_h + fail_h
    return {"option": "FINAL" + ("+S" if with_s else "") + ("+math" if with_math else ""), "scenario": s,
            "rollouts": rollouts, "bench_probes": round(BENCH_GPU_H + 3.0, 1), "data_generation": round(gen, 1),
            "stop_point_probes": round(probe, 1), "teacher_scoring": scoring, "student_training": round(train, 1),
            "baseline_eval": round(base_eval, 1), "student_eval": round(student_eval, 1),
            "math_transfer": round(math_eval, 1), "tuning": round(hp_h, 1), "recovery": round(fail_h, 1),
            "total_gpu_h": round(total), "gpu_days_2gpu": round(total / 2 / QUEUE_EFF[s] / 24, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--final", action="store_true", help="the final paired teacher-distillation design")
    a = ap.parse_args(argv)
    rows = [option(o, s) for o in "ABC" for s in SCEN] + [kd_option(s) for s in SCEN] + [t4_option(s, False) for s in SCEN] + [t4_option(s, True) for s in SCEN]
    if a.final:
        fr = [final_option(sc, ws, wm) for ws, wm in ((True, True), (True, False), (False, False)) for sc in SCEN]
        fr += [final_option(sc, False, False, n=150) | {"option": "FINAL-min(N=150)"} for sc in SCEN]
        if a.json:
            print(json.dumps(fr, indent=1))
            return 0
        cols = list(fr[0])
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in fr:
            print("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return 0
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    cols = ["option", "scenario", "bench_and_memory_probe", "data_generation", "sufficiency_probes", "qlora_training",
            "baseline_eval", "student_eval", "transfer_eval", "hyperparameter_allowance", "failure_recovery_allowance",
            "total_gpu_h", "wall_days_2gpu", "slurm_gpu_jobs", "verification_cpu_core_h"]
    print("| " + " | ".join(cols) + " | samples |")
    print("|" + "---|" * (len(cols) + 1))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + f" | {r['samples']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
