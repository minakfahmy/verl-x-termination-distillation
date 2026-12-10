#!/usr/bin/env python3
"""Generation drivers of the CS541 KD study (verlx_harness/kd/drivers.py): training-set rollouts for the verified pool
and sealed-test evaluation of T0 / T0-F and the adapters A2 (S), A3 (D1), A4 (D2).

    kd_drive.py rollout --ultron-core DEPLOY --prompts prompts.jsonl --out DIR [--repeats 1,2] [--seed N]
        frozen C4096 policy (think 10,240, frozen cue, answer 4,096; chunked prefill + KV carry + 22.5 GiB ceiling),
        base student (T0), one row per (prompt, repeat) in generations-r<rep>.jsonl. Next (CPU job, unchanged):
        kd_pool.py answers -> kd_grade.py (qualified sandbox) -> kd_pool.py build -> pool.jsonl.
    kd_drive.py eval --ultron-core DEPLOY --items PUBLIC_TEST.jsonl --template T.txt --eval-manifest M.json
                     --expected-sha256 <published digest> --arm T0|A2|A3|A4 (= T0|S|D1|D2) [--adapter DIR] --out DIR
        the same policy on the sealed test's public items; the arm's LoRA adapter (kd_train.py export) is applied
        UNMERGED to the same NF4 base. T0's rows also give T0-F (the forced outcome of the same pass).
    kd_drive.py eval --development --items DEV.jsonl --template T.txt --arm T0|S|D1 [--adapter DIR]
                     --dev-exclude TRAIN_SIDE [--dev-exclude ...] --heldout-manifest M.json [--heldout-sha256 SEALED]
                     [--families F.json] [--require-adapter-identity] --out DIR
        development / engineering rows only (slurm/kd_drive_dev_eval.sbatch); refuses, before any model load, items
        overlapping the training side or the held-out set (sealed digest, else the PROVISIONAL superset <redacted>).
    kd_drive.py items --gen DIR --verdicts verdicts.jsonl --repeats 1,2 --out DIR [--development]
        per-item outcomes (termination, closure, correctness, tokens, latency) + summary, from kd_grade.py verdicts.
    kd_drive.py smoke --out DIR
        the whole pipeline on CPU with tiny random models (verlx_harness/kd/smoke.py); nothing executed.

rollout / eval load the 27B model: only inside a Slurm job with KD_APPROVED_BY recorded (an operator declaration);
they never grade and never execute model output. slurm/kd_drive_eval.sbatch (Phase 5.6, PREPARED, NOT SUBMITTED) wraps
`eval` for one arm per job; each production generation job needs its own owner approval.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))


def rj(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def reps(s: str) -> list:
    out = [int(x) for x in s.split(",") if x]
    if not out or len(set(out)) != len(out):
        raise SystemExit("--repeats must be distinct integers, e.g. 1,2")
    return out


def real_backend(ultron_core: str, seed: int, policy):
    """ULTRON-Core HFBackend with the frozen model config and generation block, checked against the frozen values."""
    from verlx_harness.bench import gpu_wiring as gw
    fz, mc = gw.frozen_config(REPO)
    sys.path.insert(0, str(Path(ultron_core).resolve()))
    from ultron_eval.backends.hf import HFBackend
    from ultron_eval.common import derive_seed
    gen = gw.gen_cfg(fz, seed=seed, max_new_tokens=policy.answer_budget, name="verlx-kd-drive")
    backend = HFBackend(mc, gen, {"items": [], "batch_size": 1})
    gw.check_backend(backend, fz, mc)
    return backend, derive_seed


def apply_adapter(backend, adapter_dir) -> dict:
    """The trained LoRA adapter, unmerged, on the loaded NF4 base (as tools/sdgen_bench.py --adapter)."""
    import hashlib
    from peft import PeftModel
    pm = PeftModel.from_pretrained(backend.model, adapter_dir, is_trainable=False)
    backend.model = pm.get_base_model().eval()
    files = sorted(Path(adapter_dir).glob("adapter_*"))
    if not files:
        raise SystemExit(f"{adapter_dir}: no adapter files")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    ident = Path(adapter_dir) / "KD_IDENTITY.json"
    return {"dir": str(adapter_dir), "sha256": h.hexdigest(),
            "kd_identity": json.loads(ident.read_text()) if ident.exists() else None}


def check_adapter(adapter_dir, arm: str, development: bool) -> dict | None:
    """Before the model loads (Phase 5.6 defect fix): an adapter directory must hold adapter files, and its
    KD_IDENTITY.json (kd_trainer.export_adapter) must name the arm being evaluated; a confirmatory evaluation needs
    that identity file. Previously any adapter could be evaluated under any arm label (e.g. an S adapter as A3 (D1))."""
    if adapter_dir is None:
        return None
    d = Path(adapter_dir)
    if not d.is_dir() or not sorted(d.glob("adapter_*")):
        raise SystemExit(f"refusing: {adapter_dir}: no adapter files")
    ident = d / "KD_IDENTITY.json"
    if not ident.is_file():
        if development:
            return None
        raise SystemExit(f"refusing: {adapter_dir} has no KD_IDENTITY.json (a confirmatory evaluation must know which "
                         "training run made the adapter)")
    k = json.loads(ident.read_text())
    if k.get("arm") != arm:
        raise SystemExit(f"refusing: adapter {adapter_dir} was trained as arm {k.get('arm')}, not {arm}")
    return k


def guard_real() -> None:
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("KD_APPROVED_BY"):
        raise SystemExit("refusing: the 27B student generates only inside a Slurm allocation with KD_APPROVED_BY recorded")


def cmd_rollout(a):
    from verlx_harness.kd import drivers as DR
    from verlx_harness.kd import isolation as ISO
    prompts = rj(a.prompts)
    try:                                   # review e146fad2 H2
        ISO.require(a.isolation, a.heldout_sha256, [p["item_id"] for p in prompts], "kd_drive rollout")
    except ISO.IsolationError as e:
        raise SystemExit(f"refusing: {e}") from None
    guard_real()
    policy = DR.frozen_policy(REPO)
    backend, derive_seed = real_backend(a.ultron_core, a.seed, policy)
    st = DR.generate(backend, prompts, policy, out_dir=a.out, repeats=reps(a.repeats), seed=a.seed,
                     derive_seed=derive_seed, kind="rollout", arm="T0")
    print(json.dumps(st))
    return 4 if st["memory_stop"] else (1 if st["errors"] else 0)


DEV_LABEL = "DEVELOPMENT / ENGINEERING ONLY: not confirmatory, never a study result"


def prepare_eval(a, synthetic: bool = False) -> dict:
    """Every eval check, all BEFORE any model load. --development (Phase 5.8, readiness defect D3) refuses items that
    overlap the training side (--dev-exclude) or the held-out set (--heldout-manifest, verified against the sealed
    digest --heldout-sha256 when given, else the PROVISIONAL superset <redacted>, labelled provisional)."""
    from verlx_harness.kd import arm_names as AN, dataset as D, drivers as DR, isolation as ISO
    arm = AN.internal(a.arm)
    if arm == "T0-F":
        raise SystemExit("T0-F is the forced outcome of the T0 pass: run --arm T0")
    if arm == "D2" and not synthetic:                    # Phase 5.7 withhold (verlx_harness/kd/withhold.py)
        from verlx_harness.kd.withhold import refuse_real_d2
        refuse_real_d2("kd_drive eval")
    if (arm == "T0") != (a.adapter is None):
        raise SystemExit("T0 runs without --adapter; A2/A3/A4 (S/D1/D2) need their exported adapter")
    items = rj(a.items)
    if a.batched_prototype and not a.development:
        # NOT part of the frozen protocol (kd/batched_eval.py): development rows only, until the owner approves it
        raise SystemExit("refusing: --batched-prototype is a development-only prototype (add --development); it can "
                         "never produce confirmatory rows")
    iso = None
    if not a.development:
        if not (a.eval_manifest and a.expected_sha256):
            raise SystemExit("evaluation needs --eval-manifest and --expected-sha256 (use --development for dev data)")
        try:
            D.verify_eval_manifest(a.eval_manifest, items=items, expected_sha256=a.expected_sha256)
        except D.DataError as e:
            raise SystemExit(f"refusing: {e}") from None
    else:
        try:
            training = ISO.training_exclusion(a.dev_exclude)
            fams = json.loads(Path(a.families).read_text()) if a.families else None
            iso = ISO.check_dev_items(items, training=training, heldout_path=a.heldout_manifest,
                                      heldout_sha256=a.heldout_sha256, families=fams)
        except ISO.IsolationError as e:
            raise SystemExit(f"refusing (development isolation): {e}") from None
        except (OSError, ValueError) as e:
            raise SystemExit(f"refusing (development isolation): cannot read an exclusion input: {e}") from None
    check_adapter(a.adapter, arm, a.development and not a.require_adapter_identity)
    template = Path(a.template).read_text()
    prompts = DR.eval_prompts(items, template)
    evaluation = ({"mode": "development", "manifest_sha256": None, "template_sha256": DR.sha(template),
                   "label": DEV_LABEL, "isolation": iso}
                  if a.development else
                  {"mode": "confirmatory", "manifest_sha256": a.expected_sha256, "template_sha256": DR.sha(template)})
    return {"arm": arm, "prompts": prompts, "evaluation": evaluation}


def cmd_eval(a, runtime=None):
    """runtime: tests only ({"backend", "policy", "derive_seed"}: a tiny CPU model under a scaled policy); such runs
    are development + synthetic. Without it the 27B student loads, inside an approved Slurm allocation only."""
    from verlx_harness.kd import drivers as DR
    if runtime is not None and not a.development:
        raise SystemExit("refusing: an injected (CPU test) runtime is for --development runs only")
    prep = prepare_eval(a, synthetic=runtime is not None)
    arm, prompts, evaluation = prep["arm"], prep["prompts"], prep["evaluation"]
    if runtime is None:
        guard_real()
        policy = DR.frozen_policy(REPO)
        backend, derive_seed = real_backend(a.ultron_core, a.seed, policy)
    else:
        backend, policy, derive_seed = runtime["backend"], runtime["policy"], runtime["derive_seed"]
    info = apply_adapter(backend, a.adapter) if a.adapter else None
    if a.batched_prototype:
        from verlx_harness.kd import batched_eval as BE
        rows = BE.generate_greedy(backend, prompts, policy, batch_size=a.batched_prototype)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "generations-batched-prototype.jsonl").write_text("".join(
            json.dumps(dict(r, arm=arm, adapter=info, evaluation=evaluation)) + "\n" for r in rows))
        print(json.dumps({"rows": len(rows), "label": BE.PROTOTYPE_LABEL}))
        return 0
    st = DR.generate(backend, prompts, policy, out_dir=a.out, repeats=reps(a.repeats), seed=a.seed,
                     derive_seed=derive_seed, kind="eval", arm=arm, adapter=info, evaluation=evaluation,
                     synthetic=runtime is not None)
    print(json.dumps(st))
    return 4 if st["memory_stop"] else (1 if st["errors"] else 0)


def cmd_items(a):
    from verlx_harness.kd import arm_names as AN, drivers as DR
    run = json.loads((Path(a.gen) / "run.json").read_text())["identity"]
    policy = DR.Policy(**dict(run["policy"], stop_tokens=tuple(run["policy"]["stop_tokens"])))
    if not policy.frozen and not (a.development or run.get("synthetic")):
        raise SystemExit("refusing: generations were not made under the frozen policy")
    rows = DR.read_rows(a.gen, reps(a.repeats))
    verdicts = {}
    for v in rj(a.verdicts):
        if v["candidate_id"] in verdicts:
            raise SystemExit(f"duplicate verdict {v['candidate_id']}")
        verdicts[v["candidate_id"]] = v
    items = DR.eval_items(rows, verdicts, policy)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(i, sort_keys=True) + "\n" for i in items))
    ev = run.get("evaluation") or {}
    summ = dict(arm=run["arm"], arm_label=AN.label(run["arm"]), evaluation_mode=ev.get("mode"),
                label=ev.get("label"), heldout_status=(ev.get("isolation") or {}).get("heldout_status"),
                synthetic=bool(run.get("synthetic")), **DR.eval_summary(items))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True))
    print(json.dumps(summ))
    return 0


def cmd_smoke(a):
    from verlx_harness.kd import smoke
    rep = smoke.run_cpu_smoke(a.out)
    print(json.dumps({"fingerprint_sha256": rep["fingerprint_sha256"], "seconds": rep["seconds"],
                      "eval": rep["stages"]["eval"]}, indent=1))
    return 0


def main(argv=None, runtime=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollout")
    for f in ("--ultron-core", "--prompts", "--out"):
        r.add_argument(f, required=True)
    r.add_argument("--repeats", default="1,2")
    r.add_argument("--seed", type=int, default=20261028)
    r.add_argument("--isolation", help="held-out isolation attestation (verlx_harness.kd.isolation attest)")
    r.add_argument("--heldout-sha256", help="the PUBLISHED sealed held-out manifest digest")
    e = sub.add_parser("eval")
    for f in ("--ultron-core", "--items", "--template", "--out"):
        e.add_argument(f, required=True)
    from verlx_harness.kd.arm_names import TRAINED_CHOICES
    e.add_argument("--arm", required=True, choices=("T0",) + TRAINED_CHOICES,
                   help="T0 base (also gives T0-F); A2=S self-training control, A3=D1 conventional KD, "
                        "A4=D2 termination-aware KD")
    e.add_argument("--adapter")
    e.add_argument("--eval-manifest")
    e.add_argument("--expected-sha256")
    e.add_argument("--development", action="store_true", help="dev items without a frozen manifest (never the paper); "
                   "needs --dev-exclude and --heldout-manifest (readiness defect D3)")
    e.add_argument("--dev-exclude", action="append", default=[], metavar="FILE",
                   help="development only, repeatable: the training side to exclude (clearance JSON, isolation "
                        "attestation, selected / pool / public-inputs JSONL, or an id list)")
    e.add_argument("--heldout-manifest", help="development only: the held-out manifest to exclude (sealed, or the "
                                              "provisional EXCLUSION_SUPERSET_MANIFEST.json)")
    e.add_argument("--heldout-sha256", help="development only: the custodian's SEALED digest; omitted = the "
                                            "provisional superset <redacted> (recorded as provisional)")
    e.add_argument("--families", help="development only: JSON {problem_id: family}; dev items may not share a "
                                      "family with a held-out item or a training problem")
    e.add_argument("--require-adapter-identity", action="store_true",
                   help="also in development: the adapter's KD_IDENTITY.json must exist and name the arm")
    e.add_argument("--batched-prototype", type=int, default=0, metavar="B",
                   help="PROTOTYPE, not the frozen protocol: greedy batches of B rows (kd/batched_eval.py); "
                        "development only, owner approval required before any other use")
    e.add_argument("--repeats", default="1,2")
    e.add_argument("--seed", type=int, default=20261105)
    i = sub.add_parser("items")
    for f in ("--gen", "--verdicts", "--out"):
        i.add_argument(f, required=True)
    i.add_argument("--repeats", default="1,2")
    i.add_argument("--development", action="store_true")
    s = sub.add_parser("smoke")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        return cmd_eval(a, runtime=runtime)
    return {"rollout": cmd_rollout, "items": cmd_items, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
