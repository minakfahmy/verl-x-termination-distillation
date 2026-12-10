"""J-S2b gate: does a split2 run reproduce the validated single-A30 run, step by step?

Both runs are kd_train.py memtest cells on the identical synthetic example and initialisation (same arm, length,
seed, lora, kbit prep, chunking, offload). With exact host-staged transfers the two placements execute the same
kernels on the same values; only reduction order on the second GPU and bf16 rounding may differ. The tolerance is
FROZEN here before any J-S2b result exists (committed with this file); it is ~60x tighter than the <gpu-node> failure
(CE 13.80 vs 13.03, grad norm 108 vs 0.75) and loose enough for bf16 reduction-order drift:

    every step in the reference is present, finite, with the same token count, and
    |ce - ce_ref| / ce_ref <= 1e-3,  |kd - kd_ref| / kd_ref <= 1e-3,  |g - g_ref| / g_ref <= 0.02

    python tools/kd_loss_match.py --ref REF/train_log.jsonl --test TEST/train_log.jsonl --out match.json
    exit 0 iff every step matches; 1 otherwise
"""
import argparse
import json
import math
from pathlib import Path

TOL = {"ce": 1e-3, "kd": 1e-3, "grad_norm": 0.02}           # relative; frozen for J-S2b
REFERENCE_JOB = "<job-id> D1-8192-offload (single A30, <gpu-node>)"


def load(p):
    rows = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    return {r["step"]: r for r in rows}


def compare(ref: dict, test: dict, tol: dict = TOL) -> dict:
    steps, ok = [], bool(ref)
    for s in sorted(ref):
        r, t = ref[s], test.get(s)
        row = {"step": s}
        if t is None:
            row["missing"] = True
            ok = False
        else:
            row["tokens_equal"] = r.get("tokens") == t.get("tokens") and r.get("arm") == t.get("arm")
            ok &= row["tokens_equal"]
            for k, lim in tol.items():
                a, b = float(r[k]), float(t[k])
                rel = abs(b - a) / abs(a) if a else math.inf
                good = math.isfinite(b) and rel <= lim
                row[k] = {"ref": a, "test": b, "rel": rel, "limit": lim, "ok": good}
                ok &= good
        steps.append(row)
    return {"tolerance": tol, "steps": steps, "match": bool(ok)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = dict(compare(load(a.ref), load(a.test)), reference=REFERENCE_JOB, ref_path=a.ref, test_path=a.test)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for row in rep["steps"]:
        print(json.dumps(row))
    print(json.dumps({"match": rep["match"]}))
    return 0 if rep["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
