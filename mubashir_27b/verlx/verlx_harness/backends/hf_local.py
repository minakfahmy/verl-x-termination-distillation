"""P1 generation: VERL-X prompts -> ULTRON-Core's HFBackend (Qwen3.8-27B NF4) -> raw generations.

Runs ONLY inside a Slurm GPU job (slurm/p1_pilot.sbatch). It reuses the B4-verified ULTRON-Core
inference path unchanged (model config, environment lock, integrity check, chat formatting,
generation) by importing it from a read-only git-archive deploy, and adds only VERL-X checks:

  * the prompts file digest and every prompt digest must match p1/P1_MANIFEST.json;
  * every rendered prompt must fit the manifest's max_input_tokens (checked after chat formatting);
  * decoding comes from the manifest (greedy, thinking off, max_new_tokens), never from flags;
  * --repeats N re-runs every item; determinism.json compares output token ids across repeats;
  * --resume continues an interrupted run in the same --out: every complete row already on disk
    (each row is flushed and fsynced as soon as it is generated) is kept as it is, including error
    rows, a torn last line is dropped, and only the missing (item, repeat) pairs are generated. The
    prompts, manifest and decoding must match the original run.json exactly.

It never scores and never executes model output. Scoring is verlx_harness.p1score (CPU).

  python -B -s -m verlx_harness.backends.hf_local --ultron-core DEPLOY --model-cfg CFG \
      --prompts p1/prompts.jsonl --manifest p1/P1_MANIFEST.json --out RUN_DIR [--repeats 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ARM = "ultron-27b"


class P1Error(Exception):
    pass


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_prompts(prompts: Path, manifest: Path) -> tuple[list, dict]:
    """Verify the export against its manifest; return (records in manifest order, manifest)."""
    body = prompts.read_bytes()
    m = json.loads(manifest.read_text())
    if sha256_hex(body) != m["prompts_sha256"]:
        raise P1Error("prompts file digest differs from P1_MANIFEST.json")
    recs = [json.loads(line) for line in body.decode().splitlines() if line.strip()]
    want = [e["item_id"] for e in m["items"]]
    if [r["item_id"] for r in recs] != want:
        raise P1Error(f"prompt item order {[r['item_id'] for r in recs]} != manifest {want}")
    for r, e in zip(recs, m["items"]):
        if sha256_hex(r["prompt"].encode()) != r["prompt_sha256"] or r["prompt_sha256"] != e["prompt_sha256"]:
            raise P1Error(f"{r['item_id']}: prompt digest mismatch")
        if r["item_digest"] != e["item_digest"]:
            raise P1Error(f"{r['item_id']}: item digest mismatch")
    if m.get("arm_order") != [ARM]:
        raise P1Error(f"manifest arm_order {m.get('arm_order')} != [{ARM!r}]")
    return recs, m


SAMPLE_KEYS = ("mode", "temperature", "top_p", "top_k", "reasoning_effort", "max_new_tokens",
               "max_input_tokens", "episode_wall_s", "retries", "thinking")


def gen_cfg_from_manifest(m: dict) -> dict:
    """The ULTRON-Core generation config (all GEN_KEYS) implied by the manifest's decoding block.

    Two modes. Without "mode" (P1/P2): greedy, thinking off, exactly as before. With
    "mode": "sample" (P3 pilot, docs/P3_PILOT_PLAN.md section 3): thinking on with an explicit
    reasoning_effort, temperature/top_p/top_k sampling, per-repeat seeds (see seed_for). Every
    decoding value comes from the manifest, never from flags; unknown keys are refused, and
    ULTRON-Core re-validates the result (validate_gen_cfg)."""
    d = m["decoding"]
    if d.get("mode") == "sample":
        unknown = sorted(set(d) - set(SAMPLE_KEYS))
        if unknown:
            raise P1Error(f"sample decoding: unknown keys {unknown}")
        if not d["temperature"] > 0:
            raise P1Error("sample decoding needs temperature > 0")
        if "thinking" in d:
            # P3 inference experiment condition A (docs/P3_INFERENCE_EXPERIMENT.md): sampled, thinking off.
            # Only an explicit false is accepted, and it needs reasoning_effort null; without the key the
            # config is byte-identical to the calibration pilot's, so its run.json still resumes.
            if d["thinking"] is not False or d.get("reasoning_effort") is not None:
                raise P1Error("sample decoding: 'thinking' may only be false, with reasoning_effort null")
            return {"name": "verlx-p3-sample-nothink", "version": 1, "arm": ARM, "enable_thinking": False,
                    "reasoning_effort": None, "do_sample": True, "temperature": float(d["temperature"]),
                    "top_p": float(d["top_p"]), "top_k": int(d["top_k"]), "min_p": None, "repetition_penalty": 1.0,
                    "max_new_tokens": int(d["max_new_tokens"]), "system_prompt": None, "seed": int(m["seed"]),
                    "timeout_s": int(d["episode_wall_s"])}
        return {"name": "verlx-p3-sample-thinking", "version": 1, "arm": ARM, "enable_thinking": True,
                "reasoning_effort": d["reasoning_effort"], "do_sample": True, "temperature": float(d["temperature"]),
                "top_p": float(d["top_p"]), "top_k": int(d["top_k"]), "min_p": None, "repetition_penalty": 1.0,
                "max_new_tokens": int(d["max_new_tokens"]), "system_prompt": None, "seed": int(m["seed"]),
                "timeout_s": int(d["episode_wall_s"])}
    if "mode" in d:
        raise P1Error(f"unknown decoding mode {d['mode']!r}")
    if d["temperature"] != 0:
        raise P1Error("P1 is defined as greedy decoding (temperature 0)")
    return {"name": "verlx-p1-greedy", "version": 1, "arm": ARM, "enable_thinking": False,
            "reasoning_effort": None, "do_sample": False, "temperature": None, "top_p": None, "top_k": None,
            "min_p": None, "repetition_penalty": 1.0, "max_new_tokens": int(d["max_new_tokens"]),
            "system_prompt": None, "seed": int(m["seed"]), "timeout_s": int(d["episode_wall_s"])}


def seed_for(gen: dict, item_id: str, rep: int, derive_seed) -> int:
    """Greedy (P1/P2): the original per-item seed, unchanged. Sampled: one seed per (item, repeat),
    so the five samples are independent draws and each is reproducible."""
    if gen["do_sample"]:
        return derive_seed(gen["seed"], item_id, ARM, f"r{rep}")
    return derive_seed(gen["seed"], item_id, ARM)


def determinism(runs: list) -> dict:
    """Compare output token ids of every repeat against repeat 1."""
    if len(runs) < 2:
        return {"repeats": len(runs), "checked": False}
    base = {g["item_id"]: g for g in runs[0]}
    rows, identical = [], True
    for r, gens in enumerate(runs[1:], 2):
        for g in gens:
            a = (base[g["item_id"]].get("meta") or {}).get("output_token_ids")
            b = (g.get("meta") or {}).get("output_token_ids")
            same = a is not None and a == b
            identical &= same
            rows.append({"item_id": g["item_id"], "repeat": r, "identical": same,
                         "len": [len(a or []), len(b or [])]})
    return {"repeats": len(runs), "checked": True, "identical": identical, "rows": rows}


def load_done(path: Path, recs: list) -> dict:
    """Complete rows of an interrupted generations file, keyed by item_id. A torn last line (the job
    was killed mid-write) is dropped; any other unreadable or foreign row refuses the resume."""
    if not path.exists():
        return {}
    want = {r["item_id"]: r["prompt_sha256"] for r in recs}
    lines = path.read_text().split("\n")
    done = {}
    for n, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except ValueError:
            if n == len(lines) - 1:        # unterminated final line: the interrupted write
                break
            raise P1Error(f"resume: unreadable row {n + 1} in {path}")
        if want.get(row.get("item_id")) != row.get("prompt_sha256") or row["item_id"] in done:
            raise P1Error(f"resume: row {n + 1} in {path} does not belong to this run")
        done[row["item_id"]] = row
    return done


def run(args, backend_factory=None) -> int:
    out = Path(args.out)
    resume = bool(getattr(args, "resume", False)) and (out / "run.json").exists()
    if not resume:
        out.mkdir(parents=False, exist_ok=False)
    recs, m = load_prompts(Path(args.prompts), Path(args.manifest))
    gen = gen_cfg_from_manifest(m)
    prior = None
    if resume:
        prior = json.loads((out / "run.json").read_text())
        man_sha = sha256_hex(Path(args.manifest).read_bytes())
        if (prior.get("prompts_sha256"), prior.get("manifest_sha256"), prior.get("generation")) != \
                (m["prompts_sha256"], man_sha, json.loads(json.dumps(gen))):
            raise P1Error("resume: prompts, manifest or decoding differ from the interrupted run")
        done_by_rep = {rep: load_done(out / f"generations-r{rep}.jsonl", recs) for rep in range(1, args.repeats + 1)}
        if not any(len(d) < len(recs) for d in done_by_rep.values()):
            print(json.dumps({"resume": "nothing to do", "out": str(out)}))
    if backend_factory is None:
        if not os.environ.get("SLURM_JOB_ID"):
            raise P1Error("refusing to load the model outside a Slurm job (login nodes and laptops never run it)")
        sys.path.insert(0, str(Path(args.ultron_core).resolve()))
        from ultron_eval.backends import Request
        from ultron_eval.backends.hf import HFBackend
        from ultron_eval.common import derive_seed
        model_cfg = json.loads((Path(args.ultron_core) / args.model_cfg).read_text())

        def backend_factory(context):
            return HFBackend(model_cfg, gen, context), Request, derive_seed
    items = [{"item_id": r["item_id"], "prompt": r["prompt"]} for r in recs]
    t0 = time.time()
    backend, Request, derive_seed = backend_factory({"items": items, "batch_size": 1})
    load_s = time.time() - t0
    # Manifest input cap, measured on the chat-formatted token ids the model will actually see.
    fmt = getattr(backend, "_formatted", {})
    lens = {i: len(f.ids) for i, f in fmt.items()}
    over = {i: n for i, n in lens.items() if n > m["decoding"]["max_input_tokens"]}
    if over:
        raise P1Error(f"prompts over max_input_tokens {m['decoding']['max_input_tokens']}: {over}")
    info = {"stage": m.get("stage", "P1"), "arm": ARM, "job": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
            "started_at": t0, "load_s": round(load_s, 1), "prompts_sha256": m["prompts_sha256"],
            "manifest_sha256": sha256_hex(Path(args.manifest).read_bytes()), "generation": gen,
            "prompt_tokens": lens, "verlx_commit": args.verlx_commit, "ultron_core": str(args.ultron_core),
            "model_cfg": args.model_cfg, "backend": backend.describe() if hasattr(backend, "describe") else None,
            "hardware": backend.hardware() if hasattr(backend, "hardware") else None}
    if prior is not None:
        # The original start stays the run's identity; every (re)start is appended to "sessions".
        sessions = prior.get("sessions") or [{k: prior.get(k) for k in ("job", "host", "started_at", "load_s")}]
        sessions.append({"job": info["job"], "host": info["host"], "started_at": t0, "load_s": info["load_s"],
                         "kept_rows": {f"r{k}": len(v) for k, v in done_by_rep.items()}})
        info.update(job=prior.get("job"), host=prior.get("host"), started_at=prior.get("started_at"),
                    sessions=sessions)
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str))
    runs = []
    for rep in range(1, args.repeats + 1):
        gp = out / f"generations-r{rep}.jsonl"
        done = done_by_rep[rep] if prior is not None else {}
        if done:   # rewrite only the kept complete rows (drops a torn last line), then append
            tmp = gp.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(done[r["item_id"]]) + "\n" for r in recs if r["item_id"] in done))
            os.replace(tmp, gp)
        gens = [done[r["item_id"]] for r in recs if r["item_id"] in done]
        with open(gp, "a" if done else "w") as f:
            for r in recs:
                if r["item_id"] in done:
                    continue
                req = Request(item_id=r["item_id"], task=r["area"], prompt=r["prompt"],
                              seed=seed_for(gen, r["item_id"], rep, derive_seed), attempt=1)
                t1 = time.time()
                g = backend.generate([req])[0]
                row = {"item_id": g.item_id, "area": r["area"], "repeat": rep, "finish_reason": g.finish_reason,
                       "text": g.text, "n_prompt_tokens": g.n_prompt_tokens, "n_output_tokens": g.n_output_tokens,
                       "error": g.error, "wall_s": round(time.time() - t1, 2), "meta": g.meta,
                       "prompt_sha256": r["prompt_sha256"], "item_digest": r["item_digest"]}
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())       # a completed response survives a job kill or node loss
                gens.append(row)
                print(f"[r{rep}] {g.item_id} {g.finish_reason} out={g.n_output_tokens} {row['wall_s']}s", flush=True)
        order = {r["item_id"]: n for n, r in enumerate(recs)}
        runs.append(sorted(gens, key=lambda g: order[g["item_id"]]))
    # Token identity across repeats is a check only for greedy decoding; sampled repeats differ by design.
    det = determinism(runs) if not gen["do_sample"] else {"repeats": len(runs), "checked": False,
                                                          "reason": "sampled decoding: repeats are independent draws"}
    (out / "determinism.json").write_text(json.dumps(det, indent=1))
    info.update(finished_at=time.time(), wall_s=round(time.time() - t0, 1),  # wall_s: this session
                stats=backend.stats() if hasattr(backend, "stats") else None, determinism=det.get("identical"))
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str))
    if hasattr(backend, "close"):
        backend.close()
    errors = sum(g["finish_reason"] == "error" for gens in runs for g in gens)
    print(json.dumps({"items": len(recs), "repeats": args.repeats, "errors": errors,
                      "deterministic": det.get("identical"), "wall_s": info["wall_s"]}))
    return 0 if errors == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True, help="read-only ULTRON-Core git-archive deploy")
    ap.add_argument("--model-cfg", default="configs/models/qwen3.8-27b-nf4.json")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--verlx-commit", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out (keeps every complete row; creates --out if absent)")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except P1Error as e:
        print(f"P1 REFUSED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
