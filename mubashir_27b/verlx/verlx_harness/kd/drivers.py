"""Generation drivers for the KD study: training-set rollouts (verified-pool input) and sealed-test evaluation.

Both drivers run ONE code path, the frozen C4096 runner's own per-attempt logic, unchanged:
  hf_continue.plan_row  on an empty source (manifest kind "fresh")  ->  action "extend" with phase-1 budget T
  hf_continue.continue_row  thinking until </think> or T tokens, then the CUE (forced close) and the answer phase
  hf_continue.Continuer     chunked prefill + KV carry + memory ceiling (hf_prefill.RowCache), i.e. the frozen
                            inference block
  hf_continue.make_row      the hf_local / hf_continue row schema the CPU grading jobs already read
One pass per attempt therefore yields both outcomes the study needs: the unforced one (did the model close its
thinking on its own within T?) and the forced one (the answer after the CUE at T). This module adds only:
  * Policy: the frozen C4096 values read from p3conf/FROZEN_CONFIG_C4096.json (hash-checked by gpu_wiring), or a
    budget-scaled copy for CPU smoke runs that is marked frozen=False and refused by every real (non-synthetic)
    entry point;
  * the accounting block meta.sdgen (closed_naturally, forced, think_tokens, ...) that tools/kd_pool.py and
    analysis.rows_from_generations read; the field name is shared with tools/sdgen_bench.py e2e rows;
  * resumable, fsynced per-repeat output files and a run identity a resume must match;
  * eval_items(): per-item outcomes (termination, closure, correctness, tokens, latency) for the arms.

It never grades and never executes model output: verdicts come from tools/kd_grade.py (the qualified sandbox) or,
in CPU smoke runs only, from a synthetic verifier that executes nothing. The adapter (S / D1 / D2, study arms
A2 / A3 / A4) is applied by the caller before the backend is handed in, exactly as tools/sdgen_bench.py --adapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from ..backends import hf_continue as HC
from ..backends.hf_local import load_done
from . import repetition as RP

ARM_BASE = "ultron-27b"
KINDS = ("rollout", "eval")


class DriverError(RuntimeError):
    pass


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


@dataclass(frozen=True)
class Policy:
    think_budget: int
    answer_budget: int
    cue: str
    force: bool
    stop_tokens: tuple
    think_close: str
    prefill_chunk: int
    kv_carry: bool
    memory_ceiling_gib: float
    sampling: dict = field(default_factory=dict)
    frozen: bool = False
    frozen_sha256: str | None = None
    max_context_tokens: int = 32768

    def inference(self) -> dict:
        return {"prefill_chunk": self.prefill_chunk, "kv_carry": self.kv_carry,
                "memory_ceiling_gib": self.memory_ceiling_gib, "memory_fit": None}

    def as_dict(self) -> dict:
        d = asdict(self)
        d["stop_tokens"] = list(d["stop_tokens"])
        return d


def frozen_policy(repo_root) -> Policy:
    """The frozen C4096 policy; gpu_wiring.frozen_config checks the frozen file and model config hashes."""
    from ..bench import gpu_wiring as gw
    fz, mc = gw.frozen_config(repo_root)
    p, inf, g = fz["policy"], fz["inference"], fz["generation"]
    if p["cue"] != HC.CUE or p["think_close"] != HC.THINK_CLOSE or p["force"] is not True:
        raise DriverError("frozen policy differs from the runner's CUE / think close / force")
    return Policy(think_budget=int(p["think_budget"]), answer_budget=int(p["answer_budget"]), cue=p["cue"],
                  force=True, stop_tokens=tuple(p["stop_tokens"]), think_close=p["think_close"],
                  prefill_chunk=int(inf["prefill_chunk"]), kv_carry=bool(inf["kv_carry"]),
                  memory_ceiling_gib=float(inf["memory_ceiling_gib"]),
                  sampling={k: g[k] for k in ("do_sample", "temperature", "top_p", "top_k", "min_p",
                                              "repetition_penalty")},
                  frozen=True, frozen_sha256=gw.FROZEN_SHA, max_context_tokens=int(mc["max_context_tokens"]))


def scaled_policy(repo_root, *, think_budget: int, answer_budget: int, prefill_chunk: int = 64,
                  max_context_tokens: int = 4096) -> Policy:
    """The frozen policy with smaller budgets / chunk for CPU smoke runs on tiny models. NOT the frozen
    configuration (frozen=False): real entry points refuse it."""
    p = frozen_policy(repo_root)
    return replace(p, think_budget=int(think_budget), answer_budget=int(answer_budget),
                   prefill_chunk=int(prefill_chunk), frozen=False, max_context_tokens=int(max_context_tokens))


def check_backend(backend, policy: Policy) -> dict:
    """The backend must stop and sample exactly as the policy says. Returns the policy's token ids."""
    tok = backend.tok
    stops = [tok.convert_tokens_to_ids(t) for t in policy.stop_tokens]
    if list(backend.stop_ids) != stops:
        raise DriverError(f"backend stop ids {list(backend.stop_ids)} != policy {stops}")
    s = getattr(backend, "settings", {}) or {}
    for k, v in policy.sampling.items():
        if s.get(k) != v:
            raise DriverError(f"backend sampling {k}={s.get(k)!r} != policy {v!r}")
    close = tok.convert_tokens_to_ids(policy.think_close)
    return {"close_id": close, "stop_ids": stops}


def accounting(row: dict, policy: Policy) -> dict:
    """meta.sdgen for one hf_continue fresh row (the schema tools/kd_pool.py and analysis read)."""
    cont = row["meta"]["continuation"]
    act, b = cont["action"], cont["boundaries"]
    ids = row["meta"]["output_token_ids"]
    closed, forced = act == "extend+answer", act == "extend+force"
    if closed or forced:
        think = b["think_tokens"]
        finish = "answer_cap" if row["finish_reason"] == "length" else "stop"
    elif act == "extend+stop":
        think, finish = len(ids) - 1, "stop_in_think"
    else:                                      # extend+truncate (force off) or anything unexpected
        think, finish = len(ids), "length"
    return {"closed_naturally": closed, "forced": forced, "think_tokens": int(think),
            "answer_tokens": b["answer_tokens"], "cue_tokens": cont["injected_tokens"], "finish": finish,
            "think_budget": policy.think_budget, "answer_budget": policy.answer_budget,
            "policy_frozen": policy.frozen}


def _fsync_line(fh, obj) -> None:
    fh.write(json.dumps(obj, sort_keys=True) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


EVAL_MODES = ("development", "confirmatory")


def generate(backend, prompts: list, policy: Policy, *, out_dir, repeats, seed: int, derive_seed, kind: str,
             arm: str, adapter: dict | None = None, timeout_s: int = 1800, resume: bool = True,
             synthetic: bool = False, evaluation: dict | None = None, log=print) -> dict:
    """Run every (prompt, repeat) attempt under `policy`; rows go to <out>/generations-r<rep>.jsonl (fsynced per
    row). A resume keeps complete rows (a torn last line is dropped) and requires the same run identity.

    prompts: rows {"item_id", "area", "prompt", "prompt_sha256", "item_digest"} (tools/kd_pool.py prompts / eval
    prompts). derive_seed(seed, item_id, arm, tag) -> int: ULTRON-Core's derive_seed on the GPU node.

    evaluation (kind "eval" only): {"mode": "development" | "confirmatory", "manifest_sha256", "template_sha256"}.
    It defaults to development; confirmatory needs the published manifest digest. It is part of the run identity
    and of every row, so development generations can never pass as confirmatory ones (review e146fad2 H1)."""
    if kind not in KINDS:
        raise DriverError(f"kind must be one of {KINDS}")
    ev = None
    if kind == "eval":
        ev = dict(evaluation or {"mode": "development"})
        if ev.get("mode") not in EVAL_MODES:
            raise DriverError(f"evaluation mode must be one of {EVAL_MODES}")
        if ev["mode"] == "confirmatory" and not (isinstance(ev.get("manifest_sha256"), str)
                                                 and len(ev["manifest_sha256"]) == 64):
            raise DriverError("a confirmatory evaluation needs the published manifest_sha256")
    elif evaluation is not None:
        raise DriverError("evaluation applies to kind 'eval' only")
    if not policy.frozen and not synthetic:
        raise DriverError("a budget-scaled (non-frozen) policy is for synthetic CPU runs only")
    if len({p["item_id"] for p in prompts}) != len(prompts):
        raise DriverError("duplicate prompt ids")
    for p in prompts:
        if sha(p["prompt"]) != p["prompt_sha256"]:
            raise DriverError(f"{p['item_id']}: prompt sha256 mismatch")
    ids = check_backend(backend, policy)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    identity = {"kind": kind, "arm": arm, "policy": policy.as_dict(), "seed": int(seed),
                "repeats": [int(r) for r in repeats], "adapter": adapter, "synthetic": bool(synthetic),
                "evaluation": ev,
                "prompts_sha256": sha(json.dumps([[p["item_id"], p["prompt_sha256"]] for p in prompts]))}
    rj = out / "run.json"
    if rj.exists():
        prior = json.loads(rj.read_text())
        if not resume:
            raise DriverError(f"{out} already holds a run (pass resume=True to continue it)")
        if prior.get("identity") != json.loads(json.dumps(identity)):
            raise DriverError("resume: kind, arm, policy, seed, repeats, adapter or prompts differ from the run on disk")
    c = HC.Continuer(backend, policy.max_context_tokens, timeout_s, policy.inference())
    if c.close_id != ids["close_id"] or c.cue_ids != list(backend.tok.encode(policy.cue, add_special_tokens=False)):
        raise DriverError("tokenizer close id / cue ids differ from the policy")
    fmt = {p["item_id"]: backend.fmt.format(p["prompt"]) for p in prompts}
    need = max(len(f.ids) for f in fmt.values()) + policy.think_budget + len(c.cue_ids) + policy.answer_budget
    if need > policy.max_context_tokens:
        raise DriverError(f"worst-case context {need} > max_context_tokens {policy.max_context_tokens}")
    _write_json(rj, {"identity": identity, "started_at": time.time(), "cue_ids": c.cue_ids,
                     "job": os.environ.get("SLURM_JOB_ID"), "memory_cap": getattr(c, "guard_info", None)})
    stop_ids = list(backend.stop_ids)
    stats = {"attempts": 0, "written": 0, "skipped_done": 0, "errors": 0, "memory_stop": None}
    for rep in identity["repeats"]:
        gp = out / f"generations-r{rep}.jsonl"
        done = load_done(gp, prompts) if gp.exists() else {}
        if done:                                    # rewrite without a torn tail, keep file order
            tmp = gp.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(done[p["item_id"]], sort_keys=True) + "\n" for p in prompts
                                   if p["item_id"] in done))
            os.replace(tmp, gp)
        with open(gp, "a") as fh:
            for p in prompts:
                iid = p["item_id"]
                stats["attempts"] += 1
                if iid in done:
                    stats["skipped_done"] += 1
                    continue
                f = fmt[iid]
                src = {"item_id": iid, "repeat": rep, "text": "", "finish_reason": "length", "n_output_tokens": 0,
                       "n_prompt_tokens": len(f.ids), "wall_s": None, "fresh": True,
                       "meta": {"output_token_ids": [], "assistant_prefix": f.assistant_prefix,
                                "rendered_prompt_sha256": sha(f.text),
                                "prompt_ids_sha256": sha(json.dumps(list(f.ids), separators=(",", ":")))}}
                plan = HC.plan_row([], c.close_id, stop_ids, 0, "length", policy.think_budget,
                                   policy.answer_budget, policy.force)
                if plan["action"] != "extend" or plan["phase1_budget"] != policy.think_budget:
                    raise DriverError(f"fresh plan is not extend-from-zero: {plan}")
                seeds = (lambda tag, iid=iid, rp=rep: derive_seed(int(seed), iid, ARM_BASE, f"r{rp}-{kind}-{tag}"))
                t1 = time.monotonic()
                c.begin_row()
                try:
                    res = HC.continue_row(c, plan, src, list(f.ids), stop_ids, policy.answer_budget, policy.force,
                                          seeds)
                finally:
                    cache_stats = c.end_row()
                if res.get("memory_stop"):
                    stats["memory_stop"] = {"item_id": iid, "repeat": rep, "error": res["error"]}
                    with open(out / "memory-stops.jsonl", "a") as ms:
                        _fsync_line(ms, dict(stats["memory_stop"], at=time.time()))
                    log(f"[{kind}/{arm} r{rep}] {iid} MEMORY STOP: {res['error']}")
                    break
                row = HC.make_row(dict(p, area=p.get("area", "coding")), rep, src, plan, res, backend, c,
                                  time.monotonic() - t1)
                if cache_stats is not None:
                    row["meta"]["continuation"]["cache"] = cache_stats
                row["meta"]["seed"] = seeds("think")    # error rows too: the trace ledger keys every attempt by it
                if row["finish_reason"] == "error":
                    stats["errors"] += 1
                else:
                    row["meta"]["sdgen"] = accounting(row, policy)
                    row["meta"]["prompt_token_ids"] = list(f.ids)
                row["meta"]["kd"] = {"kind": kind, "arm": arm, "policy_frozen": policy.frozen,
                                     "adapter_sha256": (adapter or {}).get("sha256"),
                                     "eval_mode": (ev or {}).get("mode"),
                                     "eval_manifest_sha256": (ev or {}).get("manifest_sha256"),
                                     "template_sha256": (ev or {}).get("template_sha256"),
                                     "item_content_sha256": p.get("content_sha256")}
                _fsync_line(fh, row)
                stats["written"] += 1
                if row["finish_reason"] != "error":
                    s = row["meta"]["sdgen"]
                    log(f"[{kind}/{arm} r{rep}] {iid} {row['meta']['continuation']['action']} think={s['think_tokens']}"
                        f" answer={s['answer_tokens']} {row['wall_s']}s")
        if stats["memory_stop"]:
            break
    prior = json.loads(rj.read_text())
    _write_json(rj, dict(prior, finished_at=time.time(), stats=stats))
    return stats


def read_rows(out_dir, repeats) -> list:
    rows = []
    for rep in repeats:
        p = Path(out_dir) / f"generations-r{rep}.jsonl"
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def candidate_id(row) -> str:
    """The id tools/kd_pool.py and analysis.rows_from_generations use: item#r<repeat>s<seed>."""
    return f"{row['item_id']}#r{row['repeat']}s{row['meta']['seed']}"


# ------------------------------------------------------------------------------------------------ evaluation

def answer_block(text: str) -> dict:
    """Closure: the final answer block after the last </think> (the grader's own extraction, graders/lcb.py)."""
    from ..graders import lcb
    ans = lcb.answer_part(text.replace("\r\n", "\n"))
    code = lcb.extract_code(ans)
    return {"answer_chars": len(ans), "code_block": bool(code.strip()), "code_sha256": sha(code) if code.strip() else None}


def eval_items(rows: list, verdicts: dict, policy: Policy) -> list:
    """Per-attempt outcomes for one arm. verdicts: {candidate_id: VerifyResult dict} from the qualified sandbox
    (tools/kd_grade.py). An ungraded or blocked attempt is refused (never counted as a model failure).

      termination  the model emitted </think> itself within the think budget (closed_naturally)
      closure      the final answer block (a fenced code block after the last </think>) is present
      correctness  the sandbox verdict on that answer (natural answer if it closed, else the forced answer)
      tokens       think / cue / answer / total output tokens; latency = wall seconds of the attempt"""
    out = []
    for r in rows:
        cid = candidate_id(r) if r.get("error") is None else f"{r['item_id']}#r{r['repeat']}"
        if r.get("error") is not None:
            out.append({"candidate_id": cid, "item_id": r["item_id"], "repeat": r["repeat"], "error": r["error"]})
            continue
        v = verdicts.get(cid)
        if v is None:
            raise DriverError(f"{cid}: no verdict")
        if v.get("verdict") == "blocked_isolation":
            raise DriverError(f"{cid}: not graded (sandbox not qualified)")
        if v.get("answer_sha256") is not None and v["answer_sha256"] != sha(r["text"]):
            raise DriverError(f"{cid}: verdict was produced for a different answer text")
        s = r["meta"]["sdgen"]
        blk = answer_block(r["text"])
        term = bool(s["closed_naturally"]) and s["think_tokens"] <= policy.think_budget
        out.append({"candidate_id": cid, "item_id": r["item_id"], "repeat": r["repeat"], "error": None,
                    "termination": term, "forced": bool(s["forced"]), "finish": s["finish"],
                    "closure": blk["code_block"], "correct": bool(v["passed"]), "verdict": v.get("verdict"),
                    "natural_pass": term and bool(v["passed"]), "forced_pass": bool(v["passed"]),
                    "think_tokens": s["think_tokens"], "answer_tokens": s["answer_tokens"],
                    "cue_tokens": s["cue_tokens"], "output_tokens": r["n_output_tokens"],
                    "latency_s": r["wall_s"],
                    # frozen loop detector on the think segment (kd/repetition.py; independent review R3 E1), reported separately
                    "repetition": RP.detect(r["meta"]["output_token_ids"][:int(s["think_tokens"])])})
    return out


def eval_summary(items: list) -> dict:
    ok = [i for i in items if i.get("error") is None]
    n = len(ok)
    mean = (lambda k: sum(bool(i[k]) for i in ok) / n) if n else (lambda k: None)  # noqa: E731
    lat = sorted(i["latency_s"] for i in ok if i["latency_s"] is not None)
    solved = sum(i["natural_pass"] for i in ok)
    return {"attempts": len(items), "errors": len(items) - n, "termination": mean("termination"),
            "closure": mean("closure"), "correct": mean("correct"), "natural_pass": mean("natural_pass"),
            "think_tokens_mean": sum(i["think_tokens"] for i in ok) / n if n else None,
            "output_tokens_mean": sum(i["output_tokens"] for i in ok) / n if n else None,
            "think_tokens_per_natural_solve": sum(i["think_tokens"] for i in ok) / solved if solved else None,
            "latency_s_median": lat[len(lat) // 2] if lat else None, "latency_s_total": round(sum(lat), 3),
            "repetition": RP.summarise(i["repetition"] for i in ok if "repetition" in i)}


def eval_prompts(items: list, template: str) -> list:
    """Sealed-test public items -> prompt rows (same template mechanism as tools/kd_pool.py prompts). Hidden fields are
    refused; item_digest is the canonical digest of the public item."""
    from . import dataset as D
    bad = ("tests", "hidden_tests", "private_test_cases", "solutions", "reference_solution")
    out = []
    for it in items:
        if any(k in it for k in bad):
            raise DriverError(f"{it['item_id']}: evaluation prompt input carries hidden fields")
        prompt = template.format(statement=it["statement"], starter_code=it.get("starter_code", ""))
        out.append({"item_id": it["item_id"], "area": "coding", "prompt": prompt, "prompt_sha256": sha(prompt),
                    "item_digest": sha(json.dumps(it, sort_keys=True)),
                    "content_sha256": D.sha256_bytes(D.canon(it))})    # = the frozen manifest's content_sha256
    return out
