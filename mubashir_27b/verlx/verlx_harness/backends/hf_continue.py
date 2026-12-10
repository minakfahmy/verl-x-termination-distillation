"""P3 inference experiment: continue saved ULTRON thinking traces under a different budget policy.

Written 2026-10-15 (docs/P3_INFERENCE_EXPERIMENT.md). Runs ONLY inside an owner-approved Slurm
GPU job, like hf_local. It reuses ULTRON-Core's HFBackend unchanged for everything that matters
(environment lock, integrity check, model load, tokenizer and chat template checks, prompt rendering,
generation settings) and adds one thing: generation that starts from a saved token prefix.

Budget policy P(T, A, force), applied to every (item, repeat) of a finished source run whose decoding
is identical to this condition's (thinking on, same effort, same sampling values):
  * phase 1, thinking: until the model emits </think>, or T thinking tokens;
  * phase 2, answer:   up to A tokens after </think>, until <|im_end|>;
  * force: if phase 1 reaches T without </think>, the fixed CUE (which ends with </think>) is
    appended and phase 2 runs. Without force such an attempt is truncated.

Why the source run can be reused (no regeneration of completed outputs): sampling is sequential, so
a source sample's first T thinking tokens are a valid draw of this policy's phase 1 whenever the
source did not close its thinking earlier, and a sample that closed its thinking within T with an
answer of at most A tokens is a complete draw of this policy. Only the tokens the source never
generated are new, drawn with seeds derived from (manifest seed, item, repeat, phase). The source
tokens are fed back verbatim, so the pairing with the source sample is exact.

Plan per attempt (plan_row; k = source </think> index, n = source tokens, S = source cap):
  copy            closed at k < T, finished with stop, answer <= A         -> source row as it is
  cut_answer      closed at k < T, answer longer than A                    -> source[:k+1+A], length
  extend_answer   closed at k < T, answer cut by S below A                 -> continue the answer
  force           no close by T and n >= T, force                          -> source[:T] + CUE + answer
  truncate        no close by T and n >= T, no force                       -> source[:T], length
  extend          no close and n == S < T (source truncated by its cap)    -> continue thinking, then
                                                                              answer / force / truncate
  copy            no close, source stopped on its own before T             -> source row as it is

Source rows that were themselves forced (a finished forcing run, e.g. stage-1 condition C) are
continued from where they stopped: their thinking ended with the injected CUE at the same think
budget, so only the answer phase is re-planned (copy / cut_answer / extend_answer against the new
answer budget) and the injected span is carried into the new row unchanged (plan_forced_row).

Optional manifest block "inference" (P0 inference optimisation, hf_prefill.py): chunked prefill,
KV-cache carry between the phases of one attempt, and a GPU memory ceiling. It changes how tokens
are computed, never which policy is applied. Without the block the original single-pass path runs.
`--shard i/n` processes a deterministic disjoint share of the attempts (one GPU per process); seeds
depend only on (manifest seed, item, repeat, condition, phase), never on the shard.

Manifest kind "fresh" (2026-10-17, frozen-configuration confirmation): the same policy run from an
empty prefix, for prompts that have no source run. Every attempt is planned as `extend` from zero
tokens with phase-1 budget T, so thinking, forcing and the answer phase take the identical code path
as the continued rows. The manifest carries the sampling block itself ("generation") instead of a
"source"; `--source` is not used.

Never scores and never executes model output. Rows use the hf_local generation schema, so the
existing grading job (slurm/p3cal_grade_cpu.sbatch) grades them unchanged.

  python -B -s -m verlx_harness.backends.hf_continue --ultron-core DEPLOY --model-cfg CFG \
      --prompts p3cal/prompts.jsonl --manifest p3inf/P3INF_C_MANIFEST.json --source SOURCE_GEN_DIR \
      --out RUN_DIR [--resume]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from .hf_local import ARM, P1Error, load_done, load_prompts, sha256_hex

THINK_CLOSE = "</think>"
CUE = ("\n\nI have used my thinking budget. I will stop thinking here and write the final answer now, "
       "in the required output format.\n</think>\n\n")
KINDS = ("continue", "fresh")
POLICY_KEYS = ("think_budget", "answer_budget", "force", "cue", "seed", "repeats", "timeout_s")
INFERENCE_KEYS = ("prefill_chunk", "kv_carry", "memory_ceiling_gib", "memory_fit")
FIT_KEYS = ("base_gib", "per_token_gib", "per_chunk_token_gib", "source")
EXIT_MEMORY = 4                     # OOM or memory guard: the run stops; the attempt is retried on resume
SOURCE_KEYS = ("job", "files_sha256", "generation")
# Sampling settings the loaded backend must share with the source run (review e8144eec F6).
SAMPLING_KEYS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty")
# Qwen3.8 ids used to plan every row before the model is loaded (F5); re-checked against the tokenizer.
CLOSE_ID, DEFAULT_STOP_IDS = 248069, (248046, 248044)


def load_policy(m: dict) -> dict:
    if m.get("kind") not in KINDS:
        raise P1Error(f"manifest kind must be one of {KINDS}")
    p = m.get("policy") or {}
    if sorted(p) != sorted(POLICY_KEYS):
        raise P1Error(f"policy keys {sorted(p)} != {sorted(POLICY_KEYS)}")
    if m["kind"] == "continue":
        s = m.get("source") or {}
        if sorted(s) != sorted(SOURCE_KEYS):
            raise P1Error(f"source keys {sorted(s)} != {sorted(SOURCE_KEYS)}")
        g = s["generation"]
    else:
        if "source" in m:
            raise P1Error("a fresh manifest has no source")
        g = m.get("generation")
        if not isinstance(g, dict) or "temperature" not in g:
            raise P1Error("a fresh manifest needs a generation block with the sampling settings")
    if not (isinstance(p["think_budget"], int) and p["think_budget"] > 0
            and isinstance(p["answer_budget"], int) and p["answer_budget"] > 0):
        raise P1Error("think_budget and answer_budget must be positive integers")
    if not isinstance(p["force"], bool):
        raise P1Error("force must be true or false")
    if p["force"] and p["cue"] != CUE:
        raise P1Error("a forcing condition must use the frozen CUE")
    if not p["force"] and p["cue"] is not None:
        raise P1Error("a condition without forcing has cue null")
    if not (p["repeats"] and all(isinstance(r, int) and r >= 1 for r in p["repeats"])):
        raise P1Error("repeats must be a non-empty list of positive integers")
    if not (g.get("enable_thinking") and g.get("do_sample")):
        raise P1Error("the source run must be sampled with thinking on")
    return p


def load_inference(m: dict) -> dict | None:
    inf = m.get("inference")
    if inf is None:
        return None
    if sorted(inf) != sorted(INFERENCE_KEYS):
        raise P1Error(f"inference keys {sorted(inf)} != {sorted(INFERENCE_KEYS)}")
    c = inf["prefill_chunk"]
    if not (isinstance(c, int) and c >= 64 and c % 64 == 0):
        raise P1Error("prefill_chunk must be a positive multiple of 64")
    if not isinstance(inf["kv_carry"], bool):
        raise P1Error("kv_carry must be true or false")
    g = inf["memory_ceiling_gib"]
    if not (isinstance(g, (int, float)) and 4 <= g <= 80):
        raise P1Error("memory_ceiling_gib must be a number of GiB (4-80)")
    f = inf["memory_fit"]
    if f is not None and (sorted(f) != sorted(FIT_KEYS)
                          or not all(isinstance(f[k], (int, float)) for k in FIT_KEYS[:3])):
        raise P1Error(f"memory_fit must be null or have keys {sorted(FIT_KEYS)}")
    return inf


def parse_shard(text: str | None) -> tuple[int, int]:
    if not text:
        return 0, 1
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise P1Error(f"--shard must be i/n, got {text!r}") from None
    if not (n >= 1 and 0 <= i < n):
        raise P1Error(f"--shard {text}: need 0 <= i < n")
    return i, n


def shard_of(keys: list, plans: dict, n: int) -> dict:
    """Deterministic disjoint shares: attempts that need the model alternate over the shards in
    (repeat, item) order; copy rows (no model work) all go to shard 0."""
    out, j = {}, 0
    for key in keys:
        if plans[key]["action"] == "copy":
            out[key] = 0
        else:
            out[key], j = j % n, j + 1
    return out


def source_injected(src: dict) -> list | None:
    span = ((src.get("meta") or {}).get("continuation") or {}).get("injected_span")
    return list(span) if span else None


def plan_forced_row(src_ids: list, span: list, close_id: int, src_finish: str, T: int, A: int, cue_len: int) -> dict:
    """Plan for a source row that was itself forced: thinking = src_ids[:span[0]], then the CUE,
    then an answer. The thinking cut must equal this policy's T; only the answer phase is re-planned."""
    a, b = span
    if a != T or b - a != cue_len:
        raise P1Error(f"forced source row cut at {a} with a {b - a}-token cue; this policy needs {T} and {cue_len}")
    if src_ids[a:b].count(close_id) != 1 or close_id in src_ids[:a]:
        raise P1Error("forced source row: </think> must occur once, inside the injected cue")
    ans = len(src_ids) - b                    # answer tokens incl. a final stop token
    if src_finish == "stop" and ans <= A:
        return {"action": "copy", "prefix_len": len(src_ids), "forced_source": True}
    if ans >= A:
        return {"action": "cut_answer", "prefix_len": b + A, "forced_source": True}
    if src_finish != "length":
        raise P1Error(f"forced source row ended {src_finish!r}: cannot extend")
    return {"action": "extend_answer", "prefix_len": len(src_ids), "phase2_budget": A - ans, "forced_source": True}


def plan_row(src_ids: list, close_id: int, stop_ids, src_cap: int, src_finish: str, T: int, A: int,
             force: bool) -> dict:
    """The action for one attempt (see module docstring). Pure: token ids in, plan out."""
    n = len(src_ids)
    k = src_ids.index(close_id) if close_id in src_ids else None
    if k is not None and k < T:               # k thinking tokens precede the close; the live policy allows T
        ans = n - k - 1                       # answer tokens incl. a final stop token
        if src_finish == "stop" and ans <= A:
            return {"action": "copy", "prefix_len": n}
        if ans >= A:
            return {"action": "cut_answer", "prefix_len": k + 1 + A}
        return {"action": "extend_answer", "prefix_len": n, "phase2_budget": A - ans}
    if k is None and src_finish == "stop" and n <= T:
        return {"action": "copy", "prefix_len": n}
    if n >= T:
        return {"action": "force" if force else "truncate", "prefix_len": T}
    if src_finish != "length" or n != src_cap:
        raise P1Error(f"source row ended {src_finish!r} at {n} tokens without </think>: cannot extend")
    return {"action": "extend", "prefix_len": n, "phase1_budget": T - n}


def verbatim(tok, ids) -> str:
    """ULTRON-Core's decoding rule (hf.decode): keep special tokens, no whitespace clean-up."""
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


class Continuer:
    """Generation from a token prefix with ULTRON-Core's loaded HFBackend (model, runtime, tokenizer)."""

    def __init__(self, backend, max_context_tokens: int, timeout_s: int, inference: dict | None = None):
        self.b, self.max_ctx, self.timeout_s = backend, max_context_tokens, timeout_s
        self.inf, self.row_cache, self.guard, self.hp = inference, None, None, None
        if inference is not None:
            from . import hf_prefill as hp          # torch: only on the GPU node or in CPU tests
            self.hp = hp
            dev = getattr(backend.rt, "device", None)
            if dev is None:
                raise P1Error("inference block needs a runtime with a torch device")
            self.guard = hp.Guard(dev, inference["memory_ceiling_gib"], inference["memory_fit"])
            self.guard_info = self.guard.cap()
        self.close_id = backend.tok.convert_tokens_to_ids(THINK_CLOSE)
        self.cue_ids = list(backend.tok.encode(CUE, add_special_tokens=False))
        if self.cue_ids.count(self.close_id) != 1 or verbatim(self.b.tok, self.cue_ids) != CUE:
            raise P1Error("the CUE must round-trip and contain </think> exactly once")
        self.wall = 0.0

    def begin_row(self):
        if self.inf is not None:
            self.row_cache = self.hp.RowCache(self.b.model, self.b.rt.device, self.inf["prefill_chunk"],
                                              self.inf["kv_carry"], self.guard)

    def end_row(self) -> dict | None:
        if self.row_cache is None:
            return None
        stats = dict(self.row_cache.stats)
        self.row_cache.release()
        self.row_cache = None
        return stats

    def generate(self, prompt_ids: list, prefix: list, budget: int, eos: list, seed: int) -> dict:
        ids = list(prompt_ids) + list(prefix)
        if len(ids) + budget > self.max_ctx:
            raise P1Error(f"{len(ids)} context + {budget} new tokens > max_context_tokens {self.max_ctx}")
        settings = dict(self.b.settings, max_new_tokens=budget, eos_token_id=list(eos))
        self.b.rt.reset_peak()
        t0 = time.monotonic()
        extra = {}
        try:
            if self.row_cache is not None:
                seq, extra = self.row_cache.run(ids, settings, seed, self.timeout_s)
                seqs = [seq]
            else:
                seqs = self.b.rt.generate(self.b.model, [ids], [[1] * len(ids)], settings, seed=seed,
                                          timeout_s=self.timeout_s)
        except Exception as e:  # noqa: BLE001 - classified, never swallowed
            if self.hp is not None and isinstance(e, self.hp.MemoryGuard):
                kind = "guard"
            elif self.hp is not None and isinstance(e, self.hp.CacheMismatch):
                kind = "cache"
            else:
                kind = self.b.rt.classify(e)
            self.b.rt.after_error()
            if self.row_cache is not None:
                self.row_cache.release()
                self.row_cache = self.hp.RowCache(self.b.model, self.b.rt.device, self.inf["prefill_chunk"],
                                                  self.inf["kv_carry"], self.guard)
            if kind == "fatal":
                raise
            label = {"oom": "CUDA_OOM", "guard": "MEMORY_GUARD", "cache": "CACHE_MISMATCH"}.get(kind, "GENERATION_ERROR")
            return {"error": f"{label}: {type(e).__name__}: {e}"[:600], "memory_stop": self.inf is not None and kind in ("oom", "guard", "cache")}
        wall = time.monotonic() - t0
        self.wall += wall
        if not (isinstance(seqs, list) and len(seqs) == 1 and list(seqs[0][:len(ids)]) == ids):
            return {"error": "OUTPUT_PROMPT_MISMATCH: generated sequence does not start with the sent context"}
        new = list(seqs[0][len(ids):])
        end = next((i for i, t in enumerate(new) if t in eos), None)
        if end is not None:
            new, hit = new[:end + 1], new[end]
        elif len(new) >= budget:
            new, hit = new[:budget], None
        else:
            return {"error": f"UNEXPLAINED_EARLY_STOP: {len(new)} new tokens, no stop, {wall:.1f}s"}
        mem = self.b.rt.memory() or {}
        return {"new": new, "hit": hit, "wall_s": round(wall, 3), "context_len": len(ids),
                "peak_allocated_bytes": mem.get("peak_allocated"), "peak_reserved_bytes": mem.get("peak_reserved"),
                **{k: v for k, v in extra.items() if k not in ("peak_allocated_bytes", "peak_reserved_bytes")}}


def continue_row(c: Continuer, plan: dict, src: dict, prompt_ids: list, stop_ids: list, A: int, force: bool,
                 seeds) -> dict:
    """Execute one plan; returns the generation fields of the output row."""
    src_ids = list(src["meta"]["output_token_ids"])
    seq, injected, phases = src_ids[:plan["prefix_len"]], [], []
    if plan.get("forced_source"):
        injected = source_injected(src)       # the cue already sits inside the reused prefix
    finish = src["finish_reason"] if plan["action"] == "copy" else "length"

    def run(budget, eos, tag):
        out = c.generate(prompt_ids, seq, budget, eos, seeds(tag))
        phases.append({k: v for k, v in out.items() if k != "new"} | {"phase": tag, "budget": budget,
                                                                       "new_tokens": len(out.get("new", []))})
        return out

    def answer(budget):
        nonlocal seq, finish
        out = run(budget, stop_ids, "answer")
        if "error" in out:
            return out
        seq += out["new"]
        finish = "stop" if out["hit"] is not None else "length"
        return out

    act = plan["action"]
    if act in ("force", "extend"):
        if act == "extend":
            out = run(plan["phase1_budget"], list(stop_ids) + [c.close_id], "think")
            if "error" in out:
                return {"error": out["error"], "phases": phases, "memory_stop": out.get("memory_stop", False)}
            seq += out["new"]
            if out["hit"] == c.close_id:
                out = answer(A)
                if "error" in out:
                    return {"error": out["error"], "phases": phases, "memory_stop": out.get("memory_stop", False)}
                act = "extend+answer"
            elif out["hit"] is not None:
                finish, act = "stop", "extend+stop"
            elif force:
                act = "extend+force"
            else:
                act = "extend+truncate"
        if act in ("force", "extend+force"):
            injected = [len(seq), len(seq) + len(c.cue_ids)]
            seq += c.cue_ids
            out = answer(A)
            if "error" in out:
                return {"error": out["error"], "phases": phases, "memory_stop": out.get("memory_stop", False)}
    elif act == "extend_answer":
        out = answer(plan["phase2_budget"])
        if "error" in out:
            return {"error": out["error"], "phases": phases, "memory_stop": out.get("memory_stop", False)}
    return {"ids": seq, "finish_reason": finish, "action": act, "injected": injected, "phases": phases}


def run(args, backend_factory=None) -> int:
    out = Path(args.out)
    want_resume = bool(getattr(args, "resume", False))
    resume = want_resume and (out / "run.json").exists()
    if not resume:
        if want_resume and out.is_dir() and not any(out.iterdir()):
            pass                                  # the first job died before writing run.json (F4)
        else:
            out.mkdir(parents=False, exist_ok=False)
    recs, m = load_prompts(Path(args.prompts), Path(args.manifest))
    pol = load_policy(m)
    inf = load_inference(m)
    shard_i, shard_n = parse_shard(getattr(args, "shard", None))
    fresh = m["kind"] == "fresh"
    src_rows = {}
    if fresh:
        if getattr(args, "source", None):
            raise P1Error("--source is not used with a fresh manifest")
        s, src_dir, src_run = {"job": None, "generation": m["generation"]}, None, {}
        src_cap, src_stops, cue_len = 0, DEFAULT_STOP_IDS, None
        by_id = {r["item_id"]: r for r in recs}
        gen = dict(s["generation"], max_new_tokens=pol["answer_budget"], timeout_s=pol["timeout_s"])
        plans = {(r["item_id"], rep): {"action": "extend", "prefix_len": 0, "phase1_budget": pol["think_budget"],
                                        "fresh": True} for rep in pol["repeats"] for r in recs}
    else:
        if not getattr(args, "source", None):
            raise P1Error("a continue manifest needs --source")
        src_dir = Path(args.source)
        src_run = json.loads((src_dir / "run.json").read_text())
        s = m["source"]
        if str(src_run.get("job")) != str(s["job"]):
            raise P1Error(f"source job {src_run.get('job')} != manifest {s['job']}")
        if src_run.get("generation") != s["generation"]:
            raise P1Error("source run.json generation differs from the manifest")
        for name, want in s["files_sha256"].items():
            if sha256_hex((src_dir / name).read_bytes()) != want:
                raise P1Error(f"source file {name} digest differs from the manifest")
        src_rows = {}
        for rep in pol["repeats"]:
            name = f"generations-r{rep}.jsonl"
            if name not in s["files_sha256"]:
                raise P1Error(f"repeat {rep}: {name} is not hash-listed in the manifest")
            for ln in (src_dir / name).read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if (r["item_id"], rep) in src_rows:
                        raise P1Error(f"duplicate source row {r['item_id']} r{rep} in {name}")   # F7
                    src_rows[(r["item_id"], rep)] = r
        by_id = {r["item_id"]: r for r in recs}
        for (iid, rep), r in src_rows.items():
            if iid not in by_id or r["prompt_sha256"] != by_id[iid]["prompt_sha256"] or r["repeat"] != rep:
                raise P1Error(f"source row {iid} r{rep} does not belong to these prompts")
        missing = [(r["item_id"], rep) for rep in pol["repeats"] for r in recs if (r["item_id"], rep) not in src_rows]
        if missing:
            raise P1Error(f"source rows missing: {missing[:5]}")
        gen = dict(s["generation"], max_new_tokens=pol["answer_budget"], timeout_s=pol["timeout_s"])
        src_cap = int(s["generation"]["max_new_tokens"])
        src_stops = tuple(((src_run.get("backend") or {}).get("tokenizer") or {}).get("stop_token_ids") or DEFAULT_STOP_IDS)
        cue_len = len(src_run.get("cue_ids") or []) or None

        def plan_of(r):
            if r["finish_reason"] not in ("stop", "length"):
                raise P1Error(f"source row {r['item_id']} r{r['repeat']} finished {r['finish_reason']!r}")
            span = source_injected(r)
            if span is not None:
                if not (pol["force"] and pol["cue"] == (src_run.get("policy") or {}).get("cue") and cue_len):
                    raise P1Error("a forced source row needs a forcing policy with the source run's cue")
                return plan_forced_row(r["meta"]["output_token_ids"], span, CLOSE_ID, r["finish_reason"],
                                       pol["think_budget"], pol["answer_budget"], cue_len)
            return plan_row(r["meta"]["output_token_ids"], CLOSE_ID, src_stops, src_cap, r["finish_reason"],
                            pol["think_budget"], pol["answer_budget"], pol["force"])
        plans = {key: plan_of(r) for key, r in src_rows.items()}   # every row is planned before the model loads (F5)
    order = [(r["item_id"], rep) for rep in pol["repeats"] for r in recs]
    shard = shard_of(order, plans, shard_n)
    manifest_sha = sha256_hex(Path(args.manifest).read_bytes())
    prior = None
    if resume:                                    # F2: a resume must continue the same run
        prior = json.loads((out / "run.json").read_text())
        if (prior.get("prompts_sha256"), prior.get("manifest_sha256"), prior.get("policy"),
                (prior.get("source") or {}).get("job"), prior.get("condition"), prior.get("shard")) != \
                (m["prompts_sha256"], manifest_sha, json.loads(json.dumps(pol)), s["job"], m.get("condition"),
                 [shard_i, shard_n] if shard_n > 1 else None):
            raise P1Error("resume: prompts, manifest, policy, condition, shard or source differ from the interrupted run")
    if backend_factory is None:
        if not os.environ.get("SLURM_JOB_ID"):
            raise P1Error("refusing to load the model outside a Slurm job (login nodes and laptops never run it)")
        sys.path.insert(0, str(Path(args.ultron_core).resolve()))
        from ultron_eval.backends.hf import HFBackend
        from ultron_eval.common import derive_seed
        model_cfg = json.loads((Path(args.ultron_core) / args.model_cfg).read_text())

        def backend_factory(context):
            return HFBackend(model_cfg, gen, context), derive_seed, model_cfg
    items = [{"item_id": r["item_id"], "prompt": r["prompt"]} for r in recs]
    t0 = time.time()
    backend, derive_seed, model_cfg = backend_factory({"items": items, "batch_size": 1})
    fmt = backend._formatted
    if fresh:                                     # an empty source per attempt: the prompt as rendered now
        for rep in pol["repeats"]:
            for r in recs:
                f = fmt[r["item_id"]]
                src_rows[(r["item_id"], rep)] = {
                    "item_id": r["item_id"], "repeat": rep, "text": "", "finish_reason": "length",
                    "n_output_tokens": 0, "n_prompt_tokens": len(f.ids), "wall_s": None, "fresh": True,
                    "meta": {"output_token_ids": [], "assistant_prefix": f.assistant_prefix,
                             "rendered_prompt_sha256": sha256_hex(f.text.encode()),
                             "prompt_ids_sha256": sha256_hex(json.dumps(list(f.ids), sort_keys=True,
                                                                        separators=(",", ":")).encode())}}
    for (iid, rep), r in src_rows.items():   # the prompt the source model saw is the prompt we continue
        if sha256_hex(fmt[iid].text.encode()) != r["meta"]["rendered_prompt_sha256"]:
            raise P1Error(f"{iid}: rendered prompt differs from the source run")
        if fmt[iid].assistant_prefix != r["meta"]["assistant_prefix"]:
            raise P1Error(f"{iid}: assistant prefix differs from the source run")
    c = Continuer(backend, model_cfg["max_context_tokens"], pol["timeout_s"], inf)
    if c.close_id != CLOSE_ID or tuple(backend.stop_ids) != tuple(src_stops):
        raise P1Error(f"tokenizer ids differ from the planning ids ({c.close_id}, {list(backend.stop_ids)})")
    settings = getattr(backend, "settings", {}) or {}
    shared = [k for k in SAMPLING_KEYS if k in settings and k in s["generation"]]
    if "temperature" not in shared or any(settings[k] != s["generation"][k] for k in shared):   # F6
        raise P1Error(f"backend sampling settings differ from the source run: "
                      f"{ {k: [settings.get(k), s['generation'].get(k)] for k in SAMPLING_KEYS} }")
    if cue_len is not None and cue_len != len(c.cue_ids):
        raise P1Error(f"source cue has {cue_len} tokens, this tokenizer gives {len(c.cue_ids)}")
    need = max(len(fmt[i].ids) for i in by_id) + max(pol["think_budget"], src_cap) + len(c.cue_ids) + pol["answer_budget"]
    if need > model_cfg["max_context_tokens"]:
        raise P1Error(f"worst-case context {need} > max_context_tokens {model_cfg['max_context_tokens']}")
    info = {"stage": m.get("stage"), "condition": m.get("condition"), "arm": ARM,
            "job": os.environ.get("SLURM_JOB_ID"), "host": platform.node(), "started_at": t0,
            "load_s": round(time.time() - t0, 1), "prompts_sha256": m["prompts_sha256"],
            "manifest_sha256": manifest_sha, "policy": pol,
            "source": None if fresh else {"dir": str(src_dir), "job": s["job"]}, "generation": gen, "cue_ids": c.cue_ids,
            "verlx_commit": args.verlx_commit, "ultron_core": str(args.ultron_core), "model_cfg": args.model_cfg,
            "max_context_tokens": model_cfg["max_context_tokens"], "inference": inf,
            "memory_cap": getattr(c, "guard_info", None), "shard": [shard_i, shard_n] if shard_n > 1 else None,
            "shard_attempts": sorted(f"{k[0]}:r{k[1]}" for k in order if shard[k] == shard_i),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_uuid": gpu_uuid(backend),
            "backend": backend.describe() if hasattr(backend, "describe") else None,
            "hardware": backend.hardware() if hasattr(backend, "hardware") else None}
    if prior is not None:                         # F3: keep every session, like hf_local
        sessions = prior.get("sessions") or [{k: prior.get(k) for k in ("job", "host", "started_at", "load_s")}]
        sessions.append({"job": info["job"], "host": info["host"], "started_at": t0, "load_s": info["load_s"]})
        info.update(job=prior.get("job"), host=prior.get("host"), started_at=prior.get("started_at"), sessions=sessions)
    write_json_atomic(out / "run.json", info)
    errors, memory_stop = 0, None
    prior_stops = set()
    if (out / "memory-stops.jsonl").exists():
        for ln in (out / "memory-stops.jsonl").read_text().splitlines():
            if ln.strip():
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                prior_stops.add((d.get("item_id"), d.get("repeat")))
    stop_ids = list(backend.stop_ids)
    for rep in pol["repeats"]:
        if memory_stop:
            break
        gp = out / f"generations-r{rep}.jsonl"
        mine = [r for r in recs if shard[(r["item_id"], rep)] == shard_i]
        if not mine:
            continue
        done = load_done(gp, recs) if resume else {}
        if done:
            tmp = gp.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(done[r["item_id"]]) + "\n" for r in recs if r["item_id"] in done))
            os.replace(tmp, gp)
        with open(gp, "a" if done else "w") as f:
            for r in mine:
                if r["item_id"] in done:
                    continue
                src = src_rows[(r["item_id"], rep)]
                plan = plans[(r["item_id"], rep)]
                seeds = (lambda tag, iid=r["item_id"], rp=rep:
                         derive_seed(pol["seed"], iid, ARM, f"r{rp}-{m.get('condition')}-{tag}"))
                t1 = time.time()
                c.begin_row()
                try:
                    res = continue_row(c, plan, src, list(fmt[r["item_id"]].ids), stop_ids, pol["answer_budget"],
                                       pol["force"], seeds)
                finally:
                    cache_stats = c.end_row()
                if res.get("memory_stop"):
                    stop = {"item_id": r["item_id"], "repeat": rep, "error": res["error"],
                            "phases": res.get("phases"), "job": info.get("job"), "at": time.time(),
                            "repeat_of_earlier_stop": (r["item_id"], rep) in prior_stops}
                    with open(out / "memory-stops.jsonl", "a") as ms:
                        ms.write(json.dumps(stop) + "\n")
                        ms.flush()
                        os.fsync(ms.fileno())
                    if not stop["repeat_of_earlier_stop"]:
                        # fail-safe: no row is written (a resume retries this attempt); the run stops here
                        memory_stop = stop
                        print(f"[r{rep}] {r['item_id']} MEMORY STOP: {res['error']}", flush=True)
                        break
                    # second stop on the same attempt (review 62be8fd1 D8): record an error row so the run
                    # can finish; the analysis counts it as missing, never as a model failure
                    print(f"[r{rep}] {r['item_id']} REPEATED MEMORY STOP -> error row", flush=True)
                row = make_row(r, rep, src, plan, res, backend, c, time.time() - t1)
                if cache_stats is not None:
                    row["meta"]["continuation"]["cache"] = cache_stats
                errors += row["finish_reason"] == "error"
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                print(f"[r{rep}] {r['item_id']} {row['meta']['continuation']['action']} {row['finish_reason']} "
                      f"out={row['n_output_tokens']} {row['meta']['continuation']['continuation_wall_s']}s", flush=True)
    counts, cont_wall = {}, 0.0                   # F3: totals over every row on disk, all sessions
    for rep in pol["repeats"]:
        for row in load_done(out / f"generations-r{rep}.jsonl", recs).values():
            cm = (row.get("meta") or {}).get("continuation") or {}
            counts[cm.get("action")] = counts.get(cm.get("action"), 0) + 1
            cont_wall += cm.get("continuation_wall_s") or 0.0
    info.update(finished_at=time.time(), wall_s=round(time.time() - t0, 1), actions=counts,
                continuation_wall_s=round(cont_wall, 1), session_continuation_wall_s=round(c.wall, 1),
                memory_stop=memory_stop)
    write_json_atomic(out / "run.json", info)
    print(json.dumps({"condition": m.get("condition"), "shard": info["shard"], "actions": counts, "errors": errors,
                      "memory_stop": bool(memory_stop), "wall_s": info["wall_s"]}))
    if memory_stop:
        return EXIT_MEMORY
    return 0 if errors == 0 else 1


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def gpu_uuid(backend):
    """The physical GPU this process drives (for the per-worker GPU check); None off-GPU."""
    try:
        import torch
        dev = backend.rt.device
        if dev is None or dev.type != "cuda":
            return None
        return str(torch.cuda.get_device_properties(dev).uuid)
    except Exception:  # noqa: BLE001 - informational only
        return None


def make_row(r: dict, rep: int, src: dict, plan: dict, res: dict, backend, c: Continuer, wall: float) -> dict:
    src_meta = src["meta"]
    src_tps = (src_meta.get("batch") or {}).get("output_tokens_per_s") or None
    cont = {"condition_action": plan["action"], "action": res.get("action", plan["action"]),
            "fresh": bool(src.get("fresh")),
            "source_text_sha256": sha256_hex(src["text"].encode()), "source_finish_reason": src["finish_reason"],
            "source_n_output_tokens": src["n_output_tokens"], "prefix_len": plan["prefix_len"],
            "phases": res.get("phases", []), "continuation_wall_s": round(wall, 2)}
    base = {"item_id": r["item_id"], "area": r["area"], "repeat": rep, "prompt_sha256": r["prompt_sha256"],
            "item_digest": r["item_digest"], "n_prompt_tokens": src["n_prompt_tokens"]}
    if "error" in res:
        return dict(base, finish_reason="error", text=None, n_output_tokens=None, error=res["error"], wall_s=None,
                    meta={"continuation": cont})
    ids = res["ids"]
    stop_ids = set(backend.stop_ids)
    body = ids[:-1] if ids and ids[-1] in stop_ids and res["finish_reason"] == "stop" else ids
    if res["action"] == "copy":
        text = src["text"]                     # the source row, byte for byte
    else:
        text = src_meta["assistant_prefix"] + verbatim(backend.tok, body)
    inj = res["injected"] or []
    n_inj = (inj[1] - inj[0]) if inj else 0
    generated = len(ids) - n_inj
    reused = min(plan["prefix_len"], len(ids))
    inj_in_prefix = max(0, min(inj[1], reused) - inj[0]) if inj else 0
    copied = res["action"] == "copy" and src.get("wall_s") is not None
    if src.get("fresh"):
        wall_total = round(wall, 2)            # nothing reused: the attempt's own measured time
    elif plan.get("forced_source"):
        # the source row's wall_s already charges its own prefix; add only what this run spent
        wall_total = None if src.get("wall_s") is None else round(src["wall_s"] + (0 if copied else wall), 2)
    else:
        # Time per response: the reused prefix is charged at the source sample's own measured rate.
        prefix_s = (reused / src_tps) if src_tps else None
        wall_total = src["wall_s"] if copied else (round(prefix_s + wall, 2) if prefix_s is not None else None)
    close_at = ids.index(c.close_id) if c.close_id in ids else None
    cont.update(injected_span=inj or None, injected_tokens=n_inj, forced=bool(n_inj),
                reused_source_tokens=reused - inj_in_prefix,
                new_model_tokens=generated - (reused - inj_in_prefix),
                wall_s_estimated=not copied and not src.get("fresh"),
                boundaries={"think_close_index": close_at,
                            "think_tokens": (inj[0] if inj else close_at),
                            "answer_tokens": (len(body) - inj[1]) if inj else
                            (None if close_at is None else len(body) - close_at - 1)})
    return dict(base, finish_reason=res["finish_reason"], text=text, n_output_tokens=generated, error=None,
                wall_s=wall_total,
                meta={"assistant_prefix": src_meta["assistant_prefix"],
                      "stop_token_id": ids[-1] if res["finish_reason"] == "stop" else None,
                      "output_token_ids": ids, "prompt_ids_sha256": src_meta.get("prompt_ids_sha256"),
                      "rendered_prompt_sha256": src_meta.get("rendered_prompt_sha256"), "continuation": cont})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultron-core", required=True)
    ap.add_argument("--model-cfg", required=True,
                    help="model config; an absolute path selects a harness-owned copy (e.g. a larger context)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--source", default=None,
                    help="finished source run directory (run.json + generations-r*.jsonl); not used with a fresh manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verlx-commit", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--shard", default=None, help="i/n: process the i-th of n disjoint attempt shares (one GPU each)")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except P1Error as e:
        print(f"P3INF REFUSED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
