"""Hugging Face transformers backend: a real causal LM (e.g. Qwen3.8-27B, NF4) behind the B2 contract.

Split of responsibilities:
  - this module: everything that decides *what* is computed and *how results are interpreted*
    (config validation, chat formatting, token accounting, padding, prompt/continuation
    separation, finish reasons, error classification, provenance). It is pure Python and is
    tested on CPU against mock tokenizers and models (tests/test_hf_backend.py);
  - ``hf_torch.TorchRuntime``: the thin adapter that touches torch/transformers (load, tensors,
    ``model.generate``, CUDA memory). Swappable, so the logic above is testable without a GPU.

Lifecycle of one backend (one runner session):
  1. validate the model and generation configs; unknown keys and silently-ignored settings are
     refused (e.g. temperature with greedy decoding, thinking without an explicit effort);
  2. environment drift guard against the env lock; model-file integrity against the manifest;
  3. load the tokenizer; check the chat-template hash and the special-token ids;
  4. pre-flight: render and tokenize every planned prompt, refuse the run if any prompt plus
     max_new_tokens exceeds the context budget (never truncate silently);
  5. load the model on exactly one device (offloading is refused), check its class;
  6. generate in the runner's static batches; classify each row as stop / length / timeout.

Output text = assistant prefix forced by the chat template + decoded continuation (see
backends/__init__.py). For Qwen3.x with thinking on, the template ends the prompt with
"<think>\\n", so the model never emits the opening tag itself; without the prefix, a
continuation truncated inside thinking would look like a plain answer to the scorer.
"""
import json
import os
import re
import time
from dataclasses import dataclass

from ..common import canonical_json, sha256_hex
from . import Backend, BackendFatalError, BackendInitError, Generation

HF_BACKEND_VERSION = "hf-1"
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SMALL_FILE_BYTES = 64 * 2 ** 20        # files up to this size are SHA-256 checked at every load

_NONE = type(None)
MODEL_FIELDS = {
    "name": str, "backend": str, "model_id": str, "revision": str, "path": str,
    "integrity_manifest": (str, _NONE), "adapter": _NONE, "architecture": str,
    "quantization": dict, "device": str, "attn_implementation": str, "max_context_tokens": int,
    "chat_format": str, "chat": dict, "special_tokens": dict, "stop_tokens": list,
    "pad_token": str, "env_lock": (str, _NONE),
}
MODEL_OPTIONAL = {"note": str}
CHAT_FIELDS = {"template_sha256": str, "assistant_header": str, "reasoning_efforts": list}
QUANT_FIELDS = {
    "bitsandbytes-nf4": {"method": str, "double_quant": bool, "compute_dtype": str, "quant_storage": str},
    "none": {"method": str, "dtype": str},
}
DTYPES = ("bfloat16", "float16", "float32")
ATTN = ("sdpa", "eager")
GEN_KEYS = ("name", "version", "arm", "enable_thinking", "reasoning_effort", "do_sample",
            "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_new_tokens",
            "system_prompt", "seed", "timeout_s")
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p")


def _typed(value, typ):
    if typ is int or typ == (int, float):
        return isinstance(value, typ) and not isinstance(value, bool)
    return isinstance(value, typ)


def _check_fields(obj, fields, what, problems, optional=()):
    for k, typ in fields.items():
        if k not in obj:
            problems.append(f"{what}: missing field {k!r}")
        elif not _typed(obj[k], typ):
            problems.append(f"{what}: field {k!r} has the wrong type ({type(obj[k]).__name__})")
    unknown = sorted(set(obj) - set(fields) - set(optional))
    if unknown:
        problems.append(f"{what}: unknown fields {unknown}")


def validate_model_cfg(cfg):
    """Refuse incomplete, unknown or inconsistent model configs. Returns cfg unchanged."""
    if not isinstance(cfg, dict):
        raise BackendInitError("model config must be a JSON object")
    p = []
    _check_fields(cfg, MODEL_FIELDS, "model", p, MODEL_OPTIONAL)
    if p:
        raise BackendInitError("; ".join(p))
    if cfg["backend"] != "hf":
        p.append(f"model: backend {cfg['backend']!r} is not 'hf'")
    q = cfg["quantization"]
    if q.get("method") not in QUANT_FIELDS:
        p.append(f"quantization: unsupported method {q.get('method')!r} "
                 f"(supported: {sorted(QUANT_FIELDS)})")
    else:
        _check_fields(q, QUANT_FIELDS[q["method"]], "quantization", p)
        for k in ("compute_dtype", "dtype"):
            if k in q and q[k] not in DTYPES:
                p.append(f"quantization: {k} {q[k]!r} not in {DTYPES}")
        if q["method"] == "bitsandbytes-nf4" and q.get("quant_storage") != "uint8":
            p.append("quantization: only quant_storage 'uint8' is supported")
    dev = cfg["device"]
    if not re.fullmatch(r"cuda:\d+|cpu", dev):
        p.append(f"device {dev!r} must be 'cuda:N' or 'cpu' (one device; no automatic placement)")
    elif dev == "cpu" and q.get("method") != "none":
        p.append("bitsandbytes 4-bit quantization requires a CUDA device")
    if cfg["attn_implementation"] not in ATTN:
        p.append(f"attn_implementation {cfg['attn_implementation']!r} not in {ATTN}")
    if cfg["max_context_tokens"] <= 0:
        p.append("max_context_tokens must be positive")
    chat = cfg["chat"]
    _check_fields(chat, CHAT_FIELDS, "chat", p)
    if not re.fullmatch(r"[0-9a-f]{64}", str(chat.get("template_sha256", ""))):
        p.append("chat.template_sha256 must be a lowercase SHA-256 hex digest")
    if chat.get("template_sha256") and chat["template_sha256"] not in cfg["chat_format"]:
        p.append("chat_format must name the chat template hash (it is part of the run identity)")
    special = cfg["special_tokens"]
    if not special or not all(isinstance(k, str) and _typed(v, int) for k, v in special.items()):
        p.append("special_tokens must map token strings to integer ids")
    names = list(cfg["stop_tokens"]) + [cfg["pad_token"]]
    missing = [t for t in names if t not in special]
    if not cfg["stop_tokens"] or missing:
        p.append(f"stop_tokens/pad_token must be non-empty and listed in special_tokens (missing {missing})")
    if p:
        raise BackendInitError("; ".join(p))
    return cfg


def validate_gen_cfg(gen, model_cfg, batch_size):
    """Refuse generation configs whose settings would be silently ignored or defaulted."""
    p = []
    unknown = sorted(set(gen) - set(GEN_KEYS))
    if unknown:
        p.append(f"generation: unknown fields {unknown}")
    missing = sorted(set(GEN_KEYS) - set(gen))
    if missing:
        p.append(f"generation: missing fields {missing}")
    if p:
        raise BackendInitError("; ".join(p))
    efforts = model_cfg["chat"]["reasoning_efforts"]
    if gen["enable_thinking"]:
        if gen["reasoning_effort"] not in efforts:
            p.append(f"thinking needs an explicit reasoning_effort in {efforts} "
                     f"(got {gen['reasoning_effort']!r}; the template would default silently)")
    elif gen["reasoning_effort"] is not None:
        p.append("reasoning_effort must be null when thinking is off (the template ignores it)")
    if gen["do_sample"]:
        t, tp, tk, mp = (gen[k] for k in SAMPLING_KEYS)
        if not (_typed(t, (int, float)) and t > 0):
            p.append("sampling: temperature must be > 0")
        if not (_typed(tp, (int, float)) and 0 < tp <= 1):
            p.append("sampling: top_p must be in (0, 1]")
        if not (_typed(tk, int) and tk >= 0):
            p.append("sampling: top_k must be an integer >= 0")
        if mp is not None and not (_typed(mp, (int, float)) and 0 <= mp < 1):
            p.append("sampling: min_p must be null or in [0, 1)")
        if batch_size != 1:
            p.append("sampling with batch_size > 1 is refused: transformers draws one random stream "
                     "per batch, so per-item seeds could not be honoured")
    else:
        set_ = [k for k in SAMPLING_KEYS if gen[k] is not None]
        if set_:
            p.append(f"greedy decoding ignores {set_}; set them to null")
    rp = gen["repetition_penalty"]
    if not (_typed(rp, (int, float)) and rp > 0):
        p.append("repetition_penalty must be a positive number")
    if gen["system_prompt"] is not None and not isinstance(gen["system_prompt"], str):
        p.append("system_prompt must be null or a string")
    if not (_typed(gen["max_new_tokens"], int) and gen["max_new_tokens"] > 0):
        p.append("max_new_tokens must be a positive integer")
    elif gen["max_new_tokens"] >= model_cfg["max_context_tokens"]:
        p.append("max_new_tokens must leave room for the prompt within max_context_tokens")
    if p:
        raise BackendInitError("; ".join(p))


def generation_settings(gen, stop_ids, pad_id):
    """The complete transformers GenerationConfig. It replaces the checkpoint's defaults (which
    for Qwen3.8 are sampling with temperature 1.0), so nothing is inherited implicitly."""
    s = {"do_sample": gen["do_sample"], "num_beams": 1, "max_new_tokens": gen["max_new_tokens"],
         "repetition_penalty": float(gen["repetition_penalty"]), "eos_token_id": list(stop_ids),
         "pad_token_id": pad_id, "use_cache": True,
         "temperature": None, "top_p": None, "top_k": None, "min_p": None}
    if gen["do_sample"]:
        s.update(temperature=float(gen["temperature"]), top_p=float(gen["top_p"]),
                 top_k=gen["top_k"], min_p=None if gen["min_p"] is None else float(gen["min_p"]))
    return s


def resolve_path(path, environ=None):
    """Expand ${VAR} strictly (an unset variable is an error, never an empty string)."""
    env = os.environ if environ is None else environ

    def sub(m):
        if m.group(1) not in env:
            raise BackendInitError(f"model path uses ${{{m.group(1)}}}, which is not set")
        return env[m.group(1)]
    out = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", sub, path)
    if "$" in out or not os.path.isabs(out):
        raise BackendInitError(f"model path {path!r} must resolve to an absolute path (got {out!r})")
    if not os.path.isdir(out):
        raise BackendInitError(f"model directory not found: {out}")
    return out


def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_integrity(model_dir, manifest_path, revision):
    """Every manifest file present with the recorded size; small files (configs, tokenizer,
    template, shard index) SHA-256 checked. Weight shards are size-checked here; their full
    SHA-256 is re-verified by tools/verify_model.py (pilot step 0), ~75 s for 55.6 GB."""
    if manifest_path is None:
        return {"status": "unverified"}
    mpath = manifest_path if os.path.isabs(manifest_path) else os.path.join(REPO_DIR, manifest_path)
    try:
        with open(mpath) as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        raise BackendInitError(f"integrity manifest unreadable: {mpath}: {e}") from e
    if m.get("verified") is not True:
        raise BackendInitError(f"integrity manifest {manifest_path} does not record a verified model")
    problems, hashed = [], 0
    for e in m["files"]:
        fp = os.path.join(model_dir, e["path"])
        if not os.path.isfile(fp):
            problems.append(f"missing {e['path']}")
            continue
        size = os.path.getsize(fp)
        if size != e["size"]:
            problems.append(f"{e['path']}: size {size} != {e['size']}")
        elif size <= SMALL_FILE_BYTES:
            hashed += 1
            if _file_sha256(fp) != e["sha256"]:
                problems.append(f"{e['path']}: SHA-256 differs from the manifest")
    meta = os.path.join(model_dir, ".cache", "huggingface", "download", "config.json.metadata")
    recorded = None
    if os.path.isfile(meta):
        with open(meta) as f:
            recorded = f.readline().strip()
        if recorded != revision:
            problems.append(f"download metadata records revision {recorded}, config says {revision}")
    if problems:
        raise BackendInitError("model integrity check failed: " + "; ".join(problems[:10]))
    return {"status": "verified: sizes + small-file SHA-256", "manifest": manifest_path,
            "manifest_sha256": _file_sha256(mpath), "files": len(m["files"]),
            "small_files_hashed": hashed, "download_metadata_revision": recorded}


@dataclass(frozen=True)
class Formatted:
    prompt: str             # benchmark prompt (user content)
    text: str               # full rendered chat prompt
    ids: tuple              # its token ids (no extra special tokens added)
    assistant_prefix: str   # part of the assistant turn written by the template, e.g. "<think>\n"


class ChatFormatter:
    """Benchmark prompt -> chat messages -> rendered text -> token ids.

    Messages are [system (only if gen.system_prompt is set), user (the benchmark prompt)].
    Template kwargs are passed explicitly: enable_thinking always, reasoning_effort only when
    thinking is on. The tokenizer is called with add_special_tokens=False because the rendered
    template already contains every special token; letting the tokenizer add a BOS as well is a
    classic source of silent prompt corruption.
    """

    def __init__(self, tokenizer, model_cfg, gen):
        tmpl = getattr(tokenizer, "chat_template", None)
        if not isinstance(tmpl, str):
            raise BackendInitError("tokenizer has no chat template")
        got = sha256_hex(tmpl)
        if got != model_cfg["chat"]["template_sha256"]:
            raise BackendInitError(f"incompatible tokenizer: chat template sha256 {got} != "
                                   f"{model_cfg['chat']['template_sha256']}")
        self.tok, self.header = tokenizer, model_cfg["chat"]["assistant_header"]
        self.template_sha256 = got
        self.kwargs = {"enable_thinking": gen["enable_thinking"]}
        if gen["enable_thinking"]:
            self.kwargs["reasoning_effort"] = gen["reasoning_effort"]
        self.system = gen["system_prompt"]

    def messages(self, prompt):
        msgs = [] if self.system is None else [{"role": "system", "content": self.system}]
        return msgs + [{"role": "user", "content": prompt}]

    def render(self, prompt, tools=None):
        msgs = self.messages(prompt)
        # B5C: an item's native tool list goes to the template's own tools argument. Without
        # tools the call is exactly the B1-B5B one, so those prompts are byte-identical.
        kw = dict(self.kwargs, tools=tools) if tools else self.kwargs
        full = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        base = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kw)
        if not full.startswith(base):
            raise BackendInitError("chat template: the generation prompt is not a pure suffix")
        suffix = full[len(base):]
        if not suffix.startswith(self.header):
            raise BackendInitError(f"chat template: generation prompt {suffix!r} does not start "
                                   f"with the configured assistant header {self.header!r}")
        return full, suffix[len(self.header):]

    def format(self, prompt, tools=None):
        text, prefix = self.render(prompt, tools)
        ids = tuple(self.tok.encode(text, add_special_tokens=False))
        if decode(self.tok, ids) != text:
            raise BackendInitError("tokenizer round trip changed the rendered prompt")
        return Formatted(prompt, text, ids, prefix)


def decode(tok, ids):
    """Verbatim decoding: keep special tokens, no whitespace clean-up."""
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def left_pad(rows, pad_id):
    """Left padding: every prompt ends at the same position, so the next generated token is
    appended at one shared index for all rows. The attention mask hides the padding."""
    width = max(len(r) for r in rows)
    ids = [[pad_id] * (width - len(r)) + list(r) for r in rows]
    mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
    return ids, mask, width


def split_continuation(gen_ids, stop_ids, max_new_tokens):
    """Generated ids of one row -> (content_ids, stop_id, finish_reason, n_output_tokens).

    - first stop token: content is everything before it; the stop token itself counts as an
      output token (the model produced it) but is not part of the text. Anything after it is
      batch padding;
    - no stop token and max_new_tokens produced: "length";
    - no stop token and fewer tokens: generation was halted from outside, which in this backend
      can only be the wall-clock criterion: "timeout" (the caller double-checks the clock).
    """
    stops = set(stop_ids)
    for i, t in enumerate(gen_ids):
        if t in stops:
            return list(gen_ids[:i]), t, "stop", i + 1
    if len(gen_ids) >= max_new_tokens:
        return list(gen_ids[:max_new_tokens]), None, "length", max_new_tokens
    return list(gen_ids), None, "timeout", len(gen_ids)


class HFBackend(Backend):
    kind = "hf"
    requires_slurm = True

    def __init__(self, model_cfg, gen_cfg, context, runtime=None):
        super().__init__(model_cfg, gen_cfg, context)
        spec = validate_model_cfg(model_cfg)
        validate_gen_cfg(gen_cfg, spec, context.get("batch_size", 1))
        self.spec = spec
        self.path = resolve_path(spec["path"])
        info = {"backend_version": HF_BACKEND_VERSION, "model_path": self.path}
        if spec["env_lock"] is not None:
            from ..envcheck import check
            lock = spec["env_lock"] if os.path.isabs(spec["env_lock"]) else os.path.join(REPO_DIR, spec["env_lock"])
            env = check(lock)
            if not env["ok"]:
                raise BackendInitError("environment drift against " + spec["env_lock"] + ": "
                                       + "; ".join(env["problems"]))
            info["env"] = env
        info["integrity"] = verify_integrity(self.path, spec["integrity_manifest"], spec["revision"])
        if runtime is None:
            from .hf_torch import TorchRuntime
            runtime = TorchRuntime()
        self.rt = runtime
        info["runtime"] = self.rt.environment(spec)

        self.tok = self.rt.load_tokenizer(self.path)
        wrong = {t: [want, self.tok.convert_tokens_to_ids(t)] for t, want in spec["special_tokens"].items()
                 if self.tok.convert_tokens_to_ids(t) != want}
        if wrong:
            raise BackendInitError(f"incompatible tokenizer: special token ids {wrong} ([expected, got])")
        self.stop_ids = [spec["special_tokens"][t] for t in spec["stop_tokens"]]
        self.pad_id = spec["special_tokens"][spec["pad_token"]]
        self.fmt = ChatFormatter(self.tok, spec, gen_cfg)
        self.max_new = gen_cfg["max_new_tokens"]
        budget = spec["max_context_tokens"] - self.max_new

        # Pre-flight every planned prompt before spending time and GPU memory on the model.
        self._formatted, too_long = {}, []
        self._tool_items = {i["item_id"] for i in context.get("shard_items", context.get("items", []))
                            if i.get("tools")}
        for item in context.get("shard_items", context.get("items", [])):
            f = self.fmt.format(item["prompt"], item.get("tools"))
            self._formatted[item["item_id"]] = f
            if len(f.ids) > budget:
                too_long.append(f"{item['item_id']} ({len(f.ids)} tokens)")
        if too_long:
            raise BackendInitError(f"{len(too_long)} prompts exceed the prompt budget of {budget} "
                                   f"tokens (max_context_tokens - max_new_tokens): {too_long[:5]}")
        lens = sorted(len(f.ids) for f in self._formatted.values())
        prefixes = sorted({f.assistant_prefix for f in self._formatted.values()})
        self.settings = generation_settings(gen_cfg, self.stop_ids, self.pad_id)

        self.model, load = self.rt.load_model(self.path, spec)
        if load["vocab_size"] < len(self.tok):
            raise BackendInitError(f"incompatible tokenizer: {len(self.tok)} tokens > model vocab "
                                   f"{load['vocab_size']}")
        if spec["max_context_tokens"] > load["max_position_embeddings"]:
            raise BackendInitError("max_context_tokens exceeds the model's max_position_embeddings")
        info.update(
            load=load,
            tokenizer={"class": type(self.tok).__name__, "len": len(self.tok),
                       "chat_template_sha256": self.fmt.template_sha256,
                       "stop_token_ids": self.stop_ids, "pad_token_id": self.pad_id},
            formatting={"template_kwargs": self.fmt.kwargs, "system_prompt": gen_cfg["system_prompt"],
                        "assistant_prefixes": prefixes, "preflight_prompts": len(lens),
                        "prompt_tokens": {"min": lens[0], "max": lens[-1],
                                          "mean": round(sum(lens) / len(lens), 1)} if lens else None},
            generation_settings=self.settings)
        self._info = info
        self._stats = {"batches": 0, "error_batches": 0, "oom_batches": 0, "generate_wall_s": 0.0,
                       "prompt_tokens": 0, "output_tokens": 0, "peak_allocated_bytes": None,
                       "peak_reserved_bytes": None, "finish_reasons": {}}

    # ------------------------------------------------------------------ provenance
    def hardware(self):
        return self.rt.hardware()

    def describe(self):
        return self._info

    def stats(self):
        return dict(self._stats, generate_wall_s=round(self._stats["generate_wall_s"], 3))

    # ------------------------------------------------------------------ generation
    def _formatted_for(self, req):
        f = self._formatted.get(req.item_id)
        if f is not None and f.prompt == req.prompt:
            return f
        if req.item_id in self._tool_items:      # never re-render a tool item without its tools
            raise BackendFatalError(f"{req.item_id}: tool item was not pre-formatted")
        return self.fmt.format(req.prompt)

    def _error(self, req, f, code, msg, extra=None):
        meta = {"error_kind": code}
        meta.update(extra or {})
        return Generation(req.item_id, "error", None, n_prompt_tokens=len(f.ids) if f else None,
                          error=f"{code}: {msg}"[:600], meta=meta)

    def generate(self, requests):
        if not requests:
            return []
        if self.gen_cfg["do_sample"] and len(requests) > 1:
            raise ValueError("sampling batches must have exactly one request (per-item seeds)")
        fmts = [self._formatted_for(r) for r in requests]
        budget = self.spec["max_context_tokens"] - self.max_new
        results = [None] * len(requests)
        live = []
        for n, (r, f) in enumerate(zip(requests, fmts)):
            if len(f.ids) > budget:
                results[n] = self._error(r, f, "PROMPT_TOO_LONG",
                                         f"{len(f.ids)} prompt tokens > budget {budget}")
            else:
                live.append(n)
        if not live:
            return results
        ids, mask, width = left_pad([fmts[n].ids for n in live], self.pad_id)
        self.rt.reset_peak()
        t0 = time.monotonic()
        try:
            seqs = self.rt.generate(self.model, ids, mask, self.settings, seed=requests[live[0]].seed,
                                    timeout_s=self.gen_cfg["timeout_s"])
        except Exception as e:  # noqa: BLE001 - classified below, never swallowed silently
            kind = self.rt.classify(e)
            msg = f"{type(e).__name__}: {e}"
            self.rt.after_error()
            self._stats["error_batches"] += 1
            if kind == "fatal":
                raise BackendFatalError(f"CUDA_FATAL: {msg}"[:600]) from e
            if kind == "oom":
                self._stats["oom_batches"] += 1
            code = "CUDA_OOM" if kind == "oom" else "GENERATION_ERROR"
            for n in live:
                results[n] = self._error(requests[n], fmts[n], code, msg,
                                         {"batch_rows": len(live), "padded_prompt_len": width})
            return results
        wall = time.monotonic() - t0
        mem = self.rt.memory()
        if not (isinstance(seqs, list) and len(seqs) == len(live)
                and all(list(s[:width]) == row for s, row in zip(seqs, ids))):
            # The returned sequences must begin with exactly the padded prompt we sent; otherwise
            # the continuation boundary is unknown and nothing from this batch can be trusted.
            self._stats["error_batches"] += 1
            for n in live:
                results[n] = self._error(requests[n], fmts[n], "OUTPUT_PROMPT_MISMATCH",
                                         "generated sequences do not start with the sent prompt")
            return results
        self._stats["batches"] += 1
        self._stats["generate_wall_s"] += wall
        batch_meta = {"wall_s": round(wall, 4), "rows": len(live), "padded_prompt_len": width,
                      "generated_steps": max(len(s) - width for s in seqs)}
        if mem:
            batch_meta.update(peak_allocated_bytes=mem["peak_allocated"], peak_reserved_bytes=mem["peak_reserved"])
            for k, v in (("peak_allocated_bytes", mem["peak_allocated"]), ("peak_reserved_bytes", mem["peak_reserved"])):
                self._stats[k] = max(self._stats[k] or 0, v)
        out_tokens = 0
        for n, seq in zip(live, seqs):
            r, f = requests[n], fmts[n]
            gen_ids = list(seq[width:])
            content, stop, reason, n_out = split_continuation(gen_ids, self.stop_ids, self.max_new)
            if reason == "timeout" and wall < self.gen_cfg["timeout_s"]:
                results[n] = self._error(r, f, "UNEXPLAINED_EARLY_STOP",
                                         f"{len(gen_ids)} tokens, no stop token, {wall:.1f}s < timeout")
                continue
            out_tokens += n_out
            self._stats["prompt_tokens"] += len(f.ids)
            self._stats["finish_reasons"][reason] = self._stats["finish_reasons"].get(reason, 0) + 1
            results[n] = Generation(
                r.item_id, reason, f.assistant_prefix + decode(self.tok, content),
                n_prompt_tokens=len(f.ids), n_output_tokens=n_out,
                meta={"assistant_prefix": f.assistant_prefix, "stop_token_id": stop,
                      "output_token_ids": gen_ids[:n_out],
                      "prompt_ids_sha256": sha256_hex(canonical_json(list(f.ids))),
                      "rendered_prompt_sha256": sha256_hex(f.text), "batch": batch_meta})
        self._stats["output_tokens"] += out_tokens
        batch_meta["output_tokens_per_s"] = round(out_tokens / wall, 3) if wall > 0 else None
        return results

    def close(self):
        model, self.model = getattr(self, "model", None), None
        if model is not None:
            self.rt.release(model)
