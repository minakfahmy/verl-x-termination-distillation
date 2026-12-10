"""Host-staged GPU-to-GPU transfers for --placement split2.

Measured on Turing <gpu-node> (job <job-id>, tools/kd_p2p_check.py): the driver reports peer access between the two
A30s (topology NODE), but EVERY direct cuda:0 <-> cuda:1 copy arrives corrupted (all sizes and dtypes, both
directions), while copies staged through host memory are exact. J-S2a jobs <job-id> / <job-id> / <job-id> failed on
exactly that (non-finite gradient; nll_loss target out of range). split2 therefore never copies device to device:

- accelerate's dispatch hooks (layer inputs/outputs, rotary embeddings, forward and backward) go through host RAM;
- trainer.py builds CE targets from a host copy and combines per-device gradient norms on the host
  (clip_grad_norm_host); `to_device` is the staged move for any other caller;
- `self_test` checks the path that will be used before any training step, and refuses if it is not exact;
- `install_device_guards` makes each dispatched block's GPU the current device for its forward: Triton (fla) and
  some CUDA-extension kernels launch on the CURRENT device, and with peer access reported they then read the other
  GPU's memory over the corrupt path (J-S2a <job-id>: staged transfers exact, forward CE already Inf).
"""
from __future__ import annotations

import torch

_INSTALLED = {"on": False}


def _dev(d) -> torch.device:
    return d if isinstance(d, torch.device) else torch.device(f"cuda:{d}" if isinstance(d, int) else d)


def to_device(t: torch.Tensor, device) -> torch.Tensor:
    """t on `device`; a CUDA -> other-CUDA move is staged through host memory (autograd-safe: both hops are
    differentiable copies, so the backward is staged too)."""
    dev = _dev(device)
    if t.is_cuda and dev.type == "cuda" and t.device != dev:
        return t.to("cpu").to(dev)
    return t.to(dev)


def install_staged_transfers() -> None:
    """Patch accelerate's hook transfer function (module-global lookup in accelerate.hooks) once per process."""
    if _INSTALLED["on"]:
        return
    import accelerate.hooks as H
    from accelerate.utils.operations import recursively_apply
    orig = H.send_to_device

    def staged(tensor, device, non_blocking=False, skip_keys=None):
        dev = _dev(device) if device is not None else None
        if dev is not None and dev.type == "cuda":
            tensor = recursively_apply(lambda t: t.to("cpu") if (t.is_cuda and t.device != dev) else t, tensor)
        return orig(tensor, device, non_blocking=False, skip_keys=skip_keys)
    H.send_to_device = staged
    _INSTALLED["on"] = True


def self_test(n: int = 1_000_000) -> dict:
    """Direct vs staged copy between cuda:0 and cuda:1 against the CPU original (and through autograd)."""
    g = torch.Generator().manual_seed(0)
    ref = torch.randint(10, 248_320, (n,), generator=g)
    x0 = ref.to("cuda:0")
    direct = bool(torch.equal(x0.to("cuda:1").cpu(), ref))
    staged = bool(torch.equal(to_device(x0, "cuda:1").cpu(), ref))
    w = torch.randn(n, generator=g, dtype=torch.float32)
    p = w.to("cuda:0").requires_grad_(True)
    (to_device(p, "cuda:1") * 2.0).sum().backward()
    grad_ok = bool(torch.equal(p.grad.cpu(), torch.full((n,), 2.0)))
    return {"direct_exact": direct, "staged_exact": staged, "staged_backward_exact": grad_ok}


def install_device_guards(model) -> int:
    """Forward pre-hook on every dispatched block (hf_device_map keys): make its GPU current. Returns hook count."""
    dm = getattr(model, "hf_device_map", None) or {}
    mods = dict(model.named_modules())
    n = 0
    for name, d in dm.items():
        if isinstance(d, int) and name in mods:
            mods[name].register_forward_pre_hook(lambda m, args, d=d: torch.cuda.set_device(d))
            n += 1
    return n


def current_device_check(model, tokens: int = 512) -> dict:
    """One gated-delta (linear-attention) block on cuda:1, run with cuda:0 current and with cuda:1 current."""
    dm = getattr(model, "hf_device_map", None) or {}
    mods = dict(model.named_modules())
    name = next((k for k, d in dm.items() if d == 1 and hasattr(mods.get(k), "linear_attn")), None)
    if name is None:
        return {"checked": False, "reason": "no linear-attention block on cuda:1"}
    la = mods[name].linear_attn
    g = torch.Generator(device="cuda:1").manual_seed(0)
    x = torch.randn(1, tokens, model.config.get_text_config().hidden_size, device="cuda:1", generator=g,
                    dtype=torch.bfloat16)
    out = {"checked": True, "block": name}
    try:
        with torch.no_grad():
            torch.cuda.set_device(0)
            y0 = la(x)
            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
            torch.cuda.set_device(1)
            y1 = la(x)
            torch.cuda.synchronize(1)
        y0 = y0[0] if isinstance(y0, tuple) else y0
        y1 = y1[0] if isinstance(y1, tuple) else y1
        out.update(equal=bool(torch.equal(y0.cpu(), y1.cpu())), finite_cur0=bool(torch.isfinite(y0).all()),
                   finite_cur1=bool(torch.isfinite(y1).all()))
    except Exception as e:  # noqa: BLE001 - recorded
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        torch.cuda.set_device(0)
    return out


def install_staged_quantization() -> None:
    """bitsandbytes Params4bit._quantize starts with `self.data.contiguous().to(device)`: when the bf16 weight sits on
    the other GPU, that is a direct (corrupt) GPU-to-GPU copy made at LOAD time, before any forward guard exists.
    Stage it through host memory; the quantization itself is unchanged.
    NOT SUFFICIENT on its own (job <job-id>): block-15 packed weights still differ from the one-GPU load, so another
    load / dispatch step also moves quantized parameters GPU-to-GPU. split2 stays unusable on a node with corrupt P2P."""
    if _INSTALLED.get("quant"):
        return
    import bitsandbytes.nn.modules as BM
    orig = BM.Params4bit._quantize

    def _quantize(self, device):
        d = _dev(device)
        if self.data.is_cuda and d.type == "cuda" and self.data.device != d:
            self.data = self.data.to("cpu")
        return orig(self, device)
    BM.Params4bit._quantize = _quantize
    _INSTALLED["quant"] = True


def weight_digest(layer) -> dict:
    """sha256 of every packed NF4 weight and its absmax in one block (host copies), for load-integrity comparison."""
    import hashlib
    out = {}
    for name, m in layer.named_modules():
        w = getattr(m, "weight", None)
        if w is not None and type(w).__name__ == "Params4bit":
            h = hashlib.sha256(w.data.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
            qs = getattr(w, "quant_state", None)
            if qs is not None and getattr(qs, "absmax", None) is not None:
                h.update(qs.absmax.detach().float().cpu().numpy().tobytes())
            out[name] = h.hexdigest()[:16]
    return out


# --- placement "split2h": P2P-free two-GPU load (J-S2c) -------------------------------------------------------------
# J-S2b showed P2P on Turing A30 pairs is intermittent (<gpu-node> exact at 08:55, corrupt at 08:58 on the same GPUs), so
# node selection cannot make the accelerate split load (which moves weights GPU-to-GPU) trustworthy. split2h loads and
# quantizes the whole model on cuda:0 exactly as placement "single" does (the validated reference path), then moves
# every tensor of the cuda:1 half cuda:0 -> host -> cuda:1, and verifies per-module digests before and after.

def split_map(model, first_on_1: int) -> dict:
    """Module name -> GPU: embedding and decoder layers < first_on_1 on 0; later layers, final norm, rotary, LM head
    on 1; anything else outside the decoder on 0. first_on_1=15 reproduces J-S2a/J-S2b's measured map (16 / 52)."""
    names = {id(m): n for n, m in model.named_modules()}
    dec = model.get_decoder()
    dname = names[id(dec)]
    dm, path = {}, dname.split(".") if dname else []
    node, prefix = model, ""
    for part in path:                                   # siblings along the root -> decoder path
        for n, ch in node.named_children():
            if n != part:
                dm[prefix + n] = 1 if n == "lm_head" else 0
        node, prefix = getattr(node, part), prefix + part + "."
    for n, ch in dec.named_children():
        if n == "layers":
            for i in range(len(ch)):
                dm[f"{prefix}layers.{i}"] = 0 if i < first_on_1 else 1
        else:
            dm[prefix + n] = 0 if n == "embed_tokens" else 1
    return dm


def _qs_tensors(qs):
    out = [("code", qs.code), ("absmax", qs.absmax)]
    if getattr(qs, "nested", False):
        out += [("offset", qs.offset), ("state2.absmax", qs.state2.absmax), ("state2.code", qs.state2.code)]
    return out


def module_tensors(module):
    """(name, tensor) for every parameter, buffer and 4-bit quantization-state tensor of a module, LoRA excluded;
    peft's '.base_layer' is dropped from names so digests taken before and after the adapter compare."""
    for n, p in module.named_parameters():
        if "lora_" in n:
            continue
        n = n.replace(".base_layer", "")
        yield n, p.data
        qs = getattr(p, "quant_state", None)
        if qs is not None:
            for k, t in _qs_tensors(qs):
                yield f"{n}#qs.{k}", t
    for n, b in module.named_buffers():
        if "lora_" not in n:
            yield n.replace(".base_layer", ""), b


def module_digests(model, dm: dict) -> dict:
    """sha256 over (name, dtype, shape, bytes) of every tensor of each mapped module, from host copies."""
    import hashlib
    mods = dict(model.named_modules())
    out = {}
    for name in dm:
        h = hashlib.sha256()
        for n, t in sorted(module_tensors(mods[name]), key=lambda x: x[0]):
            c = t.detach().to("cpu").contiguous().reshape(-1)
            h.update(f"{n}|{c.dtype}|{tuple(t.shape)}|".encode())
            h.update(c.view(torch.uint8).numpy())
        out[name] = h.hexdigest()
    return out


def digest_of(digests: dict) -> str:
    """One whole-model fingerprint (comparable across jobs: the load is deterministic)."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def compare_digests(ref: dict, got: dict) -> dict:
    differ = sorted(k for k in ref if got.get(k) != ref[k])
    return {"n": len(ref), "equal": len(ref) - len(differ), "differ": differ[:12], "ok": not differ and set(ref) == set(got)}


def _move(t, dev):
    return t if t.device == dev else t.to("cpu").to(dev)      # never device-to-device


def move_via_host(module, device) -> int:
    """Move every parameter, buffer, quantization state and tensor attribute of `module` to `device` through host
    memory. Params4bit keeps its packed bytes and quant state (bitsandbytes re-quantizes only unquantized params)."""
    dev = _dev(device)
    n = 0
    for sm in module.modules():
        for k, p in list(sm._parameters.items()):
            if p is None or p.device == dev:
                continue
            if type(p).__name__ == "Params4bit":
                owner = getattr(p, "module", None)
                new = p.to("cpu").to(dev)                       # quant_state is moved in place by each .to
                new.module = owner
            else:
                new = torch.nn.Parameter(_move(p.data, dev), requires_grad=p.requires_grad)
            sm._parameters[k] = new
            n += 1
        for k, b in list(sm._buffers.items()):
            if b is not None and b.device != dev:
                sm._buffers[k] = _move(b, dev)
                n += 1
        for k, v in list(vars(sm).items()):
            if k.startswith("_"):
                continue
            if torch.is_tensor(v) and v.is_cuda and v.device != dev:
                sm.__dict__[k] = _move(v, dev)
                n += 1
            elif type(v).__name__ == "QuantState":
                v.to("cpu")
                v.to(dev)
                n += 1
    return n


def misplaced(model, dm: dict) -> list:
    """Tensors of a mapped module that are not on that module's GPU (must be empty)."""
    mods = dict(model.named_modules())
    bad = []
    for name, d in dm.items():
        want = torch.device(f"cuda:{d}")
        for n, t in module_tensors(mods[name]):
            if t.device != want:
                bad.append(f"{name}.{n}@{t.device}")
    return bad[:20]


def place_split2h(model, first_on_1: int = 15) -> dict:
    """The model is entirely on cuda:0. Move the cuda:1 half via host, attach accelerate dispatch hooks (whose
    transfers are host-staged by install_staged_transfers), and verify. Returns the evidence record."""
    import gc
    from accelerate import dispatch_model
    dm = split_map(model, first_on_1)
    mods = dict(model.named_modules())
    ref = module_digests(model, dm)
    moved = sum(move_via_host(mods[name], f"cuda:{d}") for name, d in dm.items() if d == 1)
    gc.collect()
    torch.cuda.empty_cache()
    dispatch_model(model, device_map=dm)
    got = module_digests(model, dm)
    return {"device_map": dm, "first_on_1": first_on_1, "tensors_moved_via_host": moved,
            "reference_digest": digest_of(ref), "placed_digest": digest_of(got),
            "load_integrity": compare_digests(ref, got), "misplaced": misplaced(model, dm)}
