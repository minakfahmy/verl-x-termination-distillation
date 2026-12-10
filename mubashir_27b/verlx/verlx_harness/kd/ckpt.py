"""Checkpoint access for the layer-streamed teacher: memory-mapped safetensors, per-layer tensor mapping onto
transformers' Qwen4ExpForCausalLM parameter names, validation, and provenance.

Mapping (verified on the real header inventory by CPU job <job-id>; re-derived here from transformers 5.17
conversion_mapping qwen4_exp_text = qwen3_5_moe_text + qwen2_moe + n-gram Concatenate):
    model.language_model.<rest>                        -> model.<rest>               (direct, BF16)
    ...layers.L.mlp.experts.E.{gate,up}_proj.weight    -> model.layers.L.mlp.experts.gate_up_proj[E]
                                                          = cat(gate, up) along rows (gate first; forward
                                                          does .chunk(2, -1) -> gate, up)
    ...layers.L.mlp.experts.E.down_proj.weight         -> model.layers.L.mlp.experts.down_proj[E]
    each FP8 expert weight has a sibling .weight_scale_inv (128 x 128 blocks) -> dequantised to BF16
    ...layers.1.ple.ple_embedding.ngram_embedding.shard_K.weight (+ one .weight_scale)
                                                       -> kept OUT of the model: a CPU ShardedFP8Rows lookup
    lm_head.weight                                     -> lm_head.weight
    model.visual.*, mtp.*                              -> ignored (text scoring only)

Every failure is explicit: a missing file, a truncated shard, a missing tensor, a shape or dtype mismatch, an
unexpected tensor, or a non-finite dequantised weight raises CheckpointError naming the tensor and file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch

from . import fp8 as F8

TEXT_PREFIX = "model.language_model."
IGNORED = (re.compile(r"^model\.visual\."), re.compile(r"^mtp\."))
EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
NGRAM_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")

ST_DTYPES = {"F8_E4M3": (torch.uint8, F8.FP8), "BF16": (torch.int16, torch.bfloat16), "F16": (torch.int16, torch.float16),
             "F32": (torch.int32, torch.float32), "I64": (torch.int64, torch.int64), "I32": (torch.int32, torch.int32),
             "U8": (torch.uint8, torch.uint8), "BOOL": (torch.uint8, torch.bool)}
NP_OF = {torch.uint8: np.uint8, torch.int16: np.int16, torch.int32: np.int32, torch.int64: np.int64}


class CheckpointError(RuntimeError):
    pass


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def git_blob_sha1(path) -> str:
    """The id HF reports (blobId) for a non-LFS file: sha1(b"blob <size>\\0" + content)."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class SafetensorsFile:
    """Header-parsed, memory-mapped safetensors file. Tensors are zero-copy views of a copy-on-write mmap, so
    reading a layer touches only that layer's pages (served from the page cache on repeat passes)."""

    def __init__(self, path, retries: int = 3, backoff: float = 2.0):
        self.path = Path(path)
        last = None
        for attempt in range(retries):
            try:
                self._open()
                return
            except CheckpointError:
                raise
            except OSError as e:                         # transient storage errors (Ceph hiccups): retry
                last = e
                time.sleep(backoff * (attempt + 1))
        raise CheckpointError(f"storage failure opening {self.path}: {last}")

    def _open(self):
        if not self.path.is_file():
            raise CheckpointError(f"missing shard file {self.path}")
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                raise CheckpointError(f"truncated shard (no header) {self.path}")
            (n,) = struct.unpack("<Q", head)
            if n > size - 8 or n > 1 << 30:
                raise CheckpointError(f"corrupt header length {n} in {self.path}")
            try:
                self.header = json.loads(f.read(n))
            except ValueError as e:
                raise CheckpointError(f"corrupt header json in {self.path}: {e}") from None
        self.meta = self.header.pop("__metadata__", None)
        self.base = 8 + n
        end = max((v["data_offsets"][1] for v in self.header.values()), default=0)
        if self.base + end > size:
            raise CheckpointError(f"truncated shard {self.path}: data ends at {self.base + end}, file is {size} bytes")
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="c") if size > self.base else None

    def keys(self):
        return list(self.header)

    def willneed(self, names) -> int:
        """Ask the kernel to read these tensors' byte ranges ahead (POSIX_FADV_WILLNEED: asynchronous, no CPU
        copy), so the next layer streams from Ceph while the current one computes. No-op where unsupported.
        Returns the number of bytes advised."""
        adv = getattr(os, "posix_fadvise", None)
        if adv is None:
            return 0
        n = 0
        fd = os.open(self.path, os.O_RDONLY)
        try:
            for name in names:
                if name in self.header:
                    a, b = self.header[name]["data_offsets"]
                    adv(fd, self.base + a, b - a, os.POSIX_FADV_WILLNEED)
                    n += b - a
        finally:
            os.close(fd)
        return n

    def info(self, name):
        e = self.header[name]
        return e["dtype"], tuple(e["shape"])

    def get(self, name) -> torch.Tensor:
        if name not in self.header:
            raise CheckpointError(f"tensor {name} not in {self.path.name}")
        e = self.header[name]
        if e["dtype"] not in ST_DTYPES:
            raise CheckpointError(f"unsupported dtype {e['dtype']} for {name}")
        store, dt = ST_DTYPES[e["dtype"]]
        a, b = e["data_offsets"]
        shape = tuple(e["shape"])
        raw = self.mm[self.base + a:self.base + b]
        t = torch.from_numpy(raw.view(NP_OF[store]))
        t = t.view(dt) if dt != store else t
        want = int(np.prod(shape)) if shape else 1
        if t.numel() != want:
            raise CheckpointError(f"byte size mismatch for {name}: {t.numel()} elements, shape {shape}")
        return t.reshape(shape)


class CheckpointIndex:
    """model.safetensors.index.json (or a single model.safetensors) plus lazily opened shard files."""

    def __init__(self, root):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        if idx.is_file():
            self.weight_map = json.loads(idx.read_text())["weight_map"]
        elif (self.root / "model.safetensors").is_file():
            self.weight_map = {k: "model.safetensors" for k in SafetensorsFile(self.root / "model.safetensors").keys()}
        else:
            raise CheckpointError(f"no safetensors index or file under {self.root}")
        self._files = {}

    def file(self, fname) -> SafetensorsFile:
        if fname not in self._files:
            self._files[fname] = SafetensorsFile(self.root / fname)
        return self._files[fname]

    def has(self, name) -> bool:
        return name in self.weight_map

    def get(self, name) -> torch.Tensor:
        if name not in self.weight_map:
            raise CheckpointError(f"missing tensor {name} (not in the index)")
        return self.file(self.weight_map[name]).get(name)

    def info(self, name):
        return self.file(self.weight_map[name]).info(name)

    def prefetch_layer(self, i: int) -> int:
        by_file = {}
        for n in self.names_for_layer(i):
            by_file.setdefault(self.weight_map[n], []).append(n)
        return sum(self.file(f).willneed(ns) for f, ns in by_file.items())

    def names_for_layer(self, i: int) -> list:
        p = f"{TEXT_PREFIX}layers.{i}."
        return [n for n in self.weight_map if n.startswith(p)]


def _maybe_dequant(ck: CheckpointIndex, name: str, out_dtype, device="cpu") -> torch.Tensor:
    """Read one tensor; FP8 weights are moved to `device` first and dequantised there (on the GPU this sends
    1 byte per weight over PCIe instead of 2)."""
    w = ck.get(name).to(device)
    if w.dtype == F8.FP8:
        sname = name[: -len(".weight")] + ".weight_scale_inv"
        if not ck.has(sname):
            raise CheckpointError(f"FP8 tensor {name} has no {sname}")
        return F8.dequant_block(w, ck.get(sname).to(device), out_dtype=out_dtype)
    return w.to(out_dtype) if w.is_floating_point() else w.clone()


def layer_state(ck: CheckpointIndex, i: int, model_layer: torch.nn.Module, num_experts: int,
                out_dtype=torch.bfloat16, check_finite: bool = True, device="cpu") -> tuple:
    """(state_dict for model.layers[i] with BF16 dequantised weights, ShardedFP8Rows or None).

    Validates: every model parameter/buffer of the layer has a source, shapes match, no unexpected tensors,
    all experts present, dequantised weights finite."""
    pref = f"{TEXT_PREFIX}layers.{i}."
    names = ck.names_for_layer(i)
    if not names:
        raise CheckpointError(f"no tensors for decoder layer {i}")
    want = {k: v for k, v in list(model_layer.named_parameters()) + list(model_layer.named_buffers())}
    sd, used = {}, set()
    experts = {"gate": {}, "up": {}, "down": {}}
    ngram, ngram_scale = {}, None
    for n in names:
        if n.endswith(".weight_scale_inv"):
            continue
        m = EXPERT_RE.match(n)
        if m:
            experts[m.group(3)][int(m.group(2))] = n
            continue
        m = NGRAM_RE.match(n)
        if m:
            ngram[int(m.group(2))] = n
            continue
        if n.endswith("ngram_embedding.weight_scale"):
            ngram_scale = n
            continue
        local = n[len(pref):]
        if local not in want:
            raise CheckpointError(f"unexpected checkpoint tensor {n} (no model parameter layers.{i}.{local})")
        t = _maybe_dequant(ck, n, out_dtype if want[local].is_floating_point() else want[local].dtype, device)
        if tuple(t.shape) != tuple(want[local].shape):
            raise CheckpointError(f"shape mismatch {n}: checkpoint {tuple(t.shape)} vs model {tuple(want[local].shape)}")
        sd[local] = t
        used.add(local)
    if any(experts.values()):
        for kind in experts:
            missing = sorted(set(range(num_experts)) - set(experts[kind]))
            if missing:
                raise CheckpointError(f"layer {i}: {kind}_proj missing for experts {missing[:8]}"
                                      f"{'...' if len(missing) > 8 else ''}")
        # Fill preallocated stacks expert by expert: a list of per-expert tensors plus torch.stack would hold the
        # layer's expert weights twice at the peak (review c2ec4a3d M7).
        gshape = want["mlp.experts.gate_up_proj"].shape
        dshape = want["mlp.experts.down_proj"].shape
        dev = device if device != "meta" else "meta"
        gu = torch.empty(tuple(gshape), dtype=out_dtype, device=dev)
        dn = torch.empty(tuple(dshape), dtype=out_dtype, device=dev)
        half = gshape[1] // 2
        for e in range(num_experts):
            g = _maybe_dequant(ck, experts["gate"][e], out_dtype, device)
            u = _maybe_dequant(ck, experts["up"][e], out_dtype, device)
            d = _maybe_dequant(ck, experts["down"][e], out_dtype, device)
            if tuple(g.shape) != (half, gshape[2]) or tuple(u.shape) != (half, gshape[2]) or tuple(d.shape) != tuple(dshape[1:]):
                raise CheckpointError(f"layer {i} expert {e}: shapes gate {tuple(g.shape)} up {tuple(u.shape)} "
                                      f"down {tuple(d.shape)} do not fit fused {tuple(gshape)} / {tuple(dshape)}")
            if dev != "meta":
                gu[e, :half].copy_(g)
                gu[e, half:].copy_(u)
                dn[e].copy_(d)
            del g, u, d
        sd["mlp.experts.gate_up_proj"] = gu
        sd["mlp.experts.down_proj"] = dn
        used |= {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
        for k in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
            if tuple(sd[k].shape) != tuple(want[k].shape):
                raise CheckpointError(f"fused {k} shape {tuple(sd[k].shape)} vs model {tuple(want[k].shape)}")
    rows = None
    if ngram:
        if ngram_scale is None:
            raise CheckpointError(f"layer {i}: n-gram shards without weight_scale")
        k = sorted(ngram)
        if k != list(range(len(k))):
            raise CheckpointError(f"layer {i}: n-gram shards not contiguous: missing {sorted(set(range(max(k) + 1)) - set(k))[:8]}")
        rows = F8.ShardedFP8Rows([ck.get(ngram[s]) for s in k], ck.get(ngram_scale))
        emb = "ple.ple_embedding.ngram_embedding.weight"
        if emb in want and (rows.rows, rows.dim) != tuple(want[emb].shape):
            raise CheckpointError(f"n-gram table {(rows.rows, rows.dim)} vs model {tuple(want[emb].shape)}")
        used.add(emb)
    missing = sorted(set(want) - used)
    if missing:
        raise CheckpointError(f"layer {i}: model tensors with no checkpoint source: {missing[:8]}")
    if check_finite:
        for k, v in sd.items():
            if v.is_floating_point() and not torch.isfinite(v).all():
                raise CheckpointError(f"layer {i}: non-finite values in {k} after dequantisation")
    return sd, rows


def resident_state(ck: CheckpointIndex, model, out_dtype=torch.bfloat16, device="cpu") -> dict:
    """Non-layer text weights (embed_tokens, hyper_connection_mixer, any final norm, lm_head)."""
    want = {k: v for k, v in list(model.named_parameters()) + list(model.named_buffers())
            if not k.startswith("model.layers.")}
    sd = {}
    for k, v in want.items():
        if k.endswith("inv_freq") or k.endswith("original_inv_freq"):
            continue                                   # computed by the rotary module, never stored
        src = k if k.startswith("lm_head.") else TEXT_PREFIX + k[len("model."):]
        t = _maybe_dequant(ck, src, out_dtype if v.is_floating_point() else v.dtype, device)
        if tuple(t.shape) != tuple(v.shape):
            raise CheckpointError(f"shape mismatch {src}: {tuple(t.shape)} vs {tuple(v.shape)}")
        sd[k] = t
    return sd


def unexpected_text_tensors(ck: CheckpointIndex, model) -> list:
    """Checkpoint text tensors that no mapping rule consumes (should be empty)."""
    layer_names = {k for k, _ in list(model.named_parameters()) + list(model.named_buffers())}
    out = []
    for n in ck.weight_map:
        if any(r.match(n) for r in IGNORED) or n.endswith("weight_scale_inv") or LAYER_RE.match(n):
            continue
        k = n if n.startswith("lm_head.") else "model." + n[len(TEXT_PREFIX):] if n.startswith(TEXT_PREFIX) else None
        if k is None or k not in layer_names:
            out.append(n)
    return out


# ---- provenance -----------------------------------------------------------------------------------------
PINS = Path(__file__).with_name("pins") / "qwen38_pins.json"
TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "chat_template.jinja")


def load_pins(path=PINS) -> dict:
    return json.loads(Path(path).read_text())


def verify_files(root, pin: dict, names=None, full_hash: bool = False) -> dict:
    """Size check for every pinned file present; hash check for small files always and for shards when
    full_hash (the post-download qualification step; ~185 GB of reads). Returns a report; raises on mismatch."""
    root = Path(root)
    rep = {"checked": [], "missing": [], "hashed": []}
    for name, e in sorted(pin["files"].items()):
        if names is not None and name not in names:
            continue
        p = root / name
        if not p.is_file():
            rep["missing"].append(name)
            continue
        if e.get("size") is not None and p.stat().st_size != e["size"]:
            raise CheckpointError(f"{name}: size {p.stat().st_size} != pinned {e['size']}")
        small = (e.get("size") or 0) < (64 << 20)
        if "sha256" in e and (small or full_hash):
            if sha256_file(p) != e["sha256"]:
                raise CheckpointError(f"{name}: sha256 mismatch against pin")
            rep["hashed"].append(name)
        elif "git_blob_sha1" in e and small:
            if git_blob_sha1(p) != e["git_blob_sha1"]:
                raise CheckpointError(f"{name}: git blob id mismatch against pin")
            rep["hashed"].append(name)
        rep["checked"].append(name)
    return rep


def provenance(root, pin: dict | None = None, student_root=None) -> dict:
    """What every score file records: repo, pinned revision, config/index/tokenizer hashes, and whether the
    tokenizer files are byte-identical to the student's (the precondition for 1:1 position alignment)."""
    root = Path(root)
    rec = {"root": str(root), "repo_id": (pin or {}).get("repo_id"), "revision": (pin or {}).get("revision")}
    rev_file = root / "REVISION"
    if rev_file.is_file():
        rec["revision_on_disk"] = rev_file.read_text().strip()
        if pin and rec["revision_on_disk"] != pin["revision"]:
            raise CheckpointError(f"on-disk revision {rec['revision_on_disk']} != pinned {pin['revision']}")
    for f in ("config.json", "model.safetensors.index.json") + TOKENIZER_FILES:
        if (root / f).is_file():
            rec[f"sha256:{f}"] = sha256_file(root / f)
    if student_root is not None:
        sr = Path(student_root)
        same = {f: (root / f).is_file() and (sr / f).is_file() and sha256_file(root / f) == sha256_file(sr / f)
                for f in TOKENIZER_FILES}
        rec["tokenizer_identical_to_student"] = all(same.values())
        rec["tokenizer_file_match"] = same
    return rec


# ---- header-only index (dry runs against the real inventory, no weights) ---------------------------------
INVENTORY = Path(__file__).with_name("pins") / "flashnext_fp8_inventory.json.gz"
INV_DTYPES = {"F8_E4M3": F8.FP8, "BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "F16": torch.float16}


class InventoryIndex(CheckpointIndex):
    """CheckpointIndex over a {name: [dtype, shape]} header inventory. get() returns META tensors of the right
    dtype and shape, so layer_state / resident_state run their full mapping and shape validation on the real
    checkpoint's names without any weights (check_finite must be False)."""

    def __init__(self, inventory=INVENTORY):
        import gzip
        p = Path(inventory)
        raw = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
        self.inv = json.loads(raw)
        self.weight_map = {k: "inventory" for k in self.inv}
        self.root = p.parent
        self._files = {}

    def get(self, name):
        if name not in self.inv:
            raise CheckpointError(f"missing tensor {name} (not in the inventory)")
        dt, shape = self.inv[name]
        return torch.empty(tuple(shape), dtype=INV_DTYPES[dt], device="meta")

    def info(self, name):
        dt, shape = self.inv[name]
        return dt, tuple(shape)
