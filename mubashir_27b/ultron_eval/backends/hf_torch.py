"""The only ULTRON module that imports torch / transformers / bitsandbytes.

It implements the runtime interface used by backends/hf.py:
  environment(spec) -> dict        library versions; refuses an unusable device
  load_tokenizer(path)             local files only, no remote code
  load_model(path, spec) -> (model, info)
  generate(model, ids, mask, settings, seed, timeout_s) -> list[list[int]]  (prompt + continuation)
  memory() / reset_peak()          CUDA allocator statistics (None on CPU)
  classify(exc) -> "oom" | "fatal" | "error";  after_error();  hardware();  release(model)
Everything that interprets results lives in hf.py, where it is unit-tested without torch.
"""
import gc
import itertools
import subprocess
import time

import torch
import transformers
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                          MaxTimeCriteria, StoppingCriteriaList)

from . import BackendInitError

# Errors after which the CUDA context cannot be trusted; the run must stop, not retry.
FATAL_MARKERS = ("CUDA error", "device-side assert", "CUBLAS_STATUS", "cuDNN error",
                 "illegal memory access", "unspecified launch failure")


class TorchRuntime:
    def __init__(self):
        self.device, self.cuda = None, False

    def environment(self, spec):
        self.device = torch.device(spec["device"])
        self.cuda = self.device.type == "cuda"
        info = {"torch": torch.__version__, "transformers": transformers.__version__,
                "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
        if self.cuda:
            if not torch.cuda.is_available():
                raise BackendInitError("CUDA unavailable (is this a GPU allocation? "
                                       "check --gres and CUDA_VISIBLE_DEVICES)")
            if self.device.index >= torch.cuda.device_count():
                raise BackendInitError(f"{spec['device']} requested but only "
                                       f"{torch.cuda.device_count()} visible GPU(s)")
            torch.cuda.set_device(self.device)
        if spec["quantization"]["method"] == "bitsandbytes-nf4":
            try:
                import bitsandbytes
            except Exception as e:  # noqa: BLE001 - any import failure means unusable
                raise BackendInitError(f"bitsandbytes unusable: {type(e).__name__}: {e}") from e
            info["bitsandbytes"] = bitsandbytes.__version__
        try:   # pure-torch fallback vs fused kernels for Gated DeltaNet layers (speed, numerics)
            from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
            info["linear_attention_fast_path"] = bool(getattr(mq, "is_fast_path_available", False))
        except ImportError:
            info["linear_attention_fast_path"] = None
        return info

    def load_tokenizer(self, path):
        return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)

    def load_model(self, path, spec):
        q = spec["quantization"]
        kw = {"local_files_only": True, "trust_remote_code": False,
              "attn_implementation": spec["attn_implementation"],
              # one explicit device: accelerate's "auto" would silently offload layers to CPU RAM
              # when the GPU is short of memory (orders of magnitude slower, different numerics)
              "device_map": {"": str(self.device)}}
        if q["method"] == "bitsandbytes-nf4":
            from transformers import BitsAndBytesConfig
            compute = getattr(torch, q["compute_dtype"])
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=q["double_quant"], bnb_4bit_compute_dtype=compute,
                bnb_4bit_quant_storage=getattr(torch, q["quant_storage"]))
            kw["dtype"] = compute
        else:
            kw["dtype"] = getattr(torch, q["dtype"])
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.monotonic()
        try:
            AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(path, **kw)
        except torch.OutOfMemoryError as e:
            raise BackendInitError(f"CUDA_OOM while loading the model: {e}") from e
        except Exception as e:  # noqa: BLE001 - reported as a load failure with its cause
            raise BackendInitError(f"model load failed: {type(e).__name__}: {e}"[:1000]) from e
        model.eval()
        if self.cuda:
            torch.cuda.synchronize(self.device)
        load_s = time.monotonic() - t0
        arch = type(model).__name__
        if arch != spec["architecture"]:
            raise BackendInitError(f"loaded {arch}, config expects {spec['architecture']}")
        devices = sorted({str(t.device) for t in itertools.chain(model.parameters(), model.buffers())})
        if devices != [str(self.device)]:
            raise BackendInitError(f"model tensors on {devices}; everything must be on {self.device}")
        n4 = sum(1 for m in model.modules() if type(m).__name__ == "Linear4bit")
        if q["method"] == "bitsandbytes-nf4" and n4 == 0:
            raise BackendInitError("4-bit quantization was requested but no Linear4bit module exists")
        cfg = model.config
        info = {"seconds": round(load_s, 2), "architecture": arch, "devices": devices,
                "dtype": str(model.dtype), "attn_implementation": getattr(cfg, "_attn_implementation", None),
                "linear4bit_modules": n4, "memory_footprint_bytes": model.get_memory_footprint(),
                "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_position_embeddings,
                "quantization_config": (cfg.quantization_config.to_dict()
                                        if getattr(cfg, "quantization_config", None) is not None else None)}
        if self.cuda:
            m = self.memory()
            info.update(allocated_after_load_bytes=m["allocated"], reserved_after_load_bytes=m["reserved"],
                        peak_allocated_during_load_bytes=m["peak_allocated"])
        return model, info

    def generate(self, model, input_ids, attention_mask, settings, seed, timeout_s):
        ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        mask = torch.tensor(attention_mask, dtype=torch.long, device=self.device)
        # Replace (not merge with) the checkpoint's generation defaults.
        model.generation_config = GenerationConfig(**settings)
        torch.manual_seed(seed)            # seeds CPU and all CUDA devices
        stop = StoppingCriteriaList([MaxTimeCriteria(max_time=float(timeout_s))])
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=mask, stopping_criteria=stop)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return out.tolist()

    def memory(self):
        if not self.cuda:
            return None
        d = self.device
        return {"allocated": torch.cuda.memory_allocated(d), "reserved": torch.cuda.memory_reserved(d),
                "peak_allocated": torch.cuda.max_memory_allocated(d),
                "peak_reserved": torch.cuda.max_memory_reserved(d),
                "total": torch.cuda.get_device_properties(d).total_memory}

    def reset_peak(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def classify(self, exc):
        if isinstance(exc, torch.OutOfMemoryError):
            return "oom"
        if any(m in str(exc) for m in FATAL_MARKERS):
            return "fatal"
        return "error"

    def after_error(self):
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()

    def hardware(self):
        """Model-level identity only (no UUID/host): sessions on two identical GPUs must compare
        equal, because the MIXED HARDWARE caveat is about kernel numerics, not serial numbers."""
        hw = {"device": str(self.device), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version()}
        if self.cuda:
            p = torch.cuda.get_device_properties(self.device)
            hw.update(gpu_name=p.name, compute_capability=f"{p.major}.{p.minor}",
                      gpu_total_memory_bytes=p.total_memory, multiprocessors=p.multi_processor_count)
            try:
                hw["driver"] = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i",
                     str(self.device.index)], capture_output=True, text=True, timeout=10,
                    check=True).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                hw["driver"] = None
        return hw

    def release(self, model):
        del model
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
