# J-C0 CPU-only shim: the kern venv's fla kernels are CUDA-only (jobs <job-id>, <job-id>: "Expected x.is_cuda()").
# Hiding it makes transformers take its torch path, as on the Mac reference. Never on PYTHONPATH for GPU jobs.
raise ImportError("fla hidden by the J-C0 CPU shim (slurm/cpu_shim)")
