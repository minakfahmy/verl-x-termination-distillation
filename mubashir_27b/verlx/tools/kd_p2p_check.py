"""Two-GPU copy integrity check for --placement split2 (J-S2a <job-id> / <job-id>: CE targets copied cuda:0 -> cuda:1
arrived out of range in nll_loss). Copies known tensors between the GPUs by the paths split2 uses (direct .to,
non-contiguous slices, bf16 activations) and by a host-staged path, and compares each with the CPU original.

    python tools/kd_p2p_check.py --out p2p.json          exit 0 iff every direct copy is exact
"""
import argparse
import json
import subprocess

import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import socket
    rep = {"host": socket.gethostname(), "cuda_runtime": torch.version.cuda, "torch": torch.__version__, "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           "peer_0_to_1": torch.cuda.can_device_access_peer(0, 1), "peer_1_to_0": torch.cuda.can_device_access_peer(1, 0)}
    import os
    import platform
    rep["env"] = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_GPUS",
                                                 "CUDA_VISIBLE_DEVICES", "NCCL_P2P_DISABLE", "CUDA_DEVICE_ORDER")}
    rep["kernel"] = platform.release()
    try:
        rep["kernel_cmdline"] = open("/proc/cmdline").read().strip()          # iommu / ACS-related boot options
    except OSError as e:
        rep["kernel_cmdline"] = f"unavailable: {e}"
    try:
        rep["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,serial,vbios_version",
                                      "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        rep["nvidia_smi_header"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                                                  timeout=30).stdout.splitlines()[:4]   # driver + CUDA version line
    except Exception as e:  # noqa: BLE001
        rep["gpus"] = f"unavailable: {e}"
    try:
        rep["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=30).stdout.split()
        rep["topo"] = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        rep["topo"] = f"unavailable: {e}"
    g = torch.Generator().manual_seed(0)
    cases = []
    for n in (1_000, 1_000_000, 50_000_000):
        for dt in (torch.int64, torch.bfloat16, torch.float32):
            ref = (torch.randint(10, 248_320, (n,), generator=g) if dt == torch.int64
                   else torch.randn(n, generator=g).to(dt))
            x0 = ref.to("cuda:0")
            for path, f in (("direct", lambda t: t.to("cuda:1")),
                            ("slice", lambda t: t[n // 10: n - n // 10: 1].to("cuda:1")),
                            ("staged_cpu", lambda t: t.cpu().to("cuda:1")),
                            ("back_1_to_0", lambda t: t.to("cuda:1").to("cuda:0"))):
                y = f(x0)
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)
                want = ref[n // 10: n - n // 10] if path == "slice" else ref
                got = y.cpu()
                bad = int((got != want).sum()) if dt == torch.int64 else int((~torch.eq(got, want)).sum())
                cases.append({"n": n, "dtype": str(dt), "path": path, "mismatches": bad, "numel": want.numel()})
    rep["cases"] = cases
    rep["direct_exact"] = all(c["mismatches"] == 0 for c in cases if c["path"] != "staged_cpu")
    rep["staged_exact"] = all(c["mismatches"] == 0 for c in cases if c["path"] == "staged_cpu")
    open(a.out, "w").write(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("host", "env", "gpus", "driver", "devices", "peer_0_to_1", "peer_1_to_0", "direct_exact", "staged_exact")}))
    print(rep["topo"])
    for c in cases:
        if c["mismatches"]:
            print("MISMATCH", c)
    return 0 if rep["direct_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
