#!/bin/bash
# GPU-perf study (docs/GPU_PERF.md), step 1: build a SEPARATE kernel venv on a CPU compute node.
# NEVER touches the frozen P3/C4096 env (ultron-gpu-py311) or any code deploy: the new venv is
# $G/env/kern-py311, installed from the SAME frozen lock (hash-checked), plus exactly
#   flash-linear-attention / fla-core 0.5.2 (pure Python + Triton), einops (fla dependency),
#   causal-conv1d 1.7.0 built from the hash-checked PyPI sdist against the venv's torch 2.14.0+cu130.
# nvcc comes from NVIDIA's pip packages (13.0.88, the cu13 line of the lock) installed with --target into a
# build-only directory $G/cudatools; build-time python tools go into $G/buildtools. Neither is in the runtime venv.
# No GPU requested; no model is loaded; nothing from the internet is executed except pip-installed packages.
#
#SBATCH --job-name=gpuperf-kbuild
# Site settings are not hard-coded in this public copy: set SBATCH_ACCOUNT / SBATCH_PARTITION in the
# environment and pass --exclude/--nodelist on the sbatch command line if your cluster needs them.
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=gpuperf-kbuild-%j.out

set -euo pipefail
U=${KD_SCRATCH:?set KD_SCRATCH to your scratch root}/ultron
G=$U/gpuperf
PYB=/cm/shared/spack/opt/spack/linux-ubuntu20.04-x86_64/gcc-13.2.0/python-3.11.12-7vjddo3nn4f52p6foxfishislir5qfiv/bin/python3.11
LOCK=$U/env/ultron-gpu-py311.lock.txt
LOCK_SHA=4d5caaef4c47ffae2bd4e16f8d1152887b3bd96b37edb7c676f534645962b388
SDIST=$G/src/causal_conv1d-1.7.0.tar.gz
SDIST_SHA=3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b
V=$G/env/kern-py311
CT=$G/cudatools
BT=$G/buildtools
W=$G/wheels
R=$G/build-$SLURM_JOB_ID
log() { echo "[$(date -Is)] $*"; }

[ -z "${CUDA_VISIBLE_DEVICES:-}" ] || { log "refusing: this is a CPU job"; exit 2; }
[ "$(sha256sum "$LOCK" | cut -d' ' -f1)" = "$LOCK_SHA" ] || { log "refusing: lock hash"; exit 2; }
[ "$(sha256sum "$SDIST" | cut -d' ' -f1)" = "$SDIST_SHA" ] || { log "refusing: sdist hash"; exit 2; }
# a previous FAILED attempt of this script leaves a writable (never chmod'ed) venv; only that is removed
if [ -e "$V" ]; then [ -w "$V" ] && [ ! -e "$V/.complete" ] && rm -rf "$V" "$CT" "$BT" || { log "refusing: $V exists"; exit 2; }; fi
mkdir -p "$R" "$W"
log "host=$(hostname) job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK"
export PIP_CACHE_DIR=$G/cache/pip PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1

log "network probe"; curl -sS -o /dev/null -w "pypi %{http_code}\n" --max-time 20 https://pypi.org/simple/einops/ || log "no network"

log "venv from frozen lock"
$PYB -m venv "$V"
$V/bin/python -m pip install -q pip==26.2.1
$V/bin/python -m pip install -q --require-virtualenv -r "$LOCK"
$V/bin/python -m pip freeze --all | sort > "$R/freeze-lock-only.txt"

log "nvcc + CUDA headers (build-only, --target $CT)"
CU=$(grep -E '^nvidia-(cublas|cuda-cupti|cuda-nvrtc|cuda-runtime|cufft|curand|cusolver|cusparse|nvjitlink|nvtx)==' "$LOCK" | tr '\n' ' ')
$V/bin/python -m pip install -q --no-deps --target "$CT" nvidia-cuda-nvcc==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-cuda-cccl==13.0.85 $CU
export CUDA_HOME=$CT/nvidia/cu13
[ -e "$CUDA_HOME/lib64" ] || ln -s lib "$CUDA_HOME/lib64"
[ -e "$CUDA_HOME/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version | tee "$R/nvcc-version.txt"

log "build tools (--target $BT)"
$V/bin/python -m pip install -q --no-deps --target "$BT" setuptools==80.9.0 wheel==0.45.1 ninja==1.13.0
export PATH=$BT/bin:$PATH

log "causal-conv1d 1.7.0 wheel from sdist (FORCE_BUILD, no prebuilt download)"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=$SLURM_CPUS_PER_TASK NVCC_THREADS=2
t0=$(date +%s)
PYTHONPATH=$BT $V/bin/python -m pip wheel -v --no-build-isolation --no-deps -w "$W" "$SDIST" > "$R/causal-conv1d-build.log" 2>&1 \
  || { log "causal-conv1d BUILD FAILED (tail follows)"; tail -60 "$R/causal-conv1d-build.log"; exit 4; }
log "causal-conv1d built in $(( $(date +%s) - t0 )) s"
WHL=$(ls "$W"/causal_conv1d-1.7.0-*.whl)
$V/bin/python -m pip install -q --no-deps "$WHL"

log "flash-linear-attention 0.5.2 + fla-core 0.5.2 + einops"
$V/bin/python -m pip install -q --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 einops==0.8.1

$V/bin/python -m pip check | tee "$R/pip-check.txt" || true
$V/bin/python -m pip freeze --all | sort > "$R/freeze-final.txt"
sort "$LOCK" | grep -v '^#' > "$R/lock-sorted.txt"
log "diff final freeze vs frozen lock (expected: only additions)"; diff "$R/lock-sorted.txt" "$R/freeze-final.txt" | tee "$R/freeze-diff.txt" || true
sha256sum "$W"/*.whl | tee "$R/wheel-sha256.txt"
ls -d "$V"/lib/python3.11/site-packages/{causal_conv1d,fla,einops}* 2>/dev/null | sort > "$R/added-dirs.txt"
for d in $(grep -l . $V/lib/python3.11/site-packages/{causal_conv1d,flash_linear_attention,fla_core,einops}-*.dist-info/RECORD 2>/dev/null); do sha256sum "$d"; done | tee "$R/record-sha256.txt"
log "CPU import check (GPU-free; kernels are exercised in the GPU job)"
$V/bin/python -I -c 'import torch, causal_conv1d, causal_conv1d_cuda, fla, einops; print("torch", torch.__version__, torch.version.cuda, "causal_conv1d", causal_conv1d.__version__, "fla", fla.__version__)' 2>&1 | tee "$R/import-check.txt" || true
touch "$V/.complete"
chmod -R a-w "$V"
log "done"
