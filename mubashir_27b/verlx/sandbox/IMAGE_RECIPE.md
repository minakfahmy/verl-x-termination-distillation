# VERL-X sandbox image recipe

Status: PREPARED, NOT BUILT by an agent. Every digest below is TO PIN by the person who
builds the image on a machine with network access. Agents never build or pull images.

## Definition file (sandbox/verlx-cpu.def, to be written at build time)

```
Bootstrap: docker
From: python@sha256:TO_PIN            # python:3.12-slim, record the manifest digest

%post
    set -eu
    export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
    pip install --no-deps --require-hashes -r /tmp/requirements.txt
    rm -rf /tmp/requirements.txt /root/.cache
    mkdir -p /work

%files
    requirements.txt /tmp/requirements.txt

%environment
    export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LC_ALL=C.UTF-8

%labels
    verlx.purpose "VERL-X P2 code-area sandbox, CPU only"
```

## requirements.txt (hash-pinned, CPU wheels only)

| package | version | source | status |
|---|---|---|---|
| numpy | 2.x, exact TO PIN | PyPI wheel, manylinux x86_64, cp312 | TO PIN |
| torch | 2.x CPU build, exact TO PIN | download.pytorch.org/whl/cpu | TO PIN |

Each line must carry `--hash=sha256:...` so the build is reproducible offline. No other
packages: the dev items use the standard library plus numpy and CPU torch only
(CONTEXT.md section 9). The in-image interpreter path is `/usr/local/bin/python3`,
which is the ApptainerBackend default `image_python`.

## Build (owner or human teammate, network allowed there, not on Turing login nodes)

```
apptainer build --fakeroot verlx-cpu.sif verlx-cpu.def
sha256sum verlx-cpu.sif > verlx-cpu.sif.sha256
apptainer inspect --labels verlx-cpu.sif
```

Then copy the SIF and the sha256 file to Turing scratch and record both in
`docs/SANDBOX_QUALIFICATION.md`. `sandbox/qualify.py run` stores the digest in the
record; `ApptainerBackend` recomputes it on every qualification check, so a replaced SIF
silently de-qualifies the backend.

## Supply chain notes

- The base image digest, not the tag, is the pin. `python:3.12-slim` moves.
- Verify the torch wheel hash against the index page served over HTTPS before pinning.
- Keep the image CPU only. A CUDA torch wheel adds gigabytes and a driver dependency
  that the sandbox flags cannot isolate.
- Rebuilding the image requires re-running qualification and a new owner approval.
