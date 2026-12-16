# Python environment for running flm_original on Kubeflow (docs/kubeflow.md). Port of
# geo_finetune's containers/Dockerfile, with the same pins as scripts/install_env.sh
# (containers/overrides.txt): torch 2.6 / triton 3.2 / flash-attn 2.7.4.post1.
#
# The image holds only the venv. Jobs run the code from the repo clone on the PVC (PYTHONPATH=repo),
# so code changes need no rebuild. Rebuild only when requirements.txt or overrides.txt change:
#
#   TAG=$(cat requirements.txt containers/overrides.txt | sha256sum | cut -c1-12)
#   docker build -f containers/Dockerfile -t ghcr.io/raresdolga/flm-original:$TAG .
#   docker push ghcr.io/raresdolga/flm-original:$TAG
#
# No CUDA base image: the torch wheels bundle their CUDA runtime. gcc is needed at runtime because
# Triton JIT-compiles a small C launcher (flash-attn rotary).
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git build-essential procps \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/uv \
 && curl -LsSf https://github.com/astral-sh/uv/releases/download/0.11.16/uv-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C /opt/uv --strip-components=1

ENV UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1

WORKDIR /opt/src
COPY requirements.txt ./
COPY containers/overrides.txt ./
# torchvision (pulled in by timm) must match torch: overrides.txt pins both.
# The uv cache is a BuildKit cache mount: it stays on the build machine (not in the image), so a
# rebuild does not download the ~3 GB of torch/CUDA wheels again.
RUN --mount=type=cache,target=/root/.cache/uv \
    /opt/uv/uv python install 3.11.13 \
 && /opt/uv/uv venv /opt/venv --python 3.11.13 \
 && VIRTUAL_ENV=/opt/venv /opt/uv/uv pip install -r requirements.txt --override overrides.txt \
 && VIRTUAL_ENV=/opt/venv /opt/uv/uv pip install "setuptools>=70" \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" \
 && /opt/venv/bin/python -c "import torch, torchvision, timm, lightning, flash_attn, hydra, entmax, datasets, wandb, transformers; print(torch.__version__, torchvision.__version__, flash_attn.__version__)"

# Pods may run as an arbitrary non-root uid: keep the caches it writes to writable.
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/uv:$PATH \
    CC=/usr/bin/gcc \
    CXX=/usr/bin/g++ \
    PYTHONNOUSERSITE=1 \
    HOME=/tmp/home
RUN mkdir -p /tmp/home && chmod 777 /tmp/home
WORKDIR /
