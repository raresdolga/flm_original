#!/bin/bash
# Install flm_original env with the same pins as geo_finetune (glibc 2.17-compatible).
# Submit with: qsub scripts/install_env.sh
#$ -N flm-install
#$ -cwd
#$ -j y
#$ -o logs/install_env.log
#$ -S /bin/bash
#$ -l gpu=true,gpu_type=(h100|a100_80|a100|a40|l40s),tmem=32G,h_rt=1:00:00
set -euo pipefail
cd ~/code/flm_original
export PATH=~/.local/bin:$PATH
# Same cache as geo_finetune, so the flash-attn wheel and torch are reused.
export UV_CACHE_DIR=$HOME/.cache/uv
echo "== host $(hostname)"; nvidia-smi --query-gpu=name,driver_version --format=csv

# geo_finetune pins: torch 2.6 / triton 3.2 / flash-attn 2.7.4.post1, plus caps that keep
# every wheel on manylinux2014 (glibc 2.17), which is what the cluster nodes run.
cat > /tmp/flm_overrides_$$.txt <<'EOF'
torch==2.6.0
triton==3.2.0
numpy==2.2.6
pandas<=2.3.2
pillow<=12.2.0
pyarrow<=20.0.0
wandb==0.23.0
EOF
trap 'rm -f /tmp/flm_overrides_$$.txt' EXIT

uv venv --clear .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt --override /tmp/flm_overrides_$$.txt
uv pip install "setuptools>=70"  # triton 3.2 imports it at runtime
uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

echo "== verify"
python -c "import torch, flash_attn, triton; print(torch.__version__, torch.version.cuda, triton.__version__, flash_attn.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
python -c "import torch; from flash_attn import flash_attn_func; q=torch.randn(1,128,8,64,device='cuda',dtype=torch.bfloat16); print('flash_attn fwd OK', flash_attn_func(q,q,q).shape)"
python -c "import models.dit, algo; print('flm imports OK')"
echo "== INSTALL DONE"
