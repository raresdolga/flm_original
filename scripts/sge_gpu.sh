#!/bin/bash
# ---------------------------------------------------------------------------------------
# Generic GPU SGE wrapper for any script in scripts/ (copied from geo_finetune).
# Submit from the repo root on vic; needs .venv (qsub scripts/install_env.sh), .env and logs/.
#
# Usage:
#   qsub scripts/sge_gpu.sh scripts/gen_ppl_owt_flm.sh
#   qsub -N owt-flm -l h_rt=8:00:00 scripts/sge_gpu.sh scripts/gen_ppl_owt_flm.sh
#
# Monitoring: qstat / qstat -j <job-ID> / qdel <job-ID>; output in logs/<name>.o<job-ID>.
# ---------------------------------------------------------------------------------------
#$ -S /bin/bash
#$ -N flm-gpu-job
#$ -cwd
#$ -j y
#$ -o logs/
#$ -l h_rt=4:00:00
#$ -l gpu=true
# bf16 + flash-attn need Ampere or newer; these are the accessible types for aihub_ucl.
#$ -l gpu_type=(h100|a100_80|a100|a40|l40s)
#$ -pe gpu 1
#$ -R y
# tmem is HOST RAM per GPU (not VRAM). h_vmem is deliberately absent: it breaks PyTorch GPU jobs.
#$ -l tmem=32G

set -euo pipefail
hostname
date

if [ "$#" -lt 1 ]; then
  echo "usage: qsub $0 <scripts/.../script.sh> [extra args...]" >&2
  exit 2
fi
job_script="$1"
shift
# Resolve against -cwd, not $0: SGE runs a spooled copy of this file.
if [ ! -f "$job_script" ]; then
  echo "No such script: $job_script (submit from the repo root)" >&2
  exit 2
fi

set -a; . ./.env; set +a
source .venv/bin/activate

# flash-attn's rotary kernel JIT-compiles a Triton helper with $CC; the nodes' gcc 4.8.5 is too old.
if [ -x /share/apps/gcc-9.2.0/bin/gcc ]; then
  export CC=/share/apps/gcc-9.2.0/bin/gcc
  export LD_LIBRARY_PATH="/share/apps/gcc-9.2.0/lib64:${LD_LIBRARY_PATH:-}"
fi

# CUDA_VISIBLE_DEVICES is set by the scheduler; do not change it.
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"

echo "Running: $job_script $*"
bash "$job_script" "$@"
date
echo "Done."
