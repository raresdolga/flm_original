#!/bin/bash
# Build lm1b-wrap (L=128) into $FLM_OUTPUT_ROOT/datasets/lm1b, the data.cache_dir that
# scripts/train_lm1b_flm_kf.sh uses. CPU only; run once before training:
#   NAME=flm-orig-prep GPUS=0 CPUS=8 MEM=64Gi scripts/kf_gpu.sh scripts/prep_lm1b.sh
set -euo pipefail
: "${FLM_OUTPUT_ROOT:?set FLM_OUTPUT_ROOT in .env}"
mkdir -p "$FLM_OUTPUT_ROOT/datasets/lm1b"
python -u scripts/prep_lm1b.py "$FLM_OUTPUT_ROOT/datasets/lm1b" "${NUM_PROC:-8}" 128
