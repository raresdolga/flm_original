#!/bin/bash
# ---------------------------------------------------------------------------------------
# scripts/train_lm1b_flm.sh (upstream) for Kubeflow, to compare against geo_finetune's
# scripts/train/train_lm1b_flm.sh in the same wandb project (flm). Upstream flags unchanged, except:
#   - data.cache_dir comes from .env (FLM_OUTPUT_ROOT); build it first with scripts/prep_lm1b.sh.
#   - wandb: own name and a short fixed id (<=16 chars, else main.py draws a random one), so a
#     resumed job continues the same run, and the id differs from geo's lm1b_full_flm_1.
#   - Permanent checkpoints every 100k steps (upstream 20k), same as geo, to save disk.
#   - loader.num_workers=2: 4 ranks x 2 workers fit the pod's 12 CPUs.
# On 4 GPUs: 4 x 128 = global batch 512, no accumulation (devices = device_count).
# For GPUS=2 pass loader.batch_size=256 loader.eval_batch_size=256.
#
#   NAME=flm-orig-lm1b scripts/kf_gpu.sh scripts/train_lm1b_flm_kf.sh \
#     hydra.run.dir=/home/jovyan/rdss-volume/flm_original/data/outputs/lm1b/flm_4gpu checkpointing.resume_from_ckpt=true
# ---------------------------------------------------------------------------------------
set -euo pipefail
: "${FLM_OUTPUT_ROOT:?set FLM_OUTPUT_ROOT in .env}"
export WANDB_MODE="${WANDB_MODE:-online}"

python -u -m main \
  loader.global_batch_size=512 \
  loader.batch_size=128 \
  loader.eval_batch_size=128 \
  loader.num_workers=2 \
  data=lm1b-wrap \
  data.cache_dir="$FLM_OUTPUT_ROOT/datasets/lm1b" \
  wandb.project=flm \
  wandb.name=orig_lm1b_flm \
  wandb.id=origflm1 \
  wandb.group=lm1b-flm-compare \
  model=small \
  algo=flm \
  model.length=128 \
  sampling.num_sample_batches=1 \
  'sampling.steps=[1024]' \
  trainer.max_steps=1500000 \
  trainer.precision=bf16 \
  optim.lr=3e-4 \
  trainer.val_check_interval=5000 \
  algo.double_temb=False \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=100000 \
  "$@"
