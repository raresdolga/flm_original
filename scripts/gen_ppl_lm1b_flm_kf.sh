#!/bin/bash
# ---------------------------------------------------------------------------------------
# scripts/gen_ppl_lm1b_flm.sh for Kubeflow: Gen. PPL (GPT-2 Large) and unigram entropy of FLM
# samples at 1024 steps, as in the paper's Table 10. sample_eval runs in one process, so it
# produces eval_batch_size x num_sample_batches samples: 128 x 8 = 1024, the paper's count
# (upstream's 32 x 1 gives only 32). Results go to <hydra.run.dir>/samples.json and the log.
#
#   NAME=flm-orig-eval-1m GPUS=1 CPUS=4 MEM=48Gi scripts/kf_gpu.sh scripts/gen_ppl_lm1b_flm_kf.sh \
#     /home/jovyan/rdss-volume/flm_original/data/outputs/lm1b/flm_4gpu/checkpoints/72-1000000.ckpt
# ---------------------------------------------------------------------------------------
set -euo pipefail
: "${FLM_OUTPUT_ROOT:?set FLM_OUTPUT_ROOT in .env}"
CKPT_PATH="${1:?usage: $0 <checkpoint.ckpt> [hydra overrides...]}"
shift
STEPS="${STEPS:-1024}"
RUN_DIR="$FLM_OUTPUT_ROOT/outputs/lm1b/eval/$(basename "$CKPT_PATH" .ckpt)_T${STEPS}"

python -u -m main \
      mode=sample_eval \
      seed=1 \
      model=small \
      model.length=128 \
      data=lm1b-wrap \
      algo=flm \
      eval.checkpoint_path="$CKPT_PATH" \
      loader.batch_size=2 \
      loader.eval_batch_size=128 \
      sampling.num_sample_batches=8 \
      sampling.steps=$STEPS \
      algo.double_temb=False \
      eval.disable_ema=False \
      +wandb.offline=true \
      hydra.run.dir="$RUN_DIR" \
      "$@"
