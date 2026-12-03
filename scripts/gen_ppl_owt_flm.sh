set -euo pipefail
set -a; . ./.env; set +a

CKPT_PATH="$FLM_OUTPUT_ROOT/pretrained/checkpoints/owt_flm.ckpt"
STEPS=1024

python -u -m main \
      mode=sample_eval \
      seed=1 \
      model=small \
      model.length=1024 \
      data=openwebtext-split \
      algo=flm \
      algo.backbone=dit \
      eval.checkpoint_path=$CKPT_PATH \
      loader.batch_size=2 \
      loader.eval_batch_size=16 \
      sampling.num_sample_batches=128 \
      sampling.steps=$STEPS \
      algo.double_temb=False \
      eval.disable_ema=False \
      +wandb.offline=true \
      "$@"
