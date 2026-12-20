#!/bin/bash
# ---------------------------------------------------------------------------------------
# gen_ppl_lm1b_flm_kf.sh at every sampling-step count (1, 2, 4, ..., 1024), one run per count:
# restore_model_and_sample pools all counts in sampling.steps into one Gen PPL, so they are
# run separately. Each run writes <run dir>/samples.json; a summary table ends the log.
# The checkpoint is a Lightning .ckpt or a Hub id, e.g. the released model:
#
#   NAME=flm-hf-eval-steps GPUS=1 CPUS=4 MEM=48Gi scripts/kf_gpu.sh \
#     scripts/gen_ppl_lm1b_flm_steps_kf.sh david3684/FLM-B-LM1B
# ---------------------------------------------------------------------------------------
set -euo pipefail
CKPT_PATH="${1:?usage: $0 <checkpoint.ckpt | hub id> [hydra overrides...]}"
shift
STEP_LIST="${STEP_LIST:-1 2 4 8 16 32 64 128 256 512 1024}"
TAG="$(basename "$CKPT_PATH" .ckpt)"
OUT="$FLM_OUTPUT_ROOT/outputs/lm1b/eval"

for s in $STEP_LIST; do
  echo "== $TAG: $s sampling steps"
  STEPS=$s bash scripts/gen_ppl_lm1b_flm_kf.sh "$CKPT_PATH" "$@"
done

echo "== summary: $CKPT_PATH (1024 samples per step count)"
for s in $STEP_LIST; do
  python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(f"steps={sys.argv[2]:>5}  gen_ppl={d[\"generative_ppl\"]:9.2f}  entropy={d[\"entropy\"]:.2f}")' \
    "$OUT/${TAG}_T${s}/samples.json" "$s"
done
