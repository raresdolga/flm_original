# Kubeflow (UCL ARC, namespace `kubeflow-r-dolga`)

Same setup as geo_finetune's `docs/kubeflow.md` (which has the cluster details, quota and gotchas):
the image holds the Python env only, the code and data live on the `rdss-volume` PVC, mounted at
`/home/jovyan/rdss-volume` in the notebook and in every job, and `scripts/kf_gpu.sh` submits any
`scripts/*.sh` as a 1-pod TrainJob. The job sources the repo's `.env` before running the script.

## One-time setup

```bash
# Image (rebuild only when requirements.txt or containers/overrides.txt change), then make the
# ghcr package public in its GitHub package settings.
TAG=$(cat requirements.txt containers/overrides.txt | sha256sum | cut -c1-12)
docker build -f containers/Dockerfile -t ghcr.io/raresdolga/flm-original:$TAG .
docker push ghcr.io/raresdolga/flm-original:$TAG

# Code + .env on the PVC (notebook terminal)
cd ~/rdss-volume && git clone https://github.com/raresdolga/flm_original.git && cd flm_original
# .env: the Kubeflow block of .env.example, uncommented, with your WANDB_API_KEY
```

## Data

LM1B is built once by a CPU-only job: under DDP every rank would build it at the same time.

```bash
NAME=flm-orig-prep GPUS=0 CPUS=8 MEM=64Gi scripts/kf_gpu.sh scripts/prep_lm1b.sh
```

## Train (LM1B FLM, compared against geo_finetune in wandb project `flm`, group `lm1b-flm-compare`)

```bash
# smoke test
NAME=flm-orig-smoke scripts/kf_gpu.sh scripts/train_lm1b_flm_kf.sh trainer.max_steps=300 \
  trainer.val_check_interval=200 trainer.limit_val_batches=10 wandb.name=orig_smoke wandb.id=origsmk1 \
  hydra.run.dir=/home/jovyan/rdss-volume/flm_original/data/outputs/lm1b/smoke

# full run: 4 x 128 = global batch 512
NAME=flm-orig-lm1b scripts/kf_gpu.sh scripts/train_lm1b_flm_kf.sh \
  hydra.run.dir=/home/jovyan/rdss-volume/flm_original/data/outputs/lm1b/flm_4gpu checkpointing.resume_from_ckpt=true
```

- **Resume** after a kill: `kubectl delete trainjob flm-orig-lm1b` and rerun the same command. It
  continues from `checkpoints/last.ckpt` into the same wandb run (fixed id `origflm1`).
- **Quota**: the lab has 4 GPUs in total. To run this and the geo_finetune run side by side, give
  each `GPUS=2` and `loader.batch_size=256 loader.eval_batch_size=256`, which keeps global batch 512
  with no accumulation.
- The geo_finetune job logs online only if its `.env` has `WANDB_MODE=online` and `WANDB_API_KEY`.
  Pass `wandb.group=lm1b-flm-compare` to it as well.
