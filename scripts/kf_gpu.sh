#!/bin/bash
# ---------------------------------------------------------------------------------------
# Kubeflow counterpart of scripts/sge_gpu.sh (copied from geo_finetune): runs any scripts/*.sh as a
# TrainJob with GPUS GPUs in ONE pod (NVLink). Lightning starts one process per GPU itself
# (trainer.devices = device_count), so the job scripts and the training code are unchanged.
# See docs/kubeflow.md.
#
# The job runs the code from the repo clone on the PVC, after sourcing its .env. Run this script
# from that clone (notebook terminal), or from any other clone with REPO=<PVC clone path>.
# Settings come from env vars (defaults below):
#   NAME (k8s name, default from the script name)  GPUS=4 (0 = CPU-only job)  CPUS=12  MEM=200Gi  SHM=32Gi
#   (lab queue sofair-lab caps the whole lab at 4 GPUs, 20 CPU, 480Gi: CPUS>~13 never schedules)
#   IMAGE (default ghcr.io/raresdolga/flm-original:<hash of requirements.txt + containers/overrides.txt>)
#   PVC=rdss-volume  MOUNT=/home/jovyan/rdss-volume  REPO=$PWD
#   RUN_UID=100953 RUN_GID=100 NFS_GROUP=10929 (the notebook user, so jobs can write on the PVC)
#   QUEUE (Kueue LocalQueue label, only if the cluster requires one)  DRY_RUN=1 prints the YAML
#
# Usage:
#   NAME=flm-orig-lm1b scripts/kf_gpu.sh scripts/train_lm1b_flm_kf.sh \
#     hydra.run.dir=/home/jovyan/rdss-volume/flm_original/data/outputs/lm1b/flm_4gpu checkpointing.resume_from_ckpt=true
# ---------------------------------------------------------------------------------------
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: [NAME=...] [GPUS=4] $0 <scripts/.../script.sh> [hydra overrides...]" >&2
  exit 2
fi
job_script="$1"
[ -f "$job_script" ] || { echo "No such script: $job_script (run from the repo root)" >&2; exit 2; }

REPO="${REPO:-$PWD}"
PVC="${PVC:-rdss-volume}"
MOUNT="${MOUNT:-/home/jovyan/rdss-volume}"
if [ "$REPO" = "$PWD" ] && [ ! -f .env ]; then
  echo "No .env here: copy the Kubeflow block of .env.example to .env (FLM_OUTPUT_ROOT under $MOUNT)" >&2; exit 2
fi
case "$REPO" in "$MOUNT"/*) ;; *) echo "Repo $REPO is not on the PVC mount $MOUNT" >&2; exit 2;; esac
GPUS="${GPUS:-4}" CPUS="${CPUS:-12}" MEM="${MEM:-200Gi}" SHM="${SHM:-32Gi}"
IMAGE="${IMAGE:-ghcr.io/raresdolga/flm-original:$(cat requirements.txt containers/overrides.txt | sha256sum | cut -c1-12)}"
# k8s names: lowercase, digits, '-', at most 63 chars, starting with a letter.
default_name="$(basename "$job_script" .sh)-$(date +%m%d-%H%M%S)"
NAME="$(echo "${NAME:-$default_name}" | tr 'A-Z_.' 'a-z--' | tr -cd 'a-z0-9-' | cut -c1-63)"

# The container runs: cd <repo> && source .env && bash <job_script> <overrides...>. Each part
# becomes a JSON string (JSON is valid YAML), so overrides with quotes or brackets pass unchanged.
# Output is also appended to <repo>/logs/<NAME>.log on the PVC, so it outlives the TrainJob.
command_json=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
  bash -c 'cd "$0" && set -a && . ./.env && set +a && mkdir -p logs && set -o pipefail &&
    echo "== $(date) $JOB_NAME on $(hostname): $*" | tee -a "logs/$JOB_NAME.log" &&
    bash "$@" 2>&1 | tee -a "logs/$JOB_NAME.log"' "$REPO" "$@")

volumes="[{name: data, persistentVolumeClaim: {claimName: $PVC}},
          {name: dshm, emptyDir: {medium: Memory, sizeLimit: $SHM}}]"
mounts="[{name: data, mountPath: $MOUNT}, {name: dshm, mountPath: /dev/shm}]"
# Run as the notebook user (`id` in the notebook terminal) so the job can write to the files it
# owns on the NFS volume; the image's default user (root) is squashed by NFS.
RUN_UID="${RUN_UID:-100953}" RUN_GID="${RUN_GID:-100}" NFS_GROUP="${NFS_GROUP:-10929}"
security="{runAsUser: $RUN_UID, runAsGroup: $RUN_GID, supplementalGroups: [$NFS_GROUP]}"
PULL_SECRET="${PULL_SECRET-ghcr-pull}"
pull="[]"
[ -n "$PULL_SECRET" ] && pull="[{name: $PULL_SECRET}]"

# The pod-patch field depends on the Trainer version: runtimePatches (v2.2+) or
# podTemplateOverrides (v2.1). Ask the cluster which one it serves.
if kubectl explain trainjob.spec.runtimePatches >/dev/null 2>&1; then
  patch="  runtimePatches:
    - manager: flm-original.local/kf-gpu
      trainingRuntimeSpec:
        template:
          spec:
            replicatedJobs:
              - name: node
                template:
                  spec:
                    template:
                      spec:
                        securityContext: $security
                        imagePullSecrets: $pull
                        volumes: $volumes
                        containers: [{name: node, volumeMounts: $mounts}]"
else
  patch="  podTemplateOverrides:
    - targetJobs: [{name: node}]
      spec:
        securityContext: $security
        imagePullSecrets: $pull
        volumes: $volumes
        containers: [{name: node, volumeMounts: $mounts}]"
fi

labels=""
[ -n "${QUEUE:-}" ] && labels="  labels: {kueue.x-k8s.io/queue-name: $QUEUE}"

manifest=$(cat <<EOF
apiVersion: trainer.kubeflow.org/v1alpha1
kind: TrainJob
metadata:
  name: $NAME
$labels
spec:
  runtimeRef: {name: torch-distributed}
  trainer:
    image: $IMAGE
    command: $command_json
    numNodes: 1
    resourcesPerNode:
      requests: {nvidia.com/gpu: $GPUS, cpu: "$CPUS", memory: $MEM}
      limits: {nvidia.com/gpu: $GPUS, cpu: "$CPUS", memory: $MEM}
    env:
      - {name: PYTHONPATH, value: $REPO}
      - {name: PYTHONUNBUFFERED, value: "1"}
      - {name: JOB_NAME, value: $NAME}
      - {name: HOME, value: /tmp}
$patch
EOF
)

if [ "${DRY_RUN:-0}" = 1 ]; then echo "$manifest"; exit 0; fi
echo "$manifest" | kubectl apply -f -
cat <<EOF
Submitted $NAME: $job_script $*
  status:  kubectl get trainjob $NAME; kubectl get pods -l jobset.sigs.k8s.io/jobset-name=$NAME
  logs:    kubectl logs -f -l jobset.sigs.k8s.io/jobset-name=$NAME --tail=200
  cancel:  kubectl delete trainjob $NAME
EOF
