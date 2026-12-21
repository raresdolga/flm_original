#!/bin/bash
# Run a scripts/*.sh as a Kubeflow job (one pod), built from scripts/kf_gpu.yaml.
#
#   [NAME=my-job] [GPUS=4] [CPUS=12] [MEM=200Gi] scripts/kf_gpu.sh scripts/x.sh [args...]
#
# Run it from the repo clone on rdss-volume or scratch-volume (or set REPO to that clone): the
# job runs the code in that clone. DRY_RUN=1 prints the job instead of submitting it.
set -euo pipefail

# Inside the pod, the job runs: kf_gpu.sh --in-pod scripts/x.sh [args...]
if [ "${1:-}" = --in-pod ]; then
  shift
  cd "$REPO"
  set -a; source .env; set +a
  mkdir -p logs
  echo "== $(date) $JOB_NAME: $*" | tee -a "logs/$JOB_NAME.log"
  bash "$@" 2>&1 | tee -a "logs/$JOB_NAME.log"
  exit
fi

[ -f "${1:-}" ] || { echo "usage: scripts/kf_gpu.sh scripts/x.sh [args...]" >&2; exit 2; }

export REPO="${REPO:-$PWD}"
export GPUS="${GPUS:-4}"
export CPUS="${CPUS:-12}"
export MEM="${MEM:-200Gi}"
export NAME="${NAME:-$(basename "$1" .sh | tr _ -)-$(date +%m%d-%H%M)}"

case "$REPO" in
  /home/jovyan/rdss-volume/* | /home/jovyan/scratch-volume/*) ;;
  *) echo "Run this from the clone on rdss-volume or scratch-volume, not $REPO" >&2; exit 2 ;;
esac

# Fill in the placeholders of kf_gpu.yaml. ARGS (the job script and its args) is written as a
# JSON list so that quotes and brackets in hydra overrides reach the pod unchanged.
job=$(python3 - "$(dirname "$0")/kf_gpu.yaml" "$@" <<'EOF'
import json, os, string, sys
os.environ["ARGS"] = json.dumps(sys.argv[2:])
print(string.Template(open(sys.argv[1]).read()).substitute(os.environ))
EOF
)

if [ "${DRY_RUN:-0}" = 1 ]; then echo "$job"; exit; fi
echo "$job" | kubectl apply -f -
echo "logs: kubectl logs -f -l jobset.sigs.k8s.io/jobset-name=$NAME   cancel: kubectl delete trainjob $NAME"
