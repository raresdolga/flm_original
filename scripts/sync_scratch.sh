#!/bin/bash
# ---------------------------------------------------------------------------------------
# Copy data/ and logs/ between the scratch clone (fast, not permanent) and the rdss clone
# (permanent). Only new or newer files are copied and nothing is deleted, so files purged
# from scratch stay on rdss. A file being written during a push (e.g. last.ckpt) may be
# copied half-written; the next push replaces it.
#
#   scripts/sync_scratch.sh pull            # rdss -> scratch (initial copy)
#   scripts/sync_scratch.sh push            # scratch -> rdss
#   scripts/sync_scratch.sh push 6h         # repeat every 6h, e.g. as a CPU job next to training:
#   NAME=flm-sync GPUS=0 CPUS=1 MEM=4Gi scripts/kf_gpu.sh scripts/sync_scratch.sh push 6h
# ---------------------------------------------------------------------------------------
set -euo pipefail
SCRATCH_REPO="${SCRATCH_REPO:-/home/jovyan/scratch-volume/flm_original}"
RDSS_REPO="${RDSS_REPO:-/home/jovyan/rdss-volume/flm_original}"
case "${1:-}" in
  pull) src="$RDSS_REPO" dst="$SCRATCH_REPO" ;;
  push) src="$SCRATCH_REPO" dst="$RDSS_REPO" ;;
  *) echo "usage: $0 pull|push [interval, e.g. 6h]" >&2; exit 2 ;;
esac
EVERY="${2:-}"

sync_once() {
  for d in data logs; do
    [ -d "$src/$d" ] || continue
    echo "== $(date) $1: $src/$d -> $dst/$d"
    mkdir -p "$dst/$d"
    cp -r -u --preserve=mode,timestamps "$src/$d/." "$dst/$d/"
  done
  echo "== $(date) done; $(du -sh "$dst/data" 2>/dev/null | cut -f1) in $dst/data"
}

if [ -z "$EVERY" ]; then sync_once "$1"; exit 0; fi
while true; do sync_once "$1"; sleep "$EVERY"; done
