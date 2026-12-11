#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
py=${SATFIRE_PY:-$base/envs/boundary-gpu-v1/bin/python}
out="$base/spacetime_vit_runs/firevibe-ts6-ablation13-v1"
case "${1:-run}" in
  report) exec "$py" -u ablation13.py --report ;;
  check) CUDA_VISIBLE_DEVICES="" exec "$py" -u ablation13.py --check ;;
  run) ;;
  *) echo 'Usage: bash ablation13.sh [run|check|report]' >&2; exit 2 ;;
esac
mkdir -p "$out"
exec > >(tee -a "$out/queue.log") 2>&1
date
hostname
CUDA_VISIBLE_DEVICES="" "$py" -u ablation13.py --check
exec "$py" -u ablation13.py --jobs "${JOBS:-2}" --workers "${WORKERS:-2}"
