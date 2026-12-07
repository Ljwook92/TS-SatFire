#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
py=${SATFIRE_PY:-$root/envs/boundary-gpu-v1/bin/python}
group=${1:-}
case "$group" in
  report) exec "$py" -u run_seeds.py report ;;
  h100) ;;
  l40s)
    deps="$root/TS-SatFire-transfer/experiments/projected19/.transfer-deps"
    export PYTHONPATH="$deps:${PYTHONPATH:-}"
    ;;
  *) echo "Use bash run.sh h100|l40s|report" >&2; exit 2 ;;
esac
out="$root/spacetime_vit_runs/firevibe-ts6-seeds-v1"
mkdir -p "$out"
exec > >(tee -a "$out/$group.log") 2>&1
date
hostname
echo "Slurm job ${SLURM_JOB_ID:-unknown}"
CUDA_VISIBLE_DEVICES="" "$py" -u run_seeds.py "$group" --check
exec "$py" -u run_seeds.py "$group" --jobs "${JOBS:-2}" --workers "${WORKERS:-2}"
