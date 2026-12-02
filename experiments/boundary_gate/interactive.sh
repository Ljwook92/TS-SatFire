#!/usr/bin/env bash
set -euo pipefail
ref=${1:?Pass the completed TS4 nextday-afba run}
py=${SATFIRE_PYTHON:-/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch; print("Current GPU:", torch.cuda.get_device_name(0), flush=True)'
out=${2:-$(mktemp -d "$ref/ts4-full-gate-XXXXXX")}
mkdir -p "$out"
echo "Run directory: $out"
"$py" -u "$here/full.py" "$ref" "$out" 2>&1 | tee -a "$out/train.log"
