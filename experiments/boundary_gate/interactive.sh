#!/usr/bin/env bash
set -euo pipefail
ref=${1:?Pass the completed TS4 nextday-afba run}
if [[ $(uname -s) == Darwin ]]; then
    py=${SATFIRE_PYTHON:-/opt/anaconda3/bin/python}
    device=${SATFIRE_DEVICE:-auto}
else
    py=${SATFIRE_PYTHON:-/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python}
    device=${SATFIRE_DEVICE:-cuda}
fi
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=${2:-$(mktemp -d "$ref/ts4-full-gate-XXXXXX")}
mkdir -p "$out"
echo "Run directory: $out"
"$py" -u "$here/full.py" "$ref" "$out" --device "$device" 2>&1 | tee -a "$out/train.log"
