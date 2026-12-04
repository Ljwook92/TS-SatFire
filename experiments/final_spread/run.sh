#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
clean=${CLEAN_TS4_RUN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
raw=${TS_SATFIRE_ROOT:-$root/ts-satfire}
assets=${SATFIRE_EXPERIMENTS:-$here/..}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out=${FINAL_RUN:-$(mktemp -d "$root/spacetime_vit_runs/final-aligned-XXXXXX")}
mkdir -p "$out"
echo "Output: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "The output directory is already in use"; exit 1; }
if [[ ! -d "$out/code" ]]; then
    mkdir "$out/code"
    cp "$here"/{inputs,network,run}.py "$out/code/"
fi
"$py" -u "$out/code/run.py" --assets "$assets" --raw "$raw" --clean "$clean" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
