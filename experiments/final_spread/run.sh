#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
clean=${CLEAN_TS4_RUN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
raw=${TS_SATFIRE_ROOT:-$root/ts-satfire}
assets=${SATFIRE_EXPERIMENTS:-$here/..}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 GDAL_CACHEMAX=128 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$root/spacetime_vit_runs"
out=${DIRECTION_RUN:-$(mktemp -d "$root/spacetime_vit_runs/final-direction-XXXXXX")}
if [[ -n "${DIRECTION_RUN:-}" && ! -f "$out/config.json" ]]; then
    echo "DIRECTION_RUN must point to a saved direction run"; exit 1
fi
mkdir -p "$out"
echo "Output: $out"
echo "Resume with DIRECTION_RUN=$out and the same arguments."
if [[ -e "$out/config.json" && ! -f "$out/code/run.py" ]]; then
    echo "Existing run has no code snapshot. Use a fresh directory."
    exit 1
fi
export DIRECTION_LOCK=1
exec 9>"$out/run.lock"
flock -n 9 || { echo "The output directory is already in use"; exit 1; }
mkdir -p "$out/code"
for src in inputs.py network.py run.py; do
    if [[ -f "$out/code/$src" ]]; then
        cmp -s "$here/$src" "$out/code/$src" || { echo "Source changed. Use a new run directory."; exit 1; }
    else
        cp "$here/$src" "$out/code/$src"
    fi
done
"$py" -u "$out/code/run.py" --assets "$assets" --raw "$raw" --clean "$clean" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
