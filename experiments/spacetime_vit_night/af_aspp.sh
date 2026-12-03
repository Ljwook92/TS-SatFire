#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
clean=${1:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
archive=${2:-$clean/ts2-task-vit-65Ts4q}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
if [[ -n ${3:-} ]]; then
    out=$3
    [[ -s "$out/code/spacetime_vit_night/af_aspp.py" ]] || { echo "Missing AF snapshot in $out" >&2; exit 1; }
else
    out=$(mktemp -d "$clean/ts2-af-aspp-XXXXXX")
    mkdir -p "$out/code"/{spacetime_vit,spacetime_vit_night}
    cp "$here"/{af_aspp,task_specific_ts2,night_model,last_day,window_run,clean_ts4,clean_split}.py "$here/official_af_hashes.csv" "$out/code/spacetime_vit_night/"
    cp "$here"/../spacetime_vit/{run,model,prepare}.py "$out/code/spacetime_vit/"
    git -C "$here" rev-parse HEAD > "$out/commit.txt"
fi
echo "Run: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already running: $out" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" "$out/code/spacetime_vit_night/af_aspp.py" "$clean" "$archive" "$out" 2>&1 | tee -a "$out/train.log"
