#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
clean=${SATFIRE_CLEAN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
previous=${1:-$clean/nextday-afba-qkM1L1/ts4-direct-inputs-Xiz3Xv}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
[[ -s "$previous/selection.json" ]] || { echo "Missing completed direct-input run: $previous" >&2; exit 1; }
if [[ -n ${2:-} ]]; then
    out=$2
    [[ -s "$out/code/joint_spread/projection_study.py" ]] || { echo "No snapshot in $out" >&2; exit 1; }
else
    out=$(mktemp -d "$(dirname "${previous%/}")/ts4-projection-init-XXXXXX")
    mkdir -p "$out/code/joint_spread"
    cp "$here"/{projection_study,joint_widths}.py "$out/code/joint_spread/"
    for d in boundary_gate boundary_gpu spacetime_vit spacetime_vit_night; do
        mkdir -p "$out/code/$d"
        cp "$here/../$d/"*.py "$out/code/$d/"
    done
    git -C "$here" rev-parse HEAD > "$out/commit.txt"
fi
echo "Run: $out"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
args=(--clean "$clean")
if [[ -n ${SATFIRE_PREP:-} ]]; then args+=(--prep "$SATFIRE_PREP"); fi
if [[ -n ${SATFIRE_VIT_CACHE:-} ]]; then args+=(--vit-cache "$SATFIRE_VIT_CACHE"); fi
"$py" -u "$out/code/joint_spread/projection_study.py" "$previous" "$out" "${args[@]}" 2>&1 | tee -a "$out/train.log"
