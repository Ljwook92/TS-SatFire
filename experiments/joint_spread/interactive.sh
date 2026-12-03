#!/usr/bin/env bash
set -euo pipefail
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
clean=${SATFIRE_CLEAN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
args=(--clean "$clean")
if [[ ${1:-} == --depth || ${1:-} == --direct-inputs || ${1:-} == --reference3d || ${1:-} == --long32 || ${1:-} == --long64 ]]; then
    baseline=${2:?Pass the completed ts4-joint-widths directory}
    ref=$(dirname "${baseline%/}")
    tag=depths
    if [[ $1 == --direct-inputs ]]; then
        tag=direct-inputs
        args+=(--direct-inputs)
    elif [[ $1 == --long32 || $1 == --long64 ]]; then
        tag="ref3d-${1#--}"
        args+=(--reference3d --batch-size "${1#--long}" "$1")
        if [[ -n ${SATFIRE_CONTINUE_FROM:-} ]]; then
            args+=(--continue-from "$SATFIRE_CONTINUE_FROM")
        fi
    elif [[ $1 == --reference3d ]]; then
        tag=ref3d
        args+=(--reference3d --batch-size "${SATFIRE_BATCH:-1}")
        if [[ ${SATFIRE_PROBE:-0} == 1 ]]; then
            tag=ref3d-probe
            args+=(--probe)
        fi
    fi
    out=${3:-$(mktemp -d "$ref/ts4-joint-$tag-XXXXXX")}
    args+=(--depth-baseline "$baseline")
else
    ref=${1:-$clean/nextday-afba-qkM1L1}
    out=${2:-$(mktemp -d "$ref/ts4-joint-widths-XXXXXX")}
fi
here=$(cd "$(dirname "$0")" && pwd)
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
mkdir -p "$out"
echo "Run: $out"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
"$py" -c 'import torch; assert torch.cuda.is_available(), "Start inside a GPU allocation"; print(torch.cuda.get_device_name(0), flush=True)'
if [[ -n ${SATFIRE_PREP:-} ]]; then args+=(--prep "$SATFIRE_PREP"); fi
if [[ -n ${SATFIRE_VIT_CACHE:-} ]]; then args+=(--vit-cache "$SATFIRE_VIT_CACHE"); fi
"$py" -u "$here/joint_widths.py" "$ref" "$out" "${args[@]}" 2>&1 | tee -a "$out/train.log"
