#!/usr/bin/env bash
# Run inside an allocated GPU job. JOBS=1 serializes the two arms.
set -euo pipefail
cd "$(dirname "$0")"
kind=${1:-swin}
if [[ $kind != swin && $kind != unet ]]; then echo "Use swin or unet" >&2; exit 2; fi
if (( $# )); then shift; fi
if (( ! $# )); then set -- 6; fi
root=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
py=${SATFIRE_PY:-$root/envs/boundary-gpu-v1/bin/python}
if [[ $kind == swin ]]; then
    deps="$PWD/.transfer-deps"
    export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
    if ! "$py" -c 'import monai, einops, torchinfo' >/dev/null 2>&1; then
        "$py" -m pip install --no-deps --target "$deps" monai==1.3.2 einops==0.8.1 torchinfo==1.8.0
    fi
fi
args=(--backbone "$kind" --ts "$@")
CUDA_VISIBLE_DEVICES="" "$py" -u backbone_gate.py "${args[@]}" --check
exec "$py" -u backbone_gate.py "${args[@]}" --jobs "${JOBS:-1}" --workers "${WORKERS:-2}"
