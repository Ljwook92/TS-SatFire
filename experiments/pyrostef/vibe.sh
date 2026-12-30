#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
PY=${PY:-$BASE/envs/boundary-gpu-v1/bin/python}
export PYRO_OUT=${PYRO_OUT:-$BASE/spacetime_vit_runs/pyrostef-reconstructed-v1}
export VIBE_OUT=${VIBE_OUT:-$BASE/spacetime_vit_runs/vibe-on-pyrostef-ts6-v1}
SRC=$PYRO_OUT/PyroSTEF
[[ $(git -C "$SRC" rev-parse HEAD) == c9b7219c51f5b18b0a010e093a833776787a02d0 ]] && git -C "$SRC" diff --quiet HEAD -- src || { echo 'Check the original PyroSTEF checkout'; exit 1; }
(cd "$PYRO_OUT" && sha256sum -c ready.sha256)
export PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$VIBE_OUT"
run_vibe_stage() {
    "$PY" -u "$HERE/vibe.py" "$@" 2>&1 | tee -a "$VIBE_OUT/$1.log"
}
case "${1:-}" in
    parallel) "$PY" -u "$HERE/vibe_parallel.py" "${@:2}" 2>&1 | tee -a "$VIBE_OUT/parallel.log" ;;
    start) run_vibe_stage prepare && run_vibe_stage smoke && run_vibe_stage all ;;
    prepare|smoke|all|report|seed) run_vibe_stage "$@" ;;
    *) echo "Usage: bash vibe.sh start|prepare|smoke|all|report|seed N|parallel N"; exit 2 ;;
esac
