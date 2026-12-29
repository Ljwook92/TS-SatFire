#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
DATA=${TS_SATFIRE_ROOT:-$BASE/ts-satfire}
PY=${PY:-$BASE/envs/boundary-gpu-v1/bin/python}
OUT=${PYRO_OUT:-$BASE/spacetime_vit_runs/pyrostef-reconstructed-v1}
REV=c9b7219c51f5b18b0a010e093a833776787a02d0
SRC=$OUT/PyroSTEF
SPREAD=${SPREAD_CSV:-$BASE/spacetime_vit_runs/reference-qufIYk/spread_windows.csv}
mkdir -p "$OUT"
if [[ ${1:-} == report ]]; then (cd "$OUT" && "$PY" "$HERE/report.py"); exit; fi
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo 'Another process is using this output directory'; exit 1; }
if [[ ! -d "$SRC/.git" ]]; then
    git clone https://github.com/mazid-rafee/PyroSTEF.git "$SRC"
    git -C "$SRC" checkout --detach "$REV"
fi
[[ $(git -C "$SRC" rev-parse HEAD) == "$REV" ]] && git -C "$SRC" diff --quiet HEAD -- src || { echo 'Unexpected upstream version'; exit 1; }
export PYTHONPATH="$SRC/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd "$OUT"
case "${1:-}" in
 prepare)
    [[ -d "$DATA" ]] || { echo "Set TS_SATFIRE_ROOT to the raw TS-SatFire path. Missing $DATA"; exit 1; }
    TEST_PATH="$OUT/test-deps:$PYTHONPATH"
    if ! PYTHONPATH="$TEST_PATH" "$PY" -c 'import pytest' 2>/dev/null; then
        "$PY" -m pip install --target "$OUT/test-deps" 'pytest>=7,<9'
    fi
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$TEST_PATH" "$PY" -m pytest -q "$SRC/tests"
    if [[ ! -e manifest ]]; then
        temp=$(mktemp -d "$OUT/build.XXXXXXXX")
        "$PY" "$HERE/make_windows.py" --data-root "$DATA" --spread "$SPREAD" --out "$temp"
        mv "$temp" manifest
    fi
    "$PY" "$HERE/check.py" "$DATA" manifest
    [[ "$(cat manifest/root.txt 2>/dev/null || echo "$DATA")" == "$DATA" ]] || { echo 'Use a fresh PYRO_OUT for a different data root'; exit 1; }
    echo "$DATA" > manifest/root.txt
    if [[ ! -f ready.sha256 ]]; then
        "$PY" -m pyrostef.stats --ts 6 --data-root "$DATA" --manifest manifest/windows.json --out fp_stats.npz
        sha256sum manifest/windows.json fp_stats.npz manifest/root.txt > ready.sha256
    fi
    sha256sum -c ready.sha256
    ;;
 smoke|seed7|all)
    sha256sum -c ready.sha256
    [[ "$(cat manifest/root.txt)" == "$DATA" ]] || exit 1
    "$PY" -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'
    seeds=(7)
    if [[ $1 == all ]]; then seeds=(7 17 29 42 101); fi
    for seed in "${seeds[@]}"; do
        name=seed$seed
        extra=()
        if [[ $1 == smoke ]]; then name=smoke; extra=(--epochs 1 --max-windows 4); fi
        if [[ -s $name/run_summary.json ]]; then echo "Complete $name"; continue; fi
        attempt=$(mktemp -d "$OUT/${name}.attempt.XXXXXXXX")
        echo "Starting $attempt"
        "$PY" -m pyrostef.train --device cuda --config pyrostef --data-root "$DATA" \
            --manifest manifest/windows.json --stats fp_stats.npz --seed "$seed" \
            --run-dir "$attempt" "${extra[@]}" 2>&1 | tee "$attempt/train.log"
        test -s "$attempt/run_summary.json"
        ln -s "$attempt" "$name"
    done
    if [[ $1 != smoke ]]; then "$PY" "$HERE/report.py"; fi
    ;;
 *) echo 'Usage: bash run.sh prepare|smoke|seed7|all|report'; exit 2;;
esac
