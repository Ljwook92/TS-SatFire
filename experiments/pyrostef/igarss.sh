#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
PY=${PY:-$BASE/envs/boundary-gpu-v1/bin/python}
SRC=${PYRO_OUT:-$BASE/spacetime_vit_runs/pyrostef-reconstructed-v1}/PyroSTEF
export IG_OUT=${IG_OUT:-$BASE/spacetime_vit_runs/pyrostef-igarss-ts6-v1}
export PYTHONPATH="$SRC/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$IG_OUT"
[[ $(git -C "$SRC" rev-parse HEAD) == c9b7219c51f5b18b0a010e093a833776787a02d0 ]] && git -C "$SRC" diff --quiet HEAD -- src || { echo "Expected the pinned PyroSTEF checkout in $SRC"; exit 1; }
run_igarss(){ "$PY" -u igarss.py "$@" --batch "${BATCH:-2}"; }
case ${1:-} in
 prepare|report|smoke) run_igarss "$1";;
 seed) run_igarss train --seed "${2:?supply seed}";;
 parallel)
    jobs=${2:-2}
    [[ $jobs =~ ^[1-5]$ ]] || exit 2
    exec 9>"$IG_OUT/queue.lock"
    flock -n 9 || { echo "Queue already running"; exit 1; }
    run_igarss prepare
    ngpu=$("$PY" -c 'import torch; print(torch.cuda.device_count())')
    ((ngpu>0)) || { echo "No GPU assigned"; exit 1; }
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((ngpu-1)))}"
    (( ${#devices[@]} >= ngpu )) || exit 1
    if (( jobs > ngpu )); then
        echo "Sharing $ngpu GPU(s) across $jobs jobs. Reduce BATCH or jobs if CUDA runs out of memory."
    fi
    pids=()
    for ((slot=0;slot<jobs;slot++)); do
        (
        export CUDA_VISIBLE_DEVICES=${devices[slot%ngpu]}
        for ((s=4211+slot;s<=4215;s+=jobs)); do
            if [[ -s "$IG_OUT/seed$s/result.json" ]]; then continue; fi
            echo "Starting seed $s on $CUDA_VISIBLE_DEVICES"
            run_igarss train --seed "$s" >> "$IG_OUT/seed$s.log" 2>&1 || { tail -20 "$IG_OUT/seed$s.log"; exit 1; }
            echo "Finished $s"
        done
        ) &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    run_igarss report
    exit "$rc";;
 *) echo 'Use prepare | smoke | parallel 1..5 | seed 4211..4215 | report';exit 2;;
esac
