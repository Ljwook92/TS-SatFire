#!/usr/bin/env bash
# complete: fit the missing AF control, then score all six swaps.
# progress: no training, score the five original swaps immediately.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
clean=${CLEAN_TS4_RUN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
archive=${AF_ARCHIVE:-$clean/ts2-task-vit-65Ts4q}
previous=${AF_PREVIOUS:-$clean/ts2-af-aspp-jM87lK}
ref=${SPREAD_REF:-$clean/nextday-afba-qkM1L1}
mode=${1:-complete}
case "$mode" in complete|progress) ;; *) echo "Usage: bash af_control_progress.sh [complete|progress] [resume-folder]" >&2; exit 2;; esac
for p in "$archive/settings.json" "$previous/config.json" "$previous/test_summary.csv" "$ref/boundary_afba/best.pt" "$ref/test_windows.csv"; do
    [[ -s "$p" ]] || { echo "Missing $p" >&2; exit 1; }
done
if [[ -n ${2:-} ]]; then
    out=$2
    [[ "$(cat "$out/mode")" == "$mode" ]] || { echo "Resume mode differs" >&2; exit 1; }
else
    out=$(mktemp -d "$clean/ts2-af-$mode-XXXXXX")
    mkdir -p "$out/code"/{spacetime_vit,spacetime_vit_night}
    cp "$here"/{af_control_progress,af_swap_rank,official_af_ba_arms,segment_counts_ts4,af_aspp,task_specific_ts2,night_model,last_day,window_run,clean_ts4,clean_split}.py "$here/official_af_hashes.csv" "$out/code/spacetime_vit_night/"
    cp "$here"/../spacetime_vit/{run,model,prepare}.py "$out/code/spacetime_vit/"
    git -C "$here" rev-parse HEAD > "$out/commit.txt"
    echo "$mode" > "$out/mode"
fi
echo "Run: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
code="$out/code/spacetime_vit_night"
flags=()
if [[ $mode == complete ]]; then
    "$py" "$code/af_aspp.py" "$clean" "$archive" "$out" --previous "$previous" 2>&1 | tee -a "$out/af.log"
    flags+=(--complete)
fi
"$py" "$code/af_control_progress.py" "$ref" "$archive" "$previous" "$out" "${flags[@]}" 2>&1 | tee -a "$out/progress.log"
