#!/usr/bin/env bash
# Optional first argument resumes an existing run from its own snapshot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
clean=${CLEAN_TS4_RUN:-$root/spacetime_vit_runs/ts4-clean-Knkivi}
archive=${AF_ARCHIVE:-$clean/ts2-task-vit-65Ts4q}
previous=${AF_PREVIOUS:-$clean/ts2-af-aspp-jM87lK}
ref=${SPREAD_REF:-$clean/nextday-afba-qkM1L1}
saved=${TS2_PROGRESS:-$clean/ts2-af-progress-qxnNdd/fire_progress}
for p in "$archive/settings.json" "$previous/config.json" "$previous/test_frames.csv" "$previous/AF_base_control/best.pt" "$ref/boundary_afba/best.pt" "$ref/test_windows.csv" "$saved/sources.json" "$saved/test_frames.csv"; do
    [[ -s "$p" ]] || { echo "Missing $p" >&2; exit 1; }
done
if [[ -n ${1:-} ]]; then
    out=$1
    [[ -s "$out/code/spacetime_vit_night/af_conv_lengths.py" ]] || { echo "Missing length snapshot in $out" >&2; exit 1; }
else
    out=$(mktemp -d "$clean/af-conv-lengths-XXXXXX")
    mkdir -p "$out/code"/{spacetime_vit,spacetime_vit_night}
    cp "$here"/{af_conv_lengths,af_control_progress,af_swap_rank,official_af_ba_arms,segment_counts_ts4,af_aspp,task_specific_ts2,night_model,last_day,window_run,clean_ts4,clean_split}.py "$here/official_af_hashes.csv" "$out/code/spacetime_vit_night/"
    cp "$here"/../spacetime_vit/{run,model,prepare}.py "$out/code/spacetime_vit/"
    git -C "$here" rev-parse HEAD > "$out/commit.txt"
fi
echo "Run: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
code="$out/code/spacetime_vit_night"
"$py" "$code/af_conv_lengths.py" "$ref" "$archive" "$previous" "$saved" "$out" 2>&1 | tee -a "$out/train.log"
