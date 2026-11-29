#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
parent=${1:?Pass the original TS4 day+night run directory}
archive=${2:?Pass the original last-day ts4-night.csv}
[[ -s "$parent/best.pt" && -s "$parent/settings" && -s "$archive" && -s "$parent/lengths_2_4_6/code/window_run.py" ]] || { echo "Missing baseline run or last-day archive" >&2; exit 2; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=${SATFIRE_PYTHON:-/home/$USER/data/SatFire/envs/boundary-gpu-v1/bin/python}
if [[ $# -ge 3 ]]; then
  out=$3
  [[ "$(cat "$out/source")" == "$parent" && "$(cat "$out/archive")" == "$archive" ]]
else
  out=$(mktemp -d "$(dirname "$parent")/ts4-clean-XXXXXX")
  cp clean_split.py clean_ts4.py last_day.py "$out/"
  printf '%s\n' "$parent" > "$out/source"
  printf '%s\n' "$archive" > "$out/archive"
  git rev-parse HEAD > "$out/commit.txt"
fi
echo "Run: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already active: $out" >&2; exit 1; }
"$py" "$out/clean_ts4.py" "$parent" "$out" --archive "$archive" 2>&1 | tee -a "$out/interactive.log"
