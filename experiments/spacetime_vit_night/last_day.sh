#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
parent=${1:?Usage: bash last_day.sh /absolute/path/to/completed-ts4-night-run}
root="$parent/lengths_2_4_6"
[[ -s "$root/code/window_run.py" && -s "$parent/cache/manifest.csv" ]] || {
  echo "Missing experiment snapshot or manifest under $parent" >&2; exit 2; }
py=${SATFIRE_PYTHON:-/home/$USER/data/SatFire/envs/boundary-gpu-v1/bin/python}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch; print("Current GPU:", torch.cuda.get_device_name(0))'
while :; do
  missing=()
  for run in "$parent" "$parent/day_control" "$root"/ts{2,6}-{day,night}; do
    [[ -s "$run/summary.csv" ]] || missing+=("${run##*/}")
  done
  if (( ${#missing[@]} == 0 )); then break; fi
  echo "Waiting for completed evaluations: ${missing[*]}"
  sleep 60
done
out=$(mktemp -d "$root/last-day-XXXXXX")
echo "Evaluation output: $out"
"$py" last_day.py "$parent" "$out" 2>&1 | tee "$out/evaluation.log"
