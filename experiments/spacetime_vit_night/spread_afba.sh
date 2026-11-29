#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-val}
case "$stage" in val|test) ;; *) echo 'Usage: bash spread_afba.sh val|test [existing forecast run]' >&2; exit 2;; esac
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-"$root/envs/boundary-gpu-v1/bin/python"}
prep=${BOUNDARY_PREP:-"$root/boundary_runs/run-20261124-150401-KMbDKD"}
raw=${TS_SATFIRE_RAW_ROOT:-"$root/ts-satfire"}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1,device="cuda").item())'
if [[ -n "${2:-}" ]]; then
  out=$2
  clean=$(cat "$out/clean_source")
elif [[ "$stage" == val ]]; then
  clean=${CLEAN_TS4_RUN:-}
  if [[ -z "$clean" ]]; then
    for r in "$root"/spacetime_vit_runs/ts4-clean-*; do
      [[ -s "$r/best.pt" && -s "$r/comparison.csv" && -f "$r/source" ]] || continue
      [[ "$(cat "$r/source")" -ef "$root/spacetime_vit_runs/ts4-night-window-2Jpdmb" ]] || continue
      if [[ -z "$clean" || "$r/best.pt" -nt "$clean/best.pt" ]]; then clean=$r; fi
    done
  fi
  [[ -s "$clean/best.pt" && -s "$prep/code/assets/windows.csv.gz" && -d "$raw" ]] || { echo 'Missing clean TS4 model, boundary cache or raw data' >&2; exit 2; }
  out=$(mktemp -d "$clean/nextday-afba-XXXXXX")
  printf '%s\n' "$clean" > "$out/clean_source"
  cp spread_afba.py af_rise_validation.py clean_ts4.py clean_split.py last_day.py "$out/"
  git rev-parse HEAD > "$out/commit.txt"
else
  echo 'Pass the completed forecast run directory for test evaluation' >&2; exit 2
fi
echo "Forecast run: $out"
echo "Clean ViT: $clean"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active: $out" >&2; exit 1; }
"$py" "$out/spread_afba.py" "$stage" --clean "$clean" --prep "$prep" --raw "$raw" --out "$out" 2>&1 | tee -a "$out/$stage.log"
