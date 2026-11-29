#!/usr/bin/env bash
# Run in the current GPU allocation. The optional second argument resumes this experiment.
set -euo pipefail
cd "$(dirname "$0")"
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
ref=${1:?Pass the completed TS4 nextday-afba run}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch; print(torch.cuda.get_device_name(0),torch.ones(1,device="cuda").item())'
if [[ $# -eq 1 ]]; then
  out=$(mktemp -d "$ref/validation-lengths-XXXXXX")
  mkdir "$out/code"
  cp validate_spread_lengths.py observed_boundary.py spread_afba.py clean_ts4.py clean_split.py last_day.py af_rise_validation.py "$out/code/"
  printf '%s\n' "$ref" > "$out/reference"
  git rev-parse HEAD > "$out/commit.txt"
else
  out=$2
  [[ -f "$out/reference" && "$(cat "$out/reference")" -ef "$ref" ]] || { echo 'Run and reference differ' >&2; exit 2; }
fi
echo "Validation output: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already running: $out" >&2; exit 1; }
"$py" "$out/code/validate_spread_lengths.py" --out "$out" --root "$root" --reference "$ref" 2>&1 | tee -a "$out/validation.log"
