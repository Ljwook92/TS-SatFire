#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
clean=${1:?Pass the clean ViT run folder}
raw=${TS_SATFIRE_RAW_ROOT:-/home/$USER/data/SatFire/ts-satfire}
py=${SATFIRE_PYTHON:-/home/$USER/data/SatFire/envs/boundary-gpu-v1/bin/python}
if [[ -n ${2:-} ]]; then
  out=$2
  [[ -s "$out/code/spacetime_vit_night/task_specific_ts2.py" ]]
else
  out=$(mktemp -d "$clean/ts2-task-vit-XXXXXX")
  mkdir -p "$out/code"/{spacetime_vit,spacetime_vit_night}
  cp "$here"/{task_specific_ts2,night_model,last_day,window_run}.py "$out/code/spacetime_vit_night/"
  cp "$here"/../spacetime_vit/{run,model,prepare}.py "$out/code/spacetime_vit/"
  git -C "$here" rev-parse HEAD > "$out/commit.txt"
fi
echo "Run: $out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Run already active: $out" >&2; exit 1; }
entry="$out/code/spacetime_vit_night/task_specific_ts2.py"
# Keep the archived training code intact. Only the original broken reporter needs this copy.
if [[ $(git -C "$here" hash-object --stdin < "$entry") == ce05c90748fd08575a107bbd3e2354768f809d5e ]]; then
  patched="${entry%.py}_reportfix.py"
  sed 's/"IoU macro (pooled)",/"IOU macro (pooled)",/' "$entry" > "$patched.tmp"
  mv "$patched.tmp" "$patched"
  entry=$patched
  echo "Resuming with the IOU display fix: $entry"
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" "$entry" "$clean" "$raw" "$out" 2>&1 | tee -a "$out/train.log"
