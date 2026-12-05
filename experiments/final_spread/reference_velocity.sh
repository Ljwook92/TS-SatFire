#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
runs=$root/spacetime_vit_runs
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
raw=${TS_SATFIRE_ROOT:-$root/ts-satfire}
cache=${REFERENCE_CACHE:-$runs/reference-inputs-v1}
assets=${SATFIRE_EXPERIMENTS:-$here/..}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$runs"
out=${MOTION_RUN:-$(mktemp -d "$runs/refmotion-XXXXXX")}
[[ -d "$out" && ! -f "$out/settings.json" && ! -f "$out/config.json" && ! -f "$out/paired_config.json" && ! "$out" -ef "$cache" ]] || exit 2
exec 9>"$out/run.lock"
if command -v flock >/dev/null; then
    flock -n 9 || { echo 'Run already active'; exit 1; }
else
    "$py" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
fi
echo "Output: $out"
echo "Resume with MOTION_RUN=$out and the same arguments"
echo "Shared cache: $cache"
mkdir -p "$out/code"
for name in network.py inputs.py run.py ref_data.py reference.py variants.py reference_velocity.py; do
    if [[ -e "$out/code/$name" ]]; then
        cmp -s "$here/$name" "$out/code/$name" || { echo "Changed code $name. Use a fresh output."; exit 1; }
    else
        cp "$here/$name" "$out/code/$name"
    fi
done
"$py" -u "$out/code/reference_velocity.py" --assets "$assets" --raw "$raw" --cache "$cache" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
