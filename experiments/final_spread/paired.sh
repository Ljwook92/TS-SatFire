#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in mixed|velocity) study=$1; shift ;; *) echo "Usage: bash paired.sh mixed|velocity [--probe] [--sequential]"; exit 2 ;; esac
here=$(cd "$(dirname "$0")" && pwd)
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
src=${PAIRED_SOURCE:-$root/spacetime_vit_runs/final-fusion-ZGiAjy}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
[[ -f "$src/ts4/vit/best.pt" && -f "$src/cache/complete" ]] || { echo "Missing source ViT or cache in $src"; exit 1; }
out=${PAIRED_RUN:-$(mktemp -d "$root/spacetime_vit_runs/ts4-$study-XXXXXX")}
[[ -d "$out" && ! -e "$out/config.json" && ! "$out" -ef "$src" ]] || { echo "Use a separate paired run directory"; exit 1; }
echo "Output: $out"
echo "Resume: PAIRED_RUN=$out bash $here/paired.sh $study"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Another process owns this run"; exit 1; }
mkdir -p "$out/code"
for file in run.py network.py inputs.py recover_test.py variants.py paired.py; do
    if [[ -f "$out/code/$file" ]]; then
        cmp -s "$here/$file" "$out/code/$file" || { echo "Changed source $file"; exit 1; }
    else
        cp "$here/$file" "$out/code/$file"
    fi
done
"$py" -u "$out/code/paired.py" "$study" --source "$src" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
