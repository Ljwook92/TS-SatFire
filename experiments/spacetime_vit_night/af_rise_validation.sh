#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
parent="$root/spacetime_vit_runs/ts4-night-window-2Jpdmb"
cnn=${BOUNDARY_TS4_RUN:-"$root/TS-SatFire/experiments/boundary_gpu/runs/interactive-19955644-rOh8hf/TS4"}
prep=${BOUNDARY_PREP:-"$root/boundary_runs/run-20261124-150401-KMbDKD"}
raw=${TS_SATFIRE_RAW_ROOT:-"$root/ts-satfire"}
py=${SATFIRE_PYTHON:-"$root/envs/boundary-gpu-v1/bin/python"}
if [[ $# -gt 0 ]]; then
  clean=$1
else
  clean=
  for candidate in "$root"/spacetime_vit_runs/ts4-clean-*; do
    [[ -s "$candidate/best.pt" && -s "$candidate/comparison.csv" && -f "$candidate/source" ]] || continue
    [[ "$(cat "$candidate/source")" -ef "$parent" ]] || continue
    if [[ -z "$clean" || "$candidate/best.pt" -nt "$clean/best.pt" ]]; then clean=$candidate; fi
  done
fi
for file in "$clean/best.pt" "$clean/split.csv" "$clean/source" "$cnn/best.pt" "$prep/code/train.py" "$prep/code/assets/windows.csv.gz"; do
  [[ -s "$file" ]] || { echo "Missing: $file" >&2; exit 2; }
done
[[ -d "$raw" && -d "$prep/cache" ]]
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch; print(torch.ones(1,device="cuda").item(), torch.cuda.get_device_name(0))'
out=$(mktemp -d "$clean/af-rise-val-XXXXXX")
echo "ViT: $clean"
echo "CNN: $cnn"
echo "Results: $out"
cp af_rise_validation.py "$out/"
git rev-parse HEAD > "$out/commit.txt"
"$py" "$out/af_rise_validation.py" --clean "$clean" --cnn "$cnn" --prep "$prep" --raw "$raw" --out "$out" 2>&1 | tee "$out/analysis.log"
