#!/usr/bin/env bash
# Execute inside the allocated session. Pass the previous output as argument 3 to resume.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=${1:?Pass the original nextday-afba forecast run}
variant=${2:-auto}
py=${SATFIRE_PYTHON:-/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python}
args=()
if [[ "$variant" == auto ]]; then
    shopt -s nullglob
    completed=()
    for file in "$ref"/ts4-kriging-equal-area-*/retrained-minus6-*/comparison.csv; do
        completed+=("$(dirname "$file")")
    done
    if (( ${#completed[@]} != 1 )); then
        echo "Found ${#completed[@]} completed minus-six runs. Pass one completed run directory as argument 2, or 'full' for the original inputs." >&2
        exit 2
    fi
    variant=${completed[0]}
fi
if [[ "$variant" != full ]]; then
    [[ -f "$variant/comparison.csv" ]] || { echo "Reduced training is incomplete: $variant" >&2; exit 2; }
    args+=(--minus-six "$variant")
fi
"$py" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0))'
out=${3:-$(mktemp -d "$ref/boundary-fusion-XXXXXX")}
mkdir -p "$out"
echo "TS-SatFire output: $out"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" "$here/experiment.py" "$ref" "$out" "${args[@]}" 2>&1 | tee -a "$out/train.log"
