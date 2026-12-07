#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
arm=${1:-}
case "$arm" in
  af_only|ba_only) ;;
  *) echo 'Use bash single.sh af_only|ba_only [run]' >&2; exit 2 ;;
esac
root=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
py=${SATFIRE_PY:-$root/envs/boundary-gpu-v1/bin/python}
out="$root/spacetime_vit_runs/firevibe-ts6-single-v1"
mkdir -p "$out"
if [[ ${2:-} == run ]]; then
  exec > >(tee -a "$out/$arm.log") 2>&1
  date
  hostname
  echo "Slurm job ${SLURM_JOB_ID:-unknown}"
  CUDA_VISIBLE_DEVICES="" "$py" -u single_task.py "$arm" --check
  exec "$py" -u single_task.py "$arm" --jobs "${JOBS:-2}" --workers "${WORKERS:-2}"
fi
: "${SLURM_JOB_ID:?Run in the allocated GPU terminal}"
nvidia-smi -L
socket="fv-single-$SLURM_JOB_ID-$arm"
tmux -L "$socket" new-session -d -s "$arm" -c "$PWD" "bash single.sh $arm run"
echo "Attach with tmux -L $socket attach -t $arm"
echo "Log: $out/$arm.log"
