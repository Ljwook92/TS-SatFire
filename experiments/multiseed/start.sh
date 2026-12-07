#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
group=${1:-}
case "$group" in
  h100) gpu=H100 ;;
  l40s) gpu=L40S ;;
  *) echo 'Use bash start.sh h100|l40s' >&2; exit 2 ;;
esac
: "${SLURM_JOB_ID:?Run in the allocated GPU terminal}"
nvidia-smi -L | grep -i "$gpu" || { echo "Expected $gpu here"; exit 1; }
socket="firevibe-$SLURM_JOB_ID-$group"
tmux -L "$socket" new-session -d -s "$group" -c "$PWD" "bash run.sh $group"
echo "Detached session. Attach with tmux -L $socket attach -t $group"
echo "Log: ${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}/spacetime_vit_runs/firevibe-ts6-seeds-v1/$group.log"
