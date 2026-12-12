#!/usr/bin/env bash
set -euo pipefail
BASE=${SATFIRE_ROOT:-/home/jlc3q/data/SatFire}
export SATFIRE_ROOT="$BASE"
PY="$BASE/envs/boundary-gpu-v1/bin/python"
APP="$(cd "$(dirname "$0")" && pwd)/step2.py"
ROOT="$BASE/spacetime_vit_runs/firevibe-ts6-step2-val-v1/4211"
mkdir -p "$ROOT"
cd "$BASE"
exec 9>"$ROOT/queue.lock"
flock -n 9 || { echo "Step 2 is already running"; exit 1; }
exec > >(tee -a "$ROOT/queue.log") 2>&1
date
hostname
"$PY" -u "$APP" --check
arms=(local_both cls_mid cls_both)
pids=()
for arm in "${arms[@]}"; do
    "$PY" -u "$APP" --arm "$arm" --workers "${WORKERS:-2}" >>"$ROOT/$arm.log" 2>&1 &
    pids+=("$!")
    echo "Starting $arm $! $ROOT/$arm.log"
done
status=0
for i in "${!pids[@]}"; do
    arm=${arms[$i]}
    if wait "${pids[$i]}"; then
        echo "Finished $arm"
    else
        status=1
        tail -n 20 "$ROOT/$arm.log"
    fi
done
if ((status)); then exit 1; fi
"$PY" - "$ROOT" <<'PY'
import sys
from pathlib import Path
import pandas as pd
root=Path(sys.argv[1])
frames=[]
for arm in ('local_both','cls_mid','cls_both'):
    f=pd.read_csv(root/arm/'comparison.csv')
    assert f.arm.tolist()==[arm,arm] and f.cohort.tolist()==['all','growth']
    assert f.events.tolist()==[13,11] and f.windows.tolist()==[200,141]
    frames.append(f)
df=pd.concat(frames,ignore_index=True).sort_values(['cohort','arm'])
tmp=root/'comparison.tmp'
df.to_csv(tmp,index=False)
tmp.replace(root/'comparison.csv')
print(df.to_string(index=False))
print('PASS 3/3 validation only',root/'comparison.csv')
PY
