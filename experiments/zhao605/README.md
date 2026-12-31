# ViBE-Net TS6 paired mask evaluation

Run on the original GPU cluster with the unchanged ~/Zhao605/protocol.py
from the training archive (override its directory via ZHAO605_CODE), existing
reference inputs, cropped data and five finished Zhao605 spread runs.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    "$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python" -u evaluate.py --workers 2

Loads the same five validation-selected best.pt files, 4211 through 4215.
No training or threshold tuning. Each test window is loaded once and scored
twice per seed from a single probability map. Masked uses the original eligible
region. Unmasked scores all 256 x 256 pixels including past fire. Both use
sigmoid and threshold 0.5. Empty prediction with empty ground truth scores 1.
Average window scores within each fire, then average the 24 fires equally.
Pooled scores sum counts across all 710 windows per seed. Only this test
scoring rule follows [Zhao et al.](https://github.com/zhaoyutim/TS-SatFire/blob/14a3d2a4ff8063fb98ac72bbf049b5db1e0922d4/run_spatial_temp_model_pred.py#L319-L364).
The training loss and validation selection still used the prior-fire mask.

Each run creates a unique vibe-net-zhao605-unmasked-* directory in
spacetime_vit_runs. Check reproduction.csv for masked count changes against
archived test.csv before interpreting results. Use paired reruns for the
difference. by_window.csv scores are fractions. by_seed.csv and summary.csv
report percent, percentage-point changes, and pixel counts. The fp difference
is the number of positives predicted over previously recorded fire pixels
summed across windows. Standard deviations use ddof=1 across seeds.
