# ViBE-Net TS6 full-image spread training

From experiments/zhao605 in this branch on the existing SatFire cluster:

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY="$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python"
    "$PY" -u fullpixel.py all --jobs 2 --workers 2
    "$PY" -u fullpixel.py report

Requires evaluate.py from this branch and the unchanged ~/Zhao605/protocol.py
(set ZHAO605_CODE to its directory if moved). Reuses the original reference
snapshot, crops, cache and manifests. For every seed 4211–4215 the script
checks the original spread settings, ViT8 training history, selected epoch
and checksum in vibe-net-zhao605-v1/<seed>/ts6/vit8. It initializes the
corresponding ViT from best.pt and trains a fresh spread model with ViT
fine-tuning. No pretraining is run and no old spread weights are loaded.

The spread BCE and Dice loss, validation macro IoU, and test metrics use all
65,536 pixels per window. Prior detections remain negatives under the original
new-spread target. Boundary history, the localized auxiliary boundary loss and
AF/BA supervision retain their original definitions. Validation selects the
best of 20 epochs at 0.5. The test set has 710 windows across 24 events.
This changes spread eligibility only and does not replicate Zhao training.

The all command includes check. Run check separately for CPU preflight.
Jobs share the visible GPU by default. Use --jobs 5 for five concurrent runs
if memory and CPU allocation allow, or reduce concurrency after an OOM.
Each job uses --workers loader processes. Rerun all to resume saved epochs and
skip completed seeds. Do not run overlapping queues on the same output root.

Outputs under spacetime_vit_runs/vibe-net-zhao605-fullpixel-v1:
<seed>.log, <seed>/ts6/spread/{history.csv,best.pt,last.pt,selection.json,test.csv},
seeds.csv and summary.csv. Per-window CSV scores are fractions. Final scores
are percentages with sample SD across five seeds. Pixel counts are summed
across windows per seed before summarizing.
