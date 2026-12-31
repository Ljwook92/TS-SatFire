# ViBE-Net TS=6

Run train.py with the original HPC reference-inputs-v1 cache, reference-qufIYk code and windows, and native eight-band ViT checkpoints from reference-d19-native8-fixed05-v1 and firevibe-ts6-seeds-v1. d19_clean.py is the original model helper. Do not launch it separately.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY=$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python
    "$PY" -u train.py check
    "$PY" -u train.py all --jobs 5 --workers 2
    "$PY" -u train.py report

Use --masked on each command to retain the original prior-fire constraint instead. Outputs live in separate vibe-net-ts6-env-nan0-{fullpixel,masked}-v1 directories under spacetime_vit_runs. Repeating all resumes from the last saved epoch and skips completed fits.

Only the 19 environmental channels change preprocessing. NaNs become raw zeros in both training moments (original 8-pixel sampling stride, 124 training fires) and input windows. The original alignment, VIIRS, B3 and targets stay fixed. The default includes every pixel in spread loss, validation and testing. AF/BA label validity and the auxiliary boundary term remain intact. Each seed (4211–4215) starts from its own saved ViT weights and fine-tunes jointly for 20 epochs. Highest validation event macro IoU selects the checkpoint at threshold 0.5. Test metrics are percentages with sample SD across seeds.
