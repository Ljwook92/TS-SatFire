# TS4 ViT projection initialization

Run from the TS-SatFire checkout on an allocated GPU. The first argument is
the completed direct-input study. Its configuration points to the width32 run.

```bash
REF=/home/jlc3q/data/SatFire/spacetime_vit_runs/ts4-clean-Knkivi/nextday-afba-qkM1L1
OLD="$REF/ts4-direct-inputs-Xiz3Xv"
bash experiments/joint_spread/projection_study.sh "$OLD"
```

The launcher prints a new run directory and saves a code snapshot and train.log.
To resume from completed epochs, supply that directory as the second argument.

```bash
bash experiments/joint_spread/projection_study.sh "$OLD" "$RUN"
```

## Comparison

For each of A_width32 and HM_both, replay the archived best checkpoint (std001,
normal with standard deviation 0.001) and train three alternatives sequentially.
The alternatives start from the same pretrained TS4 ViT and seeded U-Net as
the original runs. Only the weight of the 64-to-128 channel projection changes.
The bias starts at zero. The script checks a hash of the remaining initial
state within each architecture. std01 uses standard deviation 0.01. Both
Xavier distributions use gain 1. Batch size 1, seed 4211, 20 epochs, AdamW and
the validation threshold search match the width study.

- selection.json records the best validation epoch and threshold of each arm and
  the overall and per-architecture validation choices before official scoring.
- test_summary.csv and test_events.csv report event averages of daily IoU/F1
  and pixel counts. Pooled scores in the summary use aggregate pixel counts.
  The official cohorts are 24 fires/730 dates and 21 fires/551 growth dates.
  The suffix _at_CNN_area fixes the daily count to the archived CNN prediction.
- test_deltas.csv compares each initialization with its architecture's replayed
  std001 control. Positive IoU/F1 changes are in percentage points. Negative
  FP/FN changes mean fewer errors. test_baseline_replay_delta.csv records
  replay minus archive for each control and day, including numerical drift.
- val_ablation_deltas.csv reports intact minus disabled projection at the
  same validation-selected threshold and again at matched CNN area.
  The HM direct probability path and boundary gate remain enabled.
  Disabling a branch measures sensitivity of a trained model. It does not
  estimate performance after retraining without that branch.

## Signal diagnostics

Three deterministic training windows from different fires represent zero,
median positive and near-95th-percentile positive growth. Per-arm signals.csv
is updated during training. Merged signals.csv and signal_medians.csv are
written after validation. Archived runs have a seeded reconstruction at init
and their actual best checkpoint only. New runs also have probes after updates
1, 10 and 100 of epoch 1 and after every epoch. Best snapshots use -1 in
updates_in_epoch. No probe updates any weights or optimizer state.

- before, after, environment and merged are ViT features, their projection,
  the temporally averaged U-Net branch and their sum. rms_ratio divides
  projected RMS by U-Net RMS. Values near one are not an optimization target.
- grad_* columns give L2 norms before clipping for spread loss (including
  the boundary loss) and total loss (with AF/BA supervision). The contribution
  via maps is the norm of the spread gradient vector minus the vector via
  the projection, evaluated at the ViT patch weights.
- gate_* describes the 256-resolution multiplier 1 + tanh(history), including
  percentiles and fraction outside [0.05, 1.95].

Official results are exploratory given prior inspections. The three diagnostic
windows and the single seed cannot establish generalization on their own.
