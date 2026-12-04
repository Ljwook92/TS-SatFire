# Temporal aggregation in the aligned wildfire model

This experiment extends the final model at commit `9cf2eb7`. For each input length it trains one ViT, then compares three ways of reducing the time dimension of the 3D U-Net bottleneck. The comparison uses all training and validation windows and all 24 spread test fires.

## Run on a CUDA node

From the repository root, run the following commands. The first checks the split and dates. The second starts training with the existing SatFire environment.

```bash
bash experiments/final_spread/run.sh --audit
bash experiments/final_spread/run.sh
```

The default runs TS 2, 4 and 6 in sequence. Append `--ts 4` to run all three methods for TS 4 alone. Allow about 35 GiB for the shared raster cache plus room for checkpoints. The launcher uses the existing `boundary-gpu-v1` environment, the raw TS-SatFire directory, and the split from `ts4-clean-Knkivi`. You can override `SATFIRE_ROOT`, `SATFIRE_PYTHON`, `CLEAN_TS4_RUN`, `TS_SATFIRE_ROOT` and `SATFIRE_EXPERIMENTS`.

The launcher prints a unique output directory. To resume, set `TEMPORAL_RUN` to that directory and repeat the same command with identical arguments. It checks the source snapshot and configuration, locks the output directory and restores optimizer state after the last complete epoch. Use a fresh directory for a new experiment.

## The single model change

Each day contributes a 128-channel feature grid at 64 × 64 resolution. The temporal operation happens before adding the projected ViT features. Each input to a learned projection occupies a separate channel block in the order below.

| Mode | Inputs | Projection | Added parameters |
|---|---|---|---:|
| mean | Mean over the TS days | None | 0 |
| mean_last | Mean, last day | 256 → 128 | 32,768 |
| mean_last_previous | Mean, last day, previous day | 384 → 128 | 49,152 |

Both new projections use a bias-free 1 × 1 convolution. The mean block starts as the identity. Every other weight starts at zero. The previous day enters directly. For TS 2 the mean and last day already determine the previous day, so the third block adds parameters but no independent information.

## Fixed training protocol

- The ViT and U-Net read the same consecutive input dates for each sample on a 256 × 256 grid. The two ViT streams receive eight day/night bands and D1–D5, with spectral differences relative to the first input day and running maxima within the window for BA. Only AF uses the additional ordinary convolutional refinement.
- The 3D encoder receives 19 FirePred variables, two previous-day FIRMS predictors and three boundary values. Cumulative fire records can precede the observation window. The boundary history modulates the full-resolution last-day skip. The other skip uses the last day. The 2D decoder receives AF and BA probabilities at full resolution. The ViT projection starts with standard deviation 0.001.
- Each TS uses a new ViT with 30 pretraining epochs. The three joint runs each start from a deep copy of that validation-selected checkpoint and the same initial shared U-Net weights. Each runs 20 epochs, with seed 4211, batch size 1, the original segmentation, boundary and auxiliary losses, and the same event order at each epoch.
- The model detects AF and BA on the last input day and predicts newly recorded pixels on the following day. No images from the target day enter prediction. Forecast issue times remain unverified, so interpret results retrospectively.
- Each method and length selects its spread checkpoint and cutoff on validation event-macro IoU. Selection across configurations uses 200 common validation windows. All choices are saved before test evaluation. AF and BA use a 0.5 cutoff and each jointly tuned ViT.

| TS | Train | Validation | Spread test |
|---:|---:|---:|---:|
| 2 | 1,615 | 252 | 792 |
| 4 | 1,408 | 226 | 730 |
| 6 | 1,208 | 200 | 668 |

## Read the results

`comparison.csv` reports spread event-macro IoU and F1 and their percentage-point differences from mean at the same TS. FP and FN differences are pixel counts. Compare methods on the same scope and cohort. `native` uses every eligible window for that TS. `common6` uses 668 matching fire-date pairs across all lengths. `growth` includes only positive target days. Daily scores are averaged within fires and then across fires. Two empty masks score 1.

`selection.json` records validation choices. `test_summary.csv` also includes AF and BA. `test_frames.csv` stores daily counts and `windows.csv` records input and target dates. Each TS has one vit directory and separate checkpoint and history directories for each mode. The runner checks that all three methods score the same fire-date pairs and reference pixel counts.

For a CPU integration test, run `check.py` with `--raw`, `--clean` and `--assets` pointing to the raw event directory, split directory and repository experiments directory. This exercises one real sample per split for every TS and mode. Those scores are only diagnostics.
