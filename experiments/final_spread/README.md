# Wind and aspect encoding in the final wildfire model

This branch isolates the direction features suggested in Wildfire V3. Its baseline is the aligned model at commit 9cf2eb7. Each run uses a single history length for the 13-predictor ViT, AF/BA outputs and boundary-gated spread U-Net. The default is TS4. All 34 predictors and three boundary values are represented.

| Input | scalar | vectors |
| --- | --- | --- |
| Observed wind | Speed and direction | −speed × sin(θ), −speed × cos(θ) |
| Aspect | Degrees | sin(θ), cos(θ) |
| Forecast wind | Speed and stored direction | −speed × sin(θ), −speed × cos(θ) |
| Daily U-Net channels | 24 | 25 |
| TS4 trainable parameters | 642,947 | 643,811 |

Angles are converted from degrees. The code converts native FirePred bands 4, 5, 11, 16 and 17 before bilinear reprojection. The other fields are shared, including nearest-neighbor land cover and the final B1–B3 channels. Missing or invalid values stay missing until train-only normalization. Calm wind gives two zeros even with missing direction.

**Forecast convention.** FirePred band 17 includes negative angles. V3 masks negative angles. This implementation accepts forecast angles in [−180, 360] and wraps negatives before the same V3 transform. Observed direction and aspect use [0, 360]. The observed formula assumes meteorological wind from north clockwise. Forecast orientation and quadrant information remain unverified. Treat the forecast pair as an encoding of the stored angle. Do not interpret the pair as verified geographic velocities. Forecast issuance times are also unverified, so scores are retrospective.

## Running on a single allocated GPU

Run these commands from the root of a separate checkout. The existing SatFire environment, clean split, source data and tracked experiment assets are required. The launcher supports SATFIRE_ROOT, SATFIRE_PYTHON, TS_SATFIRE_ROOT, CLEAN_TS4_RUN and SATFIRE_EXPERIMENTS.

```bash
bash experiments/final_spread/run.sh --ts 4 --audit
bash experiments/final_spread/run.sh --ts 4 --probe
bash experiments/final_spread/run.sh --ts 4
```

The probe runs one train, validation and test window in separate temporary experiment output, including concurrent updates for both arms. The probe's scores and weights are excluded from training. A full run creates a unique directory and prints its path. Use --ts 2 or --ts 6 for an independent aligned run.

### Optional reuse of a V100 fusion run

Pass --source with the **training** directory of a compatible fusion run at d7697b1 or 3f8549d. This reads its completed scalar cache without writing there. Keep that source directory available throughout the run. A compatible finished ViT is copied only if its seed, history length, training schedule, input assets and normalization match. Otherwise this experiment trains one shared ViT locally. Never use a fusion run as DIRECTION_RUN.

```bash
SOURCE=/home/$USER/data/SatFire/spacetime_vit_runs/final-fusion-ZGiAjy
bash experiments/final_spread/run.sh --ts 4 --source "$SOURCE" --probe
bash experiments/final_spread/run.sh --ts 4 --source "$SOURCE"
```

The parent prepares the shared disk cache once. With --source, only the six derived rasters per non-AF day are cached locally (1.5 MiB per day). Without --source, allow roughly 40 GiB of disk space. Both processes memory-map small groups of days and use batch size 1, zero loader workers and two CPU threads each. Per-arm peak process RSS and GPU peaks are logged. Monitor the scheduler's actual RAM usage on your node. Wall time depends on shared storage and GPU scheduling.

Resume by setting DIRECTION_RUN to the printed full direction run directory and repeating the same command, including --source if used. Append --sequential if the two workers compete for resources. The launcher locks the output, compares source snapshots and saves model and optimizer after each completed epoch. A failed training branch blocks test evaluation. To test the CPU workflow on small real samples, run check.py with --raw, --clean and --assets.

## Protocol and results

Both arms use the same validation-selected ViT after 30 pretraining epochs, seed 4211, matched initial shared parameters, ordinary AF convolutional refinement, deep temporal mean, additive ViT fusion, B1–B3 boundary gating and the same 2D decoder. The added cosine channel has one new kernel per output channel. All model weights are fine-tuned independently for 20 epochs per arm. The arms see the same event order. Spatial fusion gating, mixed event batches and boundary velocity are excluded.

| TS | Training | Validation | Spread test |
| --- | ---: | ---: | ---: |
| 2 | 1,615 | 252 | 792 |
| 4 | 1,408 | 226 | 730 |
| 6 | 1,208 | 200 | 668 |

Validation event-macro IoU chooses each checkpoint and threshold. The choice across arms is locked in selection.json before test scoring. Read validation_comparison.csv and comparison.csv. The native rows cover all dates for the requested TS. The common6 rows restrict evaluation to matched TS6 dates. All includes empty targets. Growth requires at least one new fire pixel. Empty prediction and empty target score 1. Daily scores are averaged within each event, then equally across events. Deltas are vectors minus scalar, in percentage points for IoU and F1 and pixel counts for FP and FN. The paired check verifies matching event-date keys and positive counts. Test summaries also include AF and BA from each joint model. This is a single-seed comparison of the combined encoding change.
