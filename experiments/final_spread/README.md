# Spatial fusion in the aligned wildfire model

This experiment tests the V3 spatial fusion gate on the final AF-refined ViT and boundary-gated spread U-Net. It branches from the temporal comparison at `e0d5880`. Run it in a separate checkout. It uses a new output directory and reads only the original data, split and repository assets.

## Run on a V100 compute node

From this checkout's root, use the existing SatFire environment. The first command checks the GPU and performs one forward, backward and AdamW step per arm using the same real training window. The temporary training weights and sample cache are discarded. Its memory figures are a check on this sample only.

```bash
bash experiments/final_spread/run.sh --ts 4 --temporal mean --probe
bash experiments/final_spread/run.sh --ts 4 --temporal mean
```

The second command runs the full experiment. It defaults to TS 4, mean aggregation, FP32, batch size 1, seed 4211, 30 epochs of shared ViT pretraining and 20 joint epochs per arm. It uses all 1,408 TS4 training windows, 226 validation windows and 730 spread test windows from 24 test fires. Allow about 35 GiB for the daily cache plus space for the model files. Check the printed GPU name and use a CUDA-enabled PyTorch build compatible with your GPU. Use `--audit` alone to check the data manifest without CUDA.

The launcher defaults to `/home/$USER/data/SatFire`, its `envs/boundary-gpu-v1/bin/python`, `ts-satfire` and `spacetime_vit_runs/ts4-clean-Knkivi`. Override these with SATFIRE_ROOT, SATFIRE_PYTHON, TS_SATFIRE_ROOT and CLEAN_TS4_RUN if needed. Assets default to the experiments directory in this checkout. An existing SATFIRE_EXPERIMENTS setting overrides it.

Each invocation prints an output path under `spacetime_vit_runs/final-fusion-*`. Set `FUSION_RUN` to the training output path and repeat the training command to resume after the last saved epoch. The launcher locks the folder, snapshots the source and checks configuration consistency. Use a new directory for any change to the data, settings or code.

## Controlled comparison

Both arms start with independent copies of the same validation-selected ViT and identical shared U-Net weights. They receive the same dates in the same order. Only the fusion at 64 × 64 changes. For each location, let U be the 128-channel temporal summary and V the projected 128-channel ViT features.

| Arm | Feature fusion | TS4 parameters with mean aggregation |
|---|---|---:|
| sum | U + V | 642,947 |
| spatial_gate | (2 − w) U + w V | 643,204 |

The gate computes w = 2 sigmoid(Conv1×1(concat(U,V))). Weights and bias start at zero, so w starts at 1 at every location. The 256 weights and one bias are the only new trainable parameters. One scalar per location applies to all 128 channels.

- The ViT retains 13 predictors, AF convolutional refinement and separate AF and BA heads. Both heads supply last-day probabilities to the full-resolution decoder. The 3D encoder retains 19 FirePred predictors, two hotspot predictors and B1–B3. The 256 × 256 boundary gate, 2D decoder, projection initialization and original losses stay fixed.
- Both arms keep the same temporal rule. Use `--temporal mean_last` or `--temporal mean_last_previous` in a separate run to test a different fixed rule. Other V3 options and boundary velocity are excluded. Use `--ts 2 4 6` for all lengths. Each length trains its own shared ViT.
- All inputs end on the issue day. Forecast issue times are unverified, so interpret results retrospectively. The time series and split come from the final aligned model.

## Interpret the output

Each arm selects its own checkpoint and threshold by validation event-macro IoU. For a single TS, the full validation set determines the winner. Across multiple lengths, selection uses 200 common validation windows. The program saves the choice in `selection.json` before test evaluation.

Read `validation_comparison.csv` and `comparison.csv` for validation and test results. Compare **native** rows for the full TS4 benchmark. **common6** restricts the comparison to dates shared with TS6 (668 test windows). **all** includes empty targets and **growth** requires at least one newly recorded pixel. A pair of empty masks scores 1. Daily IoU and F1 are averaged within each fire, then equally across fires. Deltas are spatial gate minus sum in percentage points for IoU/F1 and pixels for FP/FN. Positive IoU/F1 differences favor the gate. Lower FP/FN counts are better.

The runner checks identical event-date keys and target counts. See `test_summary.csv` for AF and BA results, `test_frames.csv` for per-date scores and `ts4/{vit,sum,spatial_gate}/history.csv` for losses, thresholds and running GPU memory peaks per stage. This is a single-seed comparison.

For a CPU integration check, run `check.py` with `--raw`, `--clean` and `--assets`. It tests real samples, identical initial predictions, gate gradients, both decoder branches, checkpoint restoration and paired reporting. Single-sample outputs are diagnostics only.
