# Aligned ViT and boundary-gated spread U-Net

Run from the TS-SatFire checkout on a CUDA compute node with the existing SatFire data and boundary-gpu-v1 environment.

```bash
bash experiments/final_spread/run.sh
```

Each run prints a new output directory. To resume, set FINAL_RUN to that directory and repeat the command. The launcher preserves a source snapshot, saves optimizer state after each epoch and refuses concurrent writers. Use a new directory after changing code or inputs. Allow approximately 35 GiB for the shared daily raster cache. The launcher accepts SATFIRE_ROOT, SATFIRE_PYTHON, CLEAN_TS4_RUN, TS_SATFIRE_ROOT and SATFIRE_EXPERIMENTS overrides. The clean run provides the incident split only. The tracked date manifest supplies window keys and expected target counts. Boundary history, eligibility, loss groups and targets are rebuilt from the raw records. No old model weights or archived predictions are loaded.

## One model family

Each of TS 2, 4 and 6 starts with a new ViT. Both streams and the spread encoder use one list of consecutive dates per sample. AF/BA predict the last input day. The spread label is the next day's newly recorded fire. No target-day imagery enters the model. The input uses a 256 × 256 crop.

- The ViT receives eight day/night bands and D1–D5. The five spectral differences use the first input day as the reference. The BA stream uses running maxima within the window. The AF branch uses ordinary convolutional refinement.
- The spread encoder receives all 19 FirePred variables, D6–D7 and the three boundary values. D6–D7 use the previous day's FIRMS reports. B1–B3 use cumulative records through the observation day, distance to the newest records and the new-record indicator. This prior state can carry information from before the window. No additional legacy CNN features enter the encoder.
- The encoder averages deep features over time, adds the projected ViT features and uses the last-day skips with a full-resolution boundary gate. The last decoder also receives predicted AF and BA probabilities. The ViT projection starts at mean zero and standard deviation 0.001.
- Forecast issue timestamps are unverified. Interpret scores as retrospective results with recorded boundaries available through the issue day.

## Training and reporting

Pretrain AF/BA on the same issue dates used for spread. Jointly fine-tune all weights for spread. Defaults are 30 pretraining and 20 joint epochs, batch size 1 and seed 4211. The ViT uses a fixed 0.5 detection cutoff. The validation event-macro spread IoU selects the checkpoint and cutoff separately for each length. Rank the three locked choices on 200 common validation dates before scoring test data. All final task scores use the joint checkpoint.

| TS | Training | Validation | Spread test |
|---:|---:|---:|---:|
| 2 | 1615 | 252 | 792 |
| 4 | 1408 | 226 | 730 |
| 6 | 1208 | 200 | 668 |

The test summary contains event-macro IoU and F1. Each fire has equal weight after averaging its daily scores. Two empty masks score 1. Growth includes only days with positive spread targets. Native spread results use each length's eligible dates. Common6 results use the same 668 fire-date pairs. The independent detection benchmarks cover 85 AF and 699 BA observations using shared end dates. These reference labels cover different events from one another.

Use selection.json for the validation choice, test_summary.csv for aggregated metrics, test_frames.csv for per-date counts and windows.csv for input dates. The check.py integration test exercises both training stages, saved states, evaluation and reporting on a small sample of real data. Its scores are only diagnostics.
