# Boundary history transfer pilot

Run from the repository root in a GPU allocation on the existing SatFire filesystem.

```bash
JOBS=2 WORKERS=2 bash experiments/projected19/transfer.sh swin 6
# Optional independent CNN pair, no FireViT
JOBS=2 WORKERS=2 bash experiments/projected19/transfer.sh unet 6
```

Each command runs the CPU identity/gradient checks, then a baseline and a B3-gated fit from scratch. Replace 6 with 2 4 6 for all lengths in sequence. JOBS controls concurrent fits, WORKERS controls data loaders per fit. The shell defaults to one fit at a time. On CUDA OOM use JOBS=1. Rerun the same command to resume from the last complete epoch. The launcher uses the existing boundary-gpu-v1 interpreter. If Swin imports are missing it installs MONAI, einops and torchinfo into a checkout-local .transfer-deps directory without changing PyTorch. Use SATFIRE_ROOT and SATFIRE_PY to override paths. Existing reference-yGqdtH (2, 4), reference-qufIYk (6) and reference-inputs-v1 are read only.

## Design

- Swin uses the TS-SatFire [SwinUNETR implementation](https://github.com/zhaoyutim/TS-SatFire/blob/da7573219967edfe17e317310b66fd8a913f4a2e/spatial_models/swinunetr/swinunetr.py#L238-L255) in legacy/. Feature width 36, three heads per stage chosen for this pilot, 1 x 2 x 2 patches and T x 4 x 4 windows. The main input has 8 daily VIIRS and 19 FirePred bands. The two-channel output uses the time-averaged foreground logit. This is a controlled transfer under our data and optimization protocol. Published benchmark scores are not controls.
- The optional CNN is the 19-channel 3D encoder and 2D decoder with temporal mean and last-day skips. It omits the separate FireViT, its probability maps and feature projection. The final decoder consumes 96 channels. The CNN and Swin have different inputs. Estimate changes within each pair.
- The gated arm uses three maps per historical observation, distance to the cumulative fire footprint, distance to newly recorded fire and the new record indicator. The frozen cache derives these from historical AF or AF plus perimeter records through the final input. Forecast-time availability of these records is assumed. The baseline receives no B3 features. This contrast measures the combined effect of historical maps and gating. It cannot isolate multiplication from information availability.
- The only gated path is the finest skip. A zero-initialized temporal projection produces H. Multiply the skip by 1 + tanh(H), broadcasting across the Swin time dimension or applying it to the CNN last-day skip. All shared weights have the same initialization. No D channels, FIRMS extras, detection loss, boundary loss or spatial fusion module.
- Both arms use seed 4211, batch 1, AdamW at 0.0001, weight decay 0.01, 20 epochs and eligible-pixel BCE plus soft Dice. The shared eligible mask excludes previously recorded fire. Selection uses highest validation event macro IoU at 0.5, earliest tie. Test threshold is also 0.5.
- Each TS uses its saved reference observation order and 24 test fires (806, 758 or 710 windows). source_order includes observation gaps and uses the existing finite-nonzero label convention. Empty prediction with empty target scores one. Also report growth windows, one-day leads and a sensitivity subset excluding entirely NaN selected target bands. Macro scores average windows within each event then average events.

Logs and checkpoints go under spacetime_vit_runs/transfer-{swin,unet}-b3-fixed05-v1/ts{T}/. comparison.csv has deltas in percentage points versus each backbone's own baseline. events.csv contains per-fire results. Each arm saves history.csv, best.pt, last.pt, selection.json, settings.json and test.csv. A run with one seed is exploratory.
