# No D temporal projection on H100

This follow-up uses the existing TS2, TS4 and TS6 ViT8 checkpoints and 18 completed No D controls on the SatFire shared filesystem. It does not train a new ViT from scratch. Joint training fine-tunes the ViT. The only architecture change to each matched control is a bias-free, identity-initialized 128-to-128 convolution with a 1 × 1 kernel after averaging the deep encoder features over time.

From this repository root on an allocated H100 node, run

```bash
export SATFIRE_ROOT=/home/jlc3q/data/SatFire
PY="$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python"
SCRIPT="$PWD/experiments/projected19/projected19.py"
CUDA_VISIBLE_DEVICES="" "$PY" -u "$SCRIPT" --check &&
"$PY" -u "$SCRIPT" --jobs 3 --workers 2
```

Keep the two Python files together. The launcher checks the SHA-256 digest of d19_clean.py. It reads reference-inputs-v1, reference-yGqdtH, reference-qufIYk, the per-TS motion runs and reference-d19-native8-fixed05-v1 from the existing spacetime_vit_runs tree. The checkout alone does not contain these data or checkpoints.

Each length has six configurations (no gates, spatial only, boundary B3/B6, full B3/B6). The U-Net receives 19 main channels. Validation and testing use 0.5. The best validation macro IoU over 20 joint epochs selects the checkpoint. The first three jobs are boundary B6 for TS2, TS4 and TS6.

Outputs go to `$SATFIRE_ROOT/spacetime_vit_runs/reference-d19-native8-projected-fixed05-v1`. Rerun the same command to skip completed fits and resume from saved epochs. Use `"$PY" -u "$SCRIPT" --report` to summarize completed pairs while training. The final comparison.csv and per_fire.csv cover all source-order windows, growth windows, windows with a finite selected label, and one-day leads. The selected_finite sensitivity analysis uses archived date flags for the selected label bands in the 256 × 256 crop. Those flags do not affect training or selection. All-NaN dates cannot by themselves establish absence of fire.
