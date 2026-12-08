# FireViBE adaptation for the Next Day Wildfire Spread benchmark

Use Python 3.11+, PyTorch 2.3+, NumPy, SciPy and scikit-learn. No TensorFlow dependency, external observations, or pretrained weights. Run from this directory. DATA points to the directory containing all 19 original, uncompressed next_day_wildfire_spread_*.tfrecord files. The reader expects the fixed 13-float-grid layout in the original release. It checks field names, structure and counts but does not check TFRecord CRCs.

```bash
DATA="$HOME/Downloads/archive"
python ndws.py "$DATA"
python train.py --data "$DATA" --check --workers 0
python train.py --data "$DATA" --arm both --seed 4211 --pretrain 10 --epochs 20 --batch 16 --workers 2
```

Choose one arm per run. Use --arm unet for the 2D U-Net, gate for its proximity gate, vit for ViT fusion alone, and both for ViT plus gate. All receive the same 12 source channels. Use --pretrain 0 to disable pretraining while retaining joint auxiliary supervision in ViT arms. The default output is ndws_runs/train/ARM-SEED. For another configuration or after interruption, choose a fresh --out directory. Existing directories are protected. No automatic resume. The --smoke option instead uses 64 training and 16 validation tiles for a short pipeline check, skipping test evaluation.

## Run four models on a single GPU

Run in an allocated GPU shell. Set DATA to the directory containing the existing 19 uncompressed TFRecords. The launcher respects the scheduler's CUDA device mapping. It starts four training processes on the first visible GPU with two data loader workers per process by default. No observations are downloaded.

```bash
cd /home/jlc3q/data/SatFire/TS-SatFire-NDWS/experiments/ndws
BASE=/home/jlc3q/data/SatFire
PY="$BASE/envs/boundary-gpu-v1/bin/python"
DATA="$BASE/ndws"
ROOT="$BASE/spacetime_vit_runs/firevibe-ndws-$(date +%Y%m%d-%H%M%S)"
echo "$ROOT"
"$PY" -u run_four.py --data "$DATA" --out "$ROOT" --check &&
"$PY" -u run_four.py --data "$DATA" --out "$ROOT" --batch 16 --workers 2 --seed 4211
```

The parallel check runs forward and backward passes without saving checkpoints. Use a new output path for every launch. The two ViT arms each run 10 pretraining epochs. All four arms then run 20 forecast epochs each, resetting the training sampler at the start of forecasting so all arms receive the same order. The two U-Net arms begin forecasting immediately. To reduce resource use lower --workers or --batch in both commands.

Use the printed ROOT in a second shell. Run `tail -n 4 -F "$ROOT"/*.log` for live logs and `cat "$ROOT/comparison.csv"` for the 24 final rows (four arms, three evaluation regions and two thresholds). Per-arm checkpoints and metrics are under `$ROOT/train/ARM-SEED/`. The launcher reports a nonzero exit status if any arm fails. The separate `--smoke` mode allows CPU testing and only writes validation results to `smoke_val.csv`.

## Design

The input is 11 training-standardized environmental grids plus the day-t MODIS active-fire mask. Known fire, known nonfire and unknown are 1, 0 and −1. The model never receives day t+1 as input. An optional gate uses exp(−distance / 4) from the nearest observed active pixel at t in 1 km pixels. Unknown pixels and tiles without observed fire have a zero proximity input. This 2D gate modulates the highest resolution skip with 1 + tanh(H). There is no multiday history, BA supervision, spatial fusion gate or explicit boundary loss. The 4-pixel scale is a pilot setting.

A spatial ViT uses 4×4 patches, 32 features and two blocks. Each of its two auxiliary heads forecasts next-day activity conditional on today's state. One learns on known active locations and the other on known inactive locations. Both include positive and negative examples. The valid-region probability maps feed the last decoder block. A 1×1 projection of the 16×16 latent grid is added to the U-Net bottleneck. The model fine-tunes jointly with BCE + soft Dice on the final forecast and 0.25 times the average auxiliary loss. Auxiliary targets are derived from the same next-day label as the main forecast. This tests a factorization of forecasting, not AF/BA detection pretraining.

## Evaluation

Use the supplied train/eval/test split. Unknown targets are excluded. Unknown inputs at t remain eligible for the main forecast when t+1 is known. Exclude them from conditional losses and subgroup metrics. Select checkpoints by validation average precision (AP). Choose the additional decision threshold by validation F1 and apply it unchanged to all test regions. Report both AP and trapezoidal PR-AUC, pooled pixel F1, IoU, precision, recall and counts. The new_active region contains all initially inactive pixels, including negatives. It measures newly observed activity and cannot establish first burning. The persistent region contains all initially active pixels. Neither is directly comparable to the TS-SatFire event macro score.

Source definitions are available in [Google Research constants](https://github.com/google-research/google-research/blob/master/simulation_research/next_day_wildfire_spread/constants.py). The included audit.txt records the transition counts across the local release. Values count pixel observations, not distinct geographic locations.

