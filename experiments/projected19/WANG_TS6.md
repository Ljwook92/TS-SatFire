# TS6 next-observation spread on TS-SatFire

This experiment adapts the ConvLSTM and Patchwise-ConvLSTM families from [Wang et al. (2026)](https://doi.org/10.1080/15481603.2026.2753383) to the existing TS6 protocol. The [authors' dataset repository](https://github.com/2993178781/california-wildfire-spread-dataset) describes their California benchmark. We implemented the architectures from the paper. We did not use author training code, pretrained weights or California samples. Treat these as reimplementations. The task, data, training objective and model details differ from the California experiment.

## Run on an allocated Hellbender GPU

Use a separate checkout. The script reads the existing project cache and frozen run snapshots. It never launches a new ViT fit.

```bash
cd /home/jlc3q/data/SatFire
git clone --depth 1 --single-branch -b codex/wang-ts6 https://github.com/Ljwook92/TS-SatFire.git TS-SatFire-wang-ts6
PY="$PWD/envs/boundary-gpu-v1/bin/python"
RUN="$PWD/TS-SatFire-wang-ts6/experiments/projected19/wang_ts6.py"
"$PY" -u "$RUN" --ts 6 --inputs wang5 --check &&
"$PY" -u "$RUN" --ts 6 --inputs wang5 --jobs 2 --workers 2
```

The preflight checks the cache, code, event/date labels, prior Mean results, one sample per split, gradients on crops and local attention against explicit softmax. The parent computes training-only statistics before starting the two child processes. Each model uses two data-loading workers. Run the same Python command to resume from the last completed epoch. Reduce to `--jobs 1` if needed. The schedule and model directories are locked. Each child writes a progress line every 250 steps and saves its own best weights, optimizer checkpoint, history, selection and per-window test counts.

```bash
R=/home/jlc3q/data/SatFire/spacetime_vit_runs/wang-wang5-fixed05-v1/ts6
tail -n 4 -F "$R/convlstm.log" "$R/patchwise.log"
# After both runs finish
cat "$R/comparison.csv"
```

Use `--report` in place of the training flags to rebuild comparison.csv and events.csv. Delta columns subtract the named control in percentage points. The Mean row is the existing ViT8 + U19 + B3 (epoch 16). Required directories under `$SATFIRE_ROOT/spacetime_vit_runs` (default project root /home/jlc3q/data/SatFire) are `reference-qufIYk`, `reference-inputs-v1` and `reference-d19-native8-fixed05-v1/ts6/boundary_b3/no_d`. Do not copy just the entry point without its sibling modules.

## Inputs and implementation choices

* Default `wang5` uses the TS-SatFire active-fire channel, NDVI and observed wind fields. For each input day, B is the union of AF hits strictly before that observation since event start. N is the current AF mask minus B. U retains positive NDVI outside B and N. Scale U to [0,1] using the training maximum and zero floor. The AF history can precede the six input frames. Missing AF yields no detection. Missing NDVI yields zero U.
* Convert the archived speed and direction to east and north components assuming meteorological degrees from north, using minus speed times sine and cosine respectively. These are proxies for Wang's ERA5-Land wind channels. Standardize by component across unique training input scenes, with missing wind set to zero after scaling. No target-day raster enters predictors.
* Optional `--inputs direct31` uses the existing No D loader and concatenates 19 environmental channels, eight daily VIIRS channels and four running thermal maxima. Replace wang5 with direct31 in both Python commands. The output directory becomes `wang-direct31-fixed05-v1/ts6`. This checks a different input design. Neither recurrent model has a ViT, AF/BA auxiliary heads or a B3 skip gate.
* The two models share the same initial 32/64-channel recurrent layers and decoder. We use 3x3 recurrent kernels, channel-wise peepholes and a 3x3 convolution to 32 channels, ReLU and 1x1 output. For Patchwise, we apply a learned scalar score and 64 sigmoid gates via 1x1 convolutions on the final hidden map. Each output is a weighted sum of gated features over the in-bounds portion of its centered 7x7 neighborhood, using softmax over bounded scores. This fixes one of Wang's reported footprints in advance. The decoder and score functions are implementation choices. Parameter counts for wang5 are 282,977 and 287,202.

## Matched protocol

Use the original source-order TS6 windows, including date gaps, and 256x256 grids. The split has 1,519 train, 200 validation and 710 test windows. Read the same archived new-pixel labels, eligibility masks and boundary ownership. Optimize the reference eligible BCE + soft Dice and boundary loss from scratch. The ViT-specific detection loss applies only to the existing Mean comparator. Use seed 4211, shuffled fires with ordered observations, batch size 1, AdamW with spread learning rate 0.0001 and weight decay 0.01, gradient clipping at 1 and 20 epochs.

Select the earliest best validation event-macro IoU at 0.5. Test at 0.5 using the same evaluation function. Verify per-window TP + FN against the frozen target inventory (43,926 positives). Report source_order (24 fires, 710 windows) and source_order_growth (21 fires, 534 windows). Macro metrics average windows within each fire and then average fires, with a score of one for empty prediction and empty target. Pooled scores use aggregate counts. Compare the two recurrent models within one input mode to isolate the attention change. The Mean comparison includes input representation and supervision differences.
