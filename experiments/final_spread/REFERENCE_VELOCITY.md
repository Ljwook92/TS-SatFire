# Boundary motion under the reference sampling protocol

Run in a GPU allocation from the repository root.

```bash
bash experiments/final_spread/reference_velocity.sh --ts 4
```

Use one length per invocation (2, 4 or 6). Start with TS4 for the earlier velocity comparison. Both arms follow [REFERENCE.md](REFERENCE.md), including the same detection sampling, spread windows, label handling and validation selection. The spread target is the next available observation. The calendar subset requires every date to be consecutive.

## What changes

Both arms use the same ViT initialization from the validation-selected pretraining epoch, AF and BA probabilities, spatial fusion, temporal mean, the boundary gate and 21 spread predictors. The full arm adds the original distance to the cumulative record, distance to new records and new-record indicator. Velocity adds three channels to both the main encoder and the history encoder. Their kernels start at zero. The experiment measures the combined contribution of the three motion channels in both paths.

For each pair of consecutive input dates, the previous exterior edge and newly recorded exterior pixels must belong to the same current 8-connected footprint. Match each new edge pixel to its nearest prior edge pixel in local projected coordinates. B4 is displacement magnitude per day, B5 and B6 are signed east and north components per day (km/day). B4 is derived from the components. These describe apparent motion in the record. They do not establish the physical rate of spread. The first input, gaps, unmatched spots and non-front pixels receive zero. No motion input uses the forecast target. Historical boundary records and cumulative thermal maxima can predate the input window.

## Training and reuse

The launcher shares the reference-inputs-v1 cache and writes a separate refmotion-* folder. If it finds one completed matching full arm under reference-*, it reads its ViT and full checkpoints and trains only velocity for 20 epochs. It checks code, seed, length, cache metadata, statistics and validation selections. It reevaluates both checkpoints on the current device. With no match it trains one shared ViT for 30 epochs and both arms independently for 20 epochs each. An incomplete match or multiple completed matches require waiting or choosing a source. Use --source /absolute/path/to/reference-run to require a specific completed run. Use --fresh to train all weights again. For resumption, set MOTION_RUN to the printed output path and repeat the same arguments. Keep the original checkpoint directory and inputs unchanged.

Run --audit for file counts without training. The shared cache requires about 40 GiB if absent. No dense velocity cache is written. The CPU tests run with python -m unittest test_reference_velocity test_reference from this directory.

## Reporting

Inspect ts4/selection.json, val_comparison.csv and test_comparison.csv. Differences are velocity minus full. Test tables report validation-selected and fixed 0.5 thresholds. The paired comparisons require identical event/date keys and reference counts. Use test_events.csv for per-fire changes and test_pairs.csv for date-level errors. Per-arm test_summary.csv includes AF and BA after joint training. Empty unions score one. The any_finite subset only checks for at least one finite AF or perimeter value. It cannot guarantee complete observations. The same test fires informed previous research decisions, so results are exploratory.
