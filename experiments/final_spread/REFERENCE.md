# Joint wildfire model with TS-SatFire sampling

Run from the repository root on the SatFire GPU allocation.

```bash
bash experiments/final_spread/reference.sh --audit
bash experiments/final_spread/reference.sh --ts 2 4 6
```

Each length gets its own ViT (30 epochs) and joint model (20 epochs). The default full model uses 13 ViT predictors, 21 spread predictors, three boundary values, temporal mean, the boundary gate and spatial fusion. The same length and observation indices feed both branches for each forecast. The decoder concatenates 64 upsampled channels, 32 gated skip channels and two last-input ViT probabilities (AF, BA). It never looks up separately scored detection windows. Missing BA supervision skips its loss. The predicted BA channel stays in the decoder. Historical boundary values and the eligibility mask require fire records through the input cutoff.

## Sampling

See the [upstream detection loop](https://github.com/zhaoyutim/TS-SatFire/blob/da7573219967edfe17e317310b66fd8a913f4a2e/satimg_dataset_processor/satimg_dataset_processor.py#L43-L51), [spread loop](https://github.com/zhaoyutim/TS-SatFire/blob/da7573219967edfe17e317310b66fd8a913f4a2e/satimg_dataset_processor/satimg_dataset_processor.py#L170-L177) and [paper](https://doi.org/10.1038/s41597-025-06271-3).

- The development lists assign 125 fires to training and 13 to validation. Event 24332700 has no daily imagery in the inspected archive. The 17 AF and 24 BA test fires have separate roles. Three AF fires have known development overlap. Check af_overlap.csv and the without_known_overlap sensitivity.
- Detection uses stride 1 in development and stride TS at test time. Every incomplete tail shifts to the final full window, retaining repeats. Short development events preserve the upstream Python negative indices. All slots are scored retrospectively using bidirectional attention, so earlier slots may see later observations within the block. BA thermal maxima are cumulative through each input date.
- Spread uses stride 1 and requires an observed target after the input window. For target index k, both branches read indices k-TS through k-1. Only the spread loss and scoring read the target mask at k. Source order can span calendar gaps.

| TS | AF test windows / slots | BA test windows / slots | Spread train / val / test | Fully consecutive test | One-day lead test |
|---|---|---|---|---|---|
| 2 | 85 / 170 | 432 / 864 | 2006 / 252 / 806 | 792 | 799 |
| 4 | 51 / 204 | 223 / 892 | 1759 / 226 / 758 | 730 | 751 |
| 6 | 34 / 204 | 153 / 918 | 1519 / 200 / 710 | 668 | 703 |

## Label and score conventions

This experiment reproduces file sampling while retaining project training and metrics. Development perimeter polygons define BA foreground on annotated days, with the rest treated as background. Unannotated days give no BA loss. Test BA uses the event selector and valid mask. In source_slots a fully masked slot scores 1 under the empty-union convention. Also report valid_slots, which excludes them. For detection the summary windows column counts slots including repeats. Compare pretrain and joint on identical slots.

Spread uses finite, nonzero fire records and excludes previously recorded pixels. Treating NaN as true in the upstream logical OR collapses subsequent growth on this archive. Inspect literal_new and finite_new in the cache label_audit.csv. Missing records can produce empty targets and do not establish absence of actual growth. Spread results include source_order, calendar (all consecutive), lead_1day (last gap only), and growth subsets. Scores average within fires then across fires. Report the fixed 0.5 and validation-selected thresholds separately.

## Storage and restart

The launcher prints a fresh output directory. Resume with REFERENCE_RUN set to that directory and the same arguments. It checks the code snapshot and configuration and restores completed epochs. Separate runs can share REFERENCE_CACHE under spacetime_vit_runs. Allow about 40 GiB and keep raw data unchanged. Use --prepare-only to populate the cache. Inspect counts.csv, detection_windows.csv, spread_windows.csv, results.csv and per-arm spread_frames.csv. Use --seed to repeat an experiment. Optional controls are available via --arms full no_boundary_gate no_spatial_gate no_features no_probabilities. The defaults run only full.
