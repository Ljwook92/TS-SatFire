# Full TS4 paired experiments

Run each study on its own allocated GPU from the repository root. The two arms of each study run concurrently by default.

```bash
# GPU 1
bash experiments/final_spread/paired.sh mixed

# GPU 2
bash experiments/final_spread/paired.sh velocity
```

The default source is `$HOME/data/SatFire/spacetime_vit_runs/final-fusion-ZGiAjy` on Hellbender under /home/$USER. Set `SATFIRE_ROOT` to change the project root or `PAIRED_SOURCE` to use a compatible completed TS4 fusion run. Keep the original cache, statistics, code, split, raw files and protocol assets at their original paths. The launcher uses the existing boundary-gpu-v1 environment. A missing or inconsistent source stops the run.

Use `--probe` for a disposable GPU training step per arm. Use `--sequential` to limit concurrency. To resume after an interruption, set `PAIRED_RUN` to the printed output directory and repeat the same study. A lock protects each run. Completed epochs are restored with optimizer state. Each study writes its own code snapshot and results. The original cache and ViT weights are read-only.

## Fixed model and protocol

Both arms start with the same validation-selected ViT from 30 pretraining epochs, fresh U-Net weights and seed 4211. They fine-tune the ViT and U-Net together for 20 epochs. Both use 13 ViT predictors, 21 spread predictors, B1–B3, the boundary history gate, temporal mean, spatial fusion and last-day AF/BA probabilities. Directions remain scalar. Forecast issue times are unverified, so this is a retrospective benchmark.

The AF, BA and spread inputs cover the same four days. Of 104 training events, 102 yield the 1,408 eligible TS4 windows. All 226 validation windows from 13 fires select each checkpoint and threshold by event-macro IoU. The preferred arm is frozen in selection.json before test inference. The test set has previously informed model development, so these comparisons are exploratory.

## Mixed event batches

The ordered control processes contiguous windows in shuffled event order. A batch can cross an event boundary. The mixed arm uses up to four active fires and takes the next date from each. Exhausted streams are replaced before the next batch. Both arms use each window once per epoch with identical batch sizes at each step, including partial batches. The schedules have 7,229 updates each across 20 epochs. Compare mixed with ordered, since the earlier batch-one run had many more updates.

## Boundary velocity

Both arms use batch size one and 28,160 updates. The velocity arm appends three channels to the main 3D encoder and the boundary history encoder. At newly recorded exterior edge pixels, use the nearest prior outer edge within the same current 8-connected fire component. Compute distance, eastward displacement and northward displacement in a local azimuthal equidistant projection, expressed in km/day. Fill interior holes for edge detection. Isolated new components, locations without a prior match, other pixels and the first input day receive zeros. Only the three consecutive pairs inside the four input days contribute. The underlying cumulative fire record retains earlier observations as in B1–B3.

These features describe changes in recorded extent. Reporting gaps, pixel size and observation timing can distort apparent speed. Zero also denotes unavailable motion. The additional kernels start at zero, preserving the initial control prediction. Parameter counts are 643,204 and 647,092.

## Reading results

Compare the treatment with its own control using val_summary.csv and test_summary.csv. IoU and F1 first average dates within fires, then give each fire equal weight. A pair of empty masks scores one. Differences in IoU and F1 are percentage points. Inspect the separate FP and FN counts, event tables and date-level frames.

- **all** retains all 24 fires and 730 spread targets under the existing reference convention. A zero indicates no newly recorded pixel and may reflect missing observations.
- **growth** retains 551 targets with recorded growth across 21 fires.
- **any_finite** is a sensitivity analysis using target dates with at least one finite AF or perimeter value in the crop. The current data yield 626 windows across 22 fires. This check cannot establish complete label coverage.
- AF and BA use separate task-specific keys. BA excludes candidate dates without any valid reference pixels from BA scoring only. See detection_coverage.csv and spread_coverage.csv.

To run the CPU unit tests from this directory, use `python -m unittest -v test_paired`.
