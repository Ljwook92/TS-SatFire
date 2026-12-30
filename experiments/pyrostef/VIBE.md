# ViBE-Net on the reconstructed PyroSTEF experiment

On an allocated Hellbender GPU in experiments/pyrostef, run `bash vibe.sh start`. This reads the previous PyroSTEF outputs and writes to a separate directory. No PyroSTEF training is invoked. Leave at least 30 GiB of free disk for the frame cache and checkpoints. Use `bash vibe.sh report` for current results. Repeat start after an interruption. Completed stages and seeds are skipped. Incomplete event caches are rebuilt and training resumes from saved epochs. Only use one training launcher per output directory.

The launcher assumes the same environment and PYRO_OUT as run.sh. Keep the original manifest, root.txt, audit.csv, ready.sha256, normalization file and PyroSTEF checkout. VIBE_D19 points to the directory containing d19_clean.py in TS-SatFire-Ablation13/experiments/multiseed. VIBE_CODE points to the archived reference-qufIYk/code directory. These dependencies are checked by content digest. Set VIBE_OUT to a new directory if changing the code. The original data split and all model outputs remain local.

Steps can also be run individually in order:

    bash vibe.sh prepare
    bash vibe.sh smoke
    bash vibe.sh seed 7
    bash vibe.sh all
    bash vibe.sh report

The shared manifest fixes 936 train, 128 validation and 561 test windows. Each target comes from PyroSTEF build_label and is checked against a separate central-crop mask difference. The 256 by 256 region is scored in full. All six inputs precede the label. Statistics use unique training input frames only. Time-cumulative thermal peaks and boundary history use observations available through each input date, including earlier dates in the same fire. No future masks enter predictors.

This comparison matches windows, spread targets and scoring. ViBE-Net retains its own 19 environmental channels, AF/BA supervision, event-specific boundary inputs, losses and optimizer. The two models have different input information and training schedules. This is a pipeline comparison on a reconstructed split, not an architecture-only comparison or a reproduction of the exact author manifest.

Seeds 7, 17, 29, 42 and 101 run sequentially. Pretrain the ViT on the input slots of those training windows for 30 epochs with validation AF/BA IoU selection. Train the joint model for 20 epochs with validation micro F1 selection at 0.5. Sweep 0.01 through 0.99 on validation using upstream code. Apply the chosen cutoff once on test. Smoke uses one training and one validation window, one epoch per stage, no test inference.

Per-seed result.json includes per-fire metrics. The report checks event counts and positive totals against PyroSTEF evaluations/test.json. scores_pct.csv holds completed seeds and summary_pct.csv is written after all ten model-seed results are available. F1 and IoU are pooled. Macro F1 averages per-fire F1. Threshold is on a 0 to 1 scale.
