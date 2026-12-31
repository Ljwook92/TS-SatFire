# PyroSTEF E1 on the ViBE-Net IGARSS split

Use the existing Hellbender environment and pinned PyroSTEF checkout created by run.sh. The code reads reference-qufIYk/spread_windows.csv and reference-inputs-v1. It never trains on the 561-window PyroSTEF evaluation manifest.

    bash igarss.sh prepare
    BATCH=2 bash igarss.sh smoke
    BATCH=2 bash igarss.sh parallel 2
    bash igarss.sh report

The parallel argument is the number of concurrent seed processes (1 to 5). It uses only visible devices and assigns each slot to one GPU, round robin. Prefer one seed per allocated GPU. For five visible GPUs use parallel 5. On a shared single GPU, benchmark parallel 2 with BATCH=1 or 2 and monitor memory. The smoke command tests one process. For separate allocations, prepare once then use bash igarss.sh seed 4211 etc. Do not launch two jobs for one seed. Rerun with the same BATCH to resume after the last complete epoch. Completed seeds are skipped. Each seed writes best.pt, last.pt, history.csv, test.csv and result.json. The default IG_OUT is spacetime_vit_runs/pyrostef-igarss-ts6-v1. Allow at least 15 GiB free. Use a fresh IG_OUT to change the experiment.

TS6 train/val/test windows: 1519/200/710, covering 112/13/24 fires. Reference crop starts at row and column 128. Every cached new and past mask is checked against the entire earlier record and event-specific band selection, including observations before the six inputs. Only input dates contribute predictors. The last input's cumulative footprint is excluded from loss and scoring. No negative-window sampling. Fixed cutoff >=0.5, checkpoint chosen by validation event-macro IoU. Per-window empty/empty scores 1 before averaging by event, then across events. Pooled metrics aggregate all pixel counts. Fire-macro F1 pools within each fire first, empty/empty scores 0. Percentage units and sample SD across seeds 4211-4215.

This is an adaptation. E1 uses 8 satellite and 18 environmental channels from the IGARSS grid plus the original finite-band-8 BA indicator, with four forecasts masked. It uses PyroSTEF satellite constants, environmental statistics over unique training inputs, directional augmentation, 60 epochs, AdamW/OneCycle and the original loss weights. BATCH is the physical batch size. Accumulation targets eight samples per update, with a shorter final group. Batch normalization and Dice operate on physical batches, so accumulation differs from a single batch of eight. Training choices and input channels differ from ViBE-Net. This comparison aligns targets, spatial support, windows and evaluation. It does not isolate architecture alone.

For a CPU fixture with the upstream src on PYTHONPATH, run python test_igarss.py. Real data and GPU validation happen on the cluster.
