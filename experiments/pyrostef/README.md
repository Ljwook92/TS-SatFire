# PyroSTEF TS6 on reconstructed windows

This launcher uses the original [PyroSTEF](https://github.com/mazid-rafee/PyroSTEF) code at c9b7219c51f5b18b0a010e093a833776787a02d0 via PYTHONPATH. The published [preprint](https://arxiv.org/abs/2612.21543) does not supply its exact window IDs in that checkout. This is an independent reconstruction. No published score is asserted or used for selection.

From this folder on Hellbender run the following in order. The existing boundary GPU environment must include torch >=2.3, rasterio and numpy. The first step needs access to GitHub. A missing pytest is installed in the experiment folder. Use a GPU for smoke, seed7 and all. Upstream preloads the data into host RAM, so allow at least 64 GiB host memory if possible. Use a high-memory GPU for the original batch of eight.

    bash run.sh prepare
    bash run.sh smoke
    bash run.sh seed7
    bash run.sh all
    bash run.sh report

Set SATFIRE_ROOT, TS_SATFIRE_ROOT (raw Kaggle root), SPREAD_CSV, PY, PYRO_OUT as needed before the first invocation. See run.sh for defaults. Use a fresh PYRO_OUT for changes. Completed seeds are skipped. An interrupted seed restarts from epoch one in a fresh attempt folder. The launcher locks the output directory and keeps earlier attempts. Logs are inside each attempt.

Only event assignments and TS6 target indices/dates are taken from the existing spread inventory. The code checks these against sorted VIIRS_Day files. Each candidate uses six preceding observations, including gaps. Full-frame finite band 8 at the last input and target determines eligibility. Positive change is computed in the central 256 by 256 crop. At least three pixels makes a sampling positive. Only eligible training negatives are sampled with NumPy PCG64 seed 42, 40 percent probability in sorted event and index order. This RNG and ordering are reconstruction choices. No secondary test subsets are inferred. The shipped loss weight remains unchanged. Expected local counts are 936 train, 128 validation and 561 test versus published 983, 135 and 561. Equal counts alone do not verify identities.

The generated manifest/windows.json contains relative source paths. See manifest/audit.csv for candidate decisions. Keep windows.json and fp_stats.npz fixed for subsequent model comparisons. The training entry point, validation selection and scoring are upstream. Use only full runs in report.py. Do not interpret a smoke test as benchmark performance.
