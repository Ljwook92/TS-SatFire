# TS10 on TS-SatFire

Run on a Hellbender GPU node from the checkout root. The committed Python zipapp contains the five source files in src/. It has the same SHA-256 as the original local TS10 package, so rerunning the same configuration can reuse its checkpoints.

```bash
PY=/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python
RUN="$PWD/experiments/ts10/ts10.pyz"
"$PY" -u "$RUN" --check &&
"$PY" -u "$RUN" --jobs 3 --workers 2
```

The existing reference-inputs-v1 cache and reference-qufIYk snapshot under /home/jlc3q/data/SatFire/spacetime_vit_runs are required. Set SATFIRE_ROOT to change the project root. The read-only check exercises sample inputs, model gradients and the window inventory. Training computes training-set wind and fuel statistics before launching the jobs. Use --jobs 1 or 2 to reduce concurrent GPU usage. Resume with the same training command.

For two allocated GPUs on separate nodes with shared storage, run --group ours --jobs 1 --workers 2 on one and --group wang --jobs 2 --workers 2 on the other. Use --report after both groups finish. A single all-model run generates the report automatically.

```bash
ROOT=/home/jlc3q/data/SatFire/spacetime_vit_runs/ts10-mean-wang5-fixed05-v1/ts10
tail -n 4 -F "$ROOT"/{vit8_u19_b3_mean,convlstm,patchwise}.log
# After training
cat "$ROOT/comparison.csv"
```

The ViT model starts with 30 epochs of TS10 AF/BA pretraining, then trains with the 19-channel U-Net, temporal mean and B3 gate. The two recurrent models follow the [Wang et al. design](https://doi.org/10.1080/15481603.2026.2753383) as adapted in [our TS6 implementation](../projected19/WANG_TS6.md). Both use five TS-SatFire-derived inputs, including wind proxies. These are reimplementations for new spread. All three use the same eligible-pixel spread and boundary losses, 20 spread epochs, validation selection and test threshold 0.5. Only the ViT arm has AF/BA auxiliary supervision.

The spread split has 1,105 training and 151 validation windows. The primary calendar result uses 544 windows from 22 fires with ten consecutive inputs and a next-day target. Source order includes all 614 windows from 22 fires, including date gaps. Growth rows require positive new spread. Available TS6 test predictions are restricted to the same event and target dates. The comparison columns express TS10 ViT minus each row in percentage points. Training sample counts differ across lengths.

Package SHA-256: 36a43724f981ca2048829bfb5ed354419665f90df7757c4737ef9c94ae401058
