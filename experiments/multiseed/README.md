# FireViBE TS6 repeated runs

Run on the existing Hellbender SatFire filesystem. Use a fresh clone of this branch, shared by the two allocations. The two commands launch detached tmux sessions on their respective compute nodes. Do not run either command on a login node.

```bash
# H100 shell
bash experiments/multiseed/start.sh h100
# L40S shell
bash experiments/multiseed/start.sh l40s
# Either shell, including during training
bash experiments/multiseed/run.sh report
```

For foreground use, run `bash experiments/multiseed/run.sh h100` or replace h100 with l40s. JOBS and WORKERS default to 2 each. Use JOBS=1 to reduce concurrency. The startup script checks the GPU model and creates a separate tmux socket per Slurm allocation. Check the queue logs for actual startup. Slurm walltime or preemption still ends the processes. Relaunch the same command on a new allocation to resume. A failed worker leaves a log and the queue proceeds to independent tasks. Inspect failures and rerun. No automatic job submission.

## Inputs and outputs

The default root is /home/jlc3q/data/SatFire. SATFIRE_ROOT and SATFIRE_PY override the data root and Python executable. Both queues need the original reference-qufIYk snapshot and reference-inputs-v1. The L40S queue reads wang-wang5-fixed05-v1/ts6/stats.json from the TS6 training data. It looks for the existing MONAI, einops and torchinfo packages in the earlier TS-SatFire-transfer/experiments/projected19/.transfer-deps directory and the Python environment. The original code under legacy/spatial_models/swinunetr is required. No data downloads or new allocations occur.

All outputs go to spacetime_vit_runs/firevibe-ts6-seeds-v1. Track h100.log and l40s.log for scheduling and SEED-pair.log, SEED-direct27.log, SEED-direct31.log, SEED-swin.log, SEED-convlstm.log and SEED-patchwise.log for epochs. The pair log includes AF/BA pretraining and both spread arms. Each seed/model directory has separate settings, validation and test rows for best and last, and metrics.csv. A reused model keeps its original checkpoints at the original path. The launchers never update the TS10 or single-seed experiment directories.

The report can be refreshed while jobs are running. pending.csv lists missing records, all_metrics.csv contains per-seed metrics (including empty_prediction), summary.csv gives test means and sample SD in fractions, and paired_delta_pp.csv gives FireViBE minus each control in percentage points on shared seeds. Check n_seeds and complete. Only n_seeds=5 is final. Report validation-selected and epoch 20 results separately. No test-based selection.

## Design

- Seeds 4211–4215 change weight initialization and training event order. Existing 4211 outputs must pass configuration, split, epoch and metric checks. Incompatible or missing runs train separately. Both ViT arms share one 30-epoch AF/BA initialization per seed and start separate 20-epoch joint fits.
- H100 runs FireViBE (ViT8, U19, B3, temporal mean, additive fusion, boundary loss) and the matched ViT8 without the boundary branch, followed by the 27- and 31-channel no-ViT U-Net controls with B3 and boundary loss. Removing the branch removes its three inputs too.
- L40S runs the TS-SatFire adaptations of ConvLSTM and Patchwise-ConvLSTM with Wang5 and boundary loss, plus the original in-house SwinUNETR baseline with 27 inputs and segmentation loss only. These are framework comparisons. Inputs and losses differ across families.
- Fixed 0.5, TS6 train/validation/test counts 1519/200/710, eligible pixels, 24 test fires, 43,926 positive pixels and the growth subset of 534 windows. Selection maximizes validation event macro IoU with earliest tie. An empty prediction and empty target score one. No exclusion of all-background runs. The last epoch is a separate diagnostic.
- The six neighboring Python modules preserve the earlier training engines and their fingerprints. Use run_seeds.py as the entry point. Every training subprocess has independent RNG state. The same launcher version and cache are required for resume.
