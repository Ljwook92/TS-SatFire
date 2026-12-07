# FireViBE TS6 single-task controls and paired fire intervals

Use the existing Hellbender SatFire data root and completed firevibe-ts6-seeds-v1 runs. Start in experiments/multiseed on the new checkout. The two nodes share a filesystem.

```bash
# Either node, CPU only, before any new training
PY=/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python
"$PY" -u paired_fire.py

# One command per allocated GPU terminal
bash single.sh af_only    # H100
bash single.sh ba_only    # L40S
```

The launcher creates a detached tmux session per allocation and arm, checks one forward/backward pass on CPU and starts two independent GPU processes with two loader workers each. JOBS and WORKERS override those defaults. For foreground execution append run to the shell command. Slurm expiration or preemption stops tmux. Repeat the same command on another allocated node to resume from saved epochs. Settings and locks protect completed runs. No scheduler submission or downloads are performed.

```bash
R=/home/jlc3q/data/SatFire/spacetime_vit_runs/firevibe-ts6-single-v1
tail -n 5 -F "$R"/{af_only,ba_only}.log
# For individual epoch updates after the workers start
tail -n 2 -F "$R"/421*-*.log
```

## Interpretation

Each seed 4211–4215 gets independent 30-epoch single-task ViT8 pretraining and 20 epochs of joint spread training. AF uses the daily view and AF refinement. BA retains the BA view including thermal maxima. Each arm uses its own validation task for pretraining selection. The inactive view, head, auxiliary target supervision, features and probability path are removed. A masked dummy tensor only satisfies the existing loss interface. The spread path receives 32 ViT features and one probability map in place of 64 and two. B3 history, the U19 input, temporal mean, additive fusion, eligible pixels, boundary loss, and the 0.5 threshold remain fixed. Joint training keeps the original 0.25 coefficient per active auxiliary task. The best checkpoint maximizes validation event macro IoU with earliest tie. Epoch 20 is separate.

FireViBE minus AF-only measures the change associated with adding the BA pathway. FireViBE minus BA-only measures the change associated with adding the AF pathway. These comparisons include changes to supervision, input representation and network capacity. They do not isolate a single probability channel or eliminate historical fire information from B3.

## Inference over fires

The last queue to finish runs the expanded analysis automatically. To repeat it with both arms available, run the following command.

```bash
/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python -u paired_fire.py --include-single
```

Results live under firevibe-ts6-seeds-v1/paired_fires or paired_fires_with_single. summary.csv contains five-seed means and sample SDs. intervals.csv contains paired differences in percentage points, pointwise 95% percentile intervals, event wins/ties/losses and leave-one-fire-out limits. per_fire.csv contains each paired difference. Best and last checkpoints are separate.

The script verifies event and target date keys, positive counts, scores and saved means. For each fire average window metrics, then average across the five fitted seeds. Compute FireViBE minus each comparator for that fire. Sample the paired fire differences with replacement 50,000 times, drawing the original number of fires per replicate. The all cohort uses 24 fires and 710 windows. Growth uses 21 fires and 534 windows with positive targets. An empty target and empty prediction score one on all windows. Keep each fire intact, including overlapping windows. The intervals describe uncertainty across fires conditional on these trained models, assuming independent events. They do not cover variation from a new training dataset, multiple-comparison adjustment, or a new geographic domain.
