# NDWS fusion ablation

Run in the same environment and on the same NDWS files as the completed four-model experiment. The launcher checks reference settings, label counts, train statistics and the availability of the selected pretraining checkpoint. It reads the two existing results and writes the three new runs in a fresh directory. Use a new output path after interruption.

```bash
BASE=/home/jlc3q/data/SatFire
PY=$BASE/envs/boundary-gpu-v1/bin/python
RUN=$BASE/spacetime_vit_runs
ARGS=(--data "$BASE/ndws" --reference "$RUN/firevibe-ndws-v1" --out "$RUN/firevibe-ndws-fusion-v1" --seed 4211 --workers 2)
"$PY" -u run_fusion.py "${ARGS[@]}" --check &&
"$PY" -u run_fusion.py "${ARGS[@]}"
```

| CSV arm | Forecast model | Bottleneck addition | Decoder probabilities | Source |
|---|---|---|---|---|
| unet | U-Net | No | No | Reused |
| vit_only | ViT with its original convolutional head | No | No | New |
| latent_only | ViT and U-Net | Yes | No | New |
| prob_only | ViT and U-Net | No | Yes | New |
| vit | ViT and U-Net | Yes | Yes | Reused |

All five use 11 standardized environmental fields and PrevFireMask. No proximity gate is active. The original arm named both includes a gate and is excluded. The three new models load train/vit-4211/pretrain.pt, which includes the selected ViT and the initial U-Net parameters before forecast training. Each trains for 20 forecast epochs with batch size 16, the original data order, optimizer and validation AP selection. The two auxiliary heads remain supervised with the original 0.25 weight even when their probabilities do not feed the decoder. The latent-only model retains the original first 96 decoder input weights. The same seed and checkpoint do not guarantee identical dropout masks across runs.

The ViT-only model has no U-Net. Its original head sees upsampled ViT features concatenated with the 12 inputs. At currently active pixels it forecasts persistence, and at inactive pixels it forecasts new activity. At unknown current pixels it averages the two probabilities to preserve the original all-pixel evaluation support. These conditional logits also receive the main forecast loss. This comparison assesses the standalone branch and the two fusion paths. Model sizes differ, and the experiment does not isolate the effect of pretraining alone.

The launcher writes comparison.csv with all five models, three evaluation groups and two operating points. The threshold selected on validation is shared across groups within each model. AP and trapezoidal PR AUC use continuous predictions. All scores in the CSV are fractions. The console displays percentages. The test split is used for final evaluation only. For a quick CPU integration test, run run_four.py --smoke first, then use its output as --reference with run_fusion.py --smoke and a fresh --out. Smoke results use validation tiles only.

## Recover after a session ends

Check the scheduler for an active job before launching another copy. Use the same reference, data and seed. Pass the previous fusion output to --recover-from and a fresh directory to --out. The previous directory stays intact. The --check option prints the plan and runs a gradient check for pending models.

```bash
ARGS=(--data "$BASE/ndws" --reference "$RUN/firevibe-ndws-v1" --recover-from "$RUN/firevibe-ndws-fusion-v1" --out "$RUN/firevibe-ndws-fusion-v2" --seed 4211 --workers 2)
"$PY" -u run_fusion.py "${ARGS[@]}" --check &&
"$PY" -u run_fusion.py "${ARGS[@]}"
```

- reuse copies a completed result and skips its training and evaluation.
- evaluate scores the saved forecast checkpoint when all epochs and the selection record are available.
- restart repeats forecast training from the original selected ViT pretraining checkpoint. Older partial runs only saved the best validation weights and lack optimizer and sampler state.
- resume loads the new atomic last.pt with model, optimizer, best weights, selection, history and sampler and Torch RNG states. A partial epoch is repeated. Hardware changes may cause numerical differences.

For another interruption, use the most recent run as --recover-from and choose a new --out.
