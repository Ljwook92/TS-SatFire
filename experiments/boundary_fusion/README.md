# Boundary-conditioned next-day wildfire prediction

![TS4 architecture. Orange marks proposed additions.](architecture.png)

The experiment predicts the next day's newly recorded fire on the TS-SatFire grid. The orange path feeds last-slot, pre-head day/night ViT features into the forecast decoder. The gate modulates those features locally with boundary history. Illustrative map tiles in the diagram are schematic. A vector [PDF figure](architecture.pdf) is included.

## Run in an allocated GPU shell

```bash
cd /home/jlc3q/data/SatFire/TS-SatFire
git pull --ff-only origin main
REF=/home/jlc3q/data/SatFire/spacetime_vit_runs/ts4-clean-Knkivi/nextday-afba-qkM1L1
RUN=$(mktemp -d "$REF/boundary-fusion-XXXXXX")
bash experiments/boundary_fusion/interactive.sh "$REF" auto "$RUN"
```

The launcher uses the current session and runs in the foreground. Reuse the same RUN argument to resume at the last saved epoch. Default auto selects a single completed minus-six source run under the previous equal-area comparison. If several match, supply the specific completed directory in place of auto. Pass full to run with the original 15-channel ViT and full environmental inputs. The reference, fold normalization and checkpoints must exist on the HPC filesystem. No new packages are required in the boundary-gpu-v1 environment.

## Controlled comparisons

| Arm | Visual information | Fusion |
| --- | --- | --- |
| A | AF/BA probabilities | Additive |
| B | AF/BA probabilities | Boundary-conditioned |
| C | AF/BA probabilities plus pre-head features | Additive |
| D | AF/BA probabilities plus pre-head features | Boundary-conditioned |

All arms keep the same parameter shapes, initialization, training order, 20 epochs and losses. Unavailable experimental channels are zeroed. Both AF and BA views supply their own final-slot 32-channel latent maps. The decoder projects the combined 64 channels before upsampling from 64×64 to 256×256. The gated branch computes `V * (1 + tanh(H)) + H + E`. All arms receive historical boundary distances, fire records, measured advance and environment channels. Compare D to C for the gating effect; compare C to A and D to B for the additional visual information.

Suffix 0 includes nearest supported observed edge advance and availability for the three transitions within TS4. Suffix 1 also includes ordinary-kriging estimates and conditional process variances for the same transitions. Advance is the distance from a pixel on today's outer boundary to the nearest previous cumulative recorded fire in its connected group. Kriging uses 4×4 block centroids, up to eight neighboring blocks from the same component and candidates within 4 km of its edge. Groups without prior fire have no supported estimate. Fit the exponential variogram on unique transitions from training incidents only. TS-SatFire's recorded labels provide this history; their operational publication times are unknown.

Each decoder trains on the held-out incident fold of its matching frozen ViT. Using that same encoder at inference preserves the latent channel coordinates. Two fold-specific forecast probabilities are averaged before scoring. Each decoder sees about half the training incidents. This ensemble differs from the older single decoder and final full-data ViT. Within A–D, both folds and all incidents are identical. The reduced-input option reuses both minus-six fold encoders, excludes the same CNN inputs, and also reports the completed minus-six baseline.

Training uses 102 fires / 1,408 windows. Paired validation reports 13 / 200; official test reports 24 / 730 and the recorded-growth subset of 21 / 551. No per-arm test threshold selection. Residual correction uses the previous consecutive day's observed residual and assumes its availability. Earlier development decisions have already been informed by this official benchmark.

| Output mode | Daily forecast and comparison |
| --- | --- |
| raw05 | Fixed threshold 0.5 after excluding previously recorded fire |
| equal_area | Each model ranks eligible unburned pixels across the crop and gets the archived baseline's daily count. No residual postprocessing. |
| residual_own_area | Prior experiment's strength 0.5 residual kriging with each model's own threshold-based area preserved, including unchanged predictions outside its eligible band. Compare archived here to the reported 39.59% (25.54%). |

The input kriging ablation and the output residual correction are distinct. Read `test_summary.csv` for event macro IoU (pooled IoU), FP and FN, and `test_contrasts.csv` for paired differences. Per-event and per-date counts and validation counterparts are included. Empty truth and prediction score 1 for the daily macro calculation. The environment checkpoint and dates are fingerprinted; a resumable output is specific to its source.

## Optional external fine-tuning

Stage the 19 original uncompressed Kaggle TFRecord files on the machine running this step. Set ARCHIVE to that directory. Use a completed TS-SatFire fusion RUN.

```bash
PY=/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python
"$PY" experiments/boundary_fusion/external.py "$ARCHIVE" "$RUN" "$RUN/ndws"
```

The external model uses one 64×64 tile with the previous fire mask and native environment channels. Its patch projection, positional embedding, modality projections and classifier are fitted for this input. It transfers the two transformer blocks and the decoder's intermediate 3×3 convolution from the predeclared fold 0 C0/D0 models. Full encoder fine-tuning is enabled. Each fusion type is also trained from scratch with matched initialization of the fresh layers. The model has no observed VIIRS night imagery or cumulative BA in this dataset.

Normalize on 14,979 training tiles, choose each checkpoint by validation active-fire pooled IoU on 1,877 tiles, then evaluate on the 1,689 published test tiles. Report all known next-day active-fire pixels and a second metric restricted to previously observed inactive pixels (0→1). Unknown observations are masked. This second metric does not establish first-ever burning. The external dataset has no incident IDs in the distributed records; external_test.csv reports pooled IoU and counts. Cross-dataset incident disjointness is unverified. These results measure target-domain fine-tuning, not zero-shot performance. To resume use the same command and output directory.
