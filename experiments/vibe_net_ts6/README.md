# ViBE-Net TS=6

Run train.py with the original HPC reference-inputs-v1 cache, reference-qufIYk code and windows, and native eight-band ViT checkpoints from reference-d19-native8-fixed05-v1 and firevibe-ts6-seeds-v1. d19_clean.py is the original model helper. Do not launch it separately.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY=$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python
    "$PY" -u train.py check
    "$PY" -u train.py all --jobs 5 --workers 2
    "$PY" -u train.py report

Use --masked on each command to retain the original prior-fire constraint instead. Outputs live in separate vibe-net-ts6-env-nan0-{fullpixel,masked}-v1 directories under spacetime_vit_runs. Repeating all resumes from the last saved epoch and skips completed fits.

Only the 19 environmental channels change preprocessing. NaNs become raw zeros in both training moments (original 8-pixel sampling stride, 124 training fires) and input windows. The original alignment, VIIRS, B3 and targets stay fixed. The default includes every pixel in spread loss, validation and testing. AF/BA label validity and the auxiliary boundary term remain intact. Each seed (4211–4215) starts from its own saved ViT weights and fine-tunes jointly for 20 epochs. Highest validation event macro IoU selects the checkpoint at threshold 0.5. Test metrics are percentages with sample SD across seeds.

## TS 2 / 4 / 6 full-pixel ablation (Table IV)

Use ablation.py for this experiment. The previously completed five full-pixel TS6 ViBE-Net fits and their stats.npy must exist under vibe-net-ts6-env-nan0-fullpixel-v1. The original code snapshots, cache and native ViT archives must be visible through SATFIRE_ROOT. Run from this directory in an allocated GPU session.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY=$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python
    "$PY" -u ablation.py all --jobs 5 --workers 1
    "$PY" -u ablation.py report

The all action first checks the input files and ViT checkpoints. Use check for that phase alone. Each seed runs TS2, TS4 and TS6 in order, with up to five concurrent seeds. Optional --ts 2 4 limits new fits. Start only one queue per output directory. Repeating the same command skips completed runs and resumes interrupted fits from last.pt. Reduce --jobs or use --workers 0 for constrained allocations.

All models share the original aligned inputs, 19-channel environmental zero fill before scaling, training statistics from the completed full-pixel TS6 run, all 65,536 pixels in spread loss and scoring, auxiliary boundary loss, 20 epochs, validation macro IoU selection and threshold 0.5. U-Net uses 27 direct channels. U-Net + ViT adds the native AF/BA pathway and has no history gate. ViBE-Net includes the three history inputs and gate. Both ViT arms start from the same saved weights per TS and seed and fine-tune independently. There is no pretraining fallback.

Results in vibe-net-ts246-env-nan0-fullpixel-ablation-v1 include ts{T}-{seed}.log and per_seed.csv. After 45/45, summary.csv contains mean and sample SD and table_iv.csv contains means ordered TS2 / 4 / 6.

Past-fire exclusion is disabled for all three models. The target still represents first detection outside the cumulative footprint. The auxiliary boundary loss, AF/BA validity rules and ViBE-Net history inputs are unchanged. The completed masked experiments are read only. If available, their configuration, target counts and dates are checked before producing masked_minus_fullpixel.csv and masked_minus_fullpixel_mean.csv. Positive metric differences favor the masked run. These differences include training, validation selection and test effects.

## Table II, TS6 baseline comparison with no past-fire exclusion

Run from this folder on one allocated GPU. Requires the same archives as the full-pixel ablation, including the five completed TS6 full-pixel ViBE-Net results. No ViT pretraining is needed. Swin uses the repository legacy implementation and requires MONAI, einops and torchinfo. The runner automatically searches the previous TS-SatFire-transfer/experiments/projected19/.transfer-deps under SATFIRE_ROOT.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY=$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python
    "$PY" -u baselines.py all --inputs raw27 --jobs 5 --workers 1
    "$PY" -u baselines.py report --inputs raw27

Run check to validate the environment without launching training. Each model runs seeds 4211–4215 concurrently, in order ConvLSTM, Patchwise-ConvLSTM, SwinUNETR-3D. Rerun all to resume. If the device lacks space for five workers, reduce --jobs or limit only Swin with --swin-jobs 2. One queue at a time. Read logs in spacetime_vit_runs/vibe-net-ts6-fullpixel-baselines-v1/raw27/{convlstm,patchwise,swin}/{seed}/train.log. The report writes per_seed.csv and, after 15 new fits, summary.csv and vibe_minus_baseline_pp_counts.csv. Positive score differences favor ViBE-Net. Counts are differences in pixel observations.

Default raw27 uses the eight daily VIIRS and 19 environmental predictors with the exact FullPixel loader and stats.npy of the archived TS6 experiment. All 65,536 pixels enter spread segmentation loss and scoring. The cumulative-difference target, alignment, 1519/200/710 windows and 24 test fires stay fixed. Selection uses the earliest maximum validation event macro IoU over 20 epochs with threshold 0.5. These are adapted model comparisons. The two recurrent networks now have 27 input channels instead of five (308321 and 312546 trainable parameters). They retain the original auxiliary boundary loss. Swin (33173510) uses only the spread loss. ViBE-Net retains its extra fire history, AF/BA pathway and auxiliary objectives.

Optional --inputs wang5 preserves the five engineered recurrent inputs (282977 and 287202 parameters). It uses zero-filled raw environmental inputs before deriving wind components, training-only scaling and two AF history indicators. It shares the raw27 Swin run, writes a separate wang5 report and is not a 27-channel comparison.

## AF and BA from the final full-pixel TS6 checkpoints

Run in this directory on one GPU with the original reference cache and reference-qufIYk snapshot (including af_overlap.csv). Reads all five completed vibe-net-ts6-env-nan0-fullpixel-v1/{seed}/ts6/spread folders. No pretraining, fitting or threshold selection occurs.

    export SATFIRE_ROOT=/home/jlc3q/data/SatFire
    PY=$SATFIRE_ROOT/envs/boundary-gpu-v1/bin/python
    "$PY" -u eval_afba.py --check && "$PY" -u eval_afba.py

The optional check loads each spread-validation selection strictly and tests a window per task. Each full evaluation creates a unique vibe-net-ts6-fullpixel-afba-* directory under spacetime_vit_runs. It scores the AF and BA outputs of the fine-tuned ViT at 0.5 on known pixels. Empty prediction and target score 1 on a labeled slot. Fully unlabeled slots have no score. The spread exclusion mask plays no role.

table_ii_last_slot.csv reports the final input observation used by the spread decoder (AF 17 fires, 34 slots and BA 20 fires, 124 slots). summary.csv also reports all valid slots including repeated dates in overlapping windows (AF 17 fires, 204 slots and BA 21 fires, 738 slots), and AF sensitivity excluding three known overlaps. These cohorts have different coverage and should be labeled explicitly in published comparisons. Scores average slots within fires and then fires equally, followed by five-seed means and sample SD in percent. See by_seed.csv for checkpoint provenance, by_fire.csv for event scores and individual CSVs for slot-level counts.

## Three additional TS6 baselines for Table II

Run from experiments/vibe_net_ts6 with SATFIRE_ROOT and PY set as above. The full-pixel statistics and reference cache must be available.

    "$PY" -u zhao_three.py check
    "$PY" -u zhao_three.py all --jobs 1 --workers 1
    "$PY" -u zhao_three.py report

The three networks each train separately for AF, BA and Pred. The default repeats each of nine configurations on the same splits with seeds 4211 through 4215. Use --models unet3d attunet3d unetr3d, --tasks pred af ba or --seeds 4211 to select subsets. Increase --jobs only when the GPU has enough memory. Each worker uses a separate lock, skips completed fits and resumes interrupted fits at the next saved epoch. Pred remains in spacetime_vit_runs/vibe-net-ts6-zhao-three-v2/<model>/pred/<seed>. AF/BA and the final by_seed.csv and means.csv use vibe-net-ts6-zhao-three-v3. For AF/BA validation only, the reference generator repeats identical tail windows. We evaluate each (fire, input indices) once, so 278 entries become 213 unique windows across 13 fires before checking label availability. All 2254 training entries and the test windows remain unchanged.

These are retrainings under our protocol. AF and BA use the corresponding eight-band views, supervise known pixels across all six slots, and score the final valid observation at slot six (34 AF dates across 17 fires and 124 BA dates across 20 fires). Pred averages the six foreground logits, uses 27 channels and includes all pixels in 710 test windows across 24 fires. All fits use AdamW, 20 epochs, batch size one, BCE plus soft Dice and a threshold of 0.5. Highest validation event-mean IoU selects the earliest best epoch. IoU and F1 are averaged over dates per fire, then over fires and finally over seeds.

UNETR-3D uses feature size 36, hidden size 384, MLP size 1536 and 1x16x16 patches following Zhao et al. (2025), p. 8. The eight-band AF and BA models have 34,806,506 parameters (Table 3). The 27-channel Pred model has 36,693,434. The script checks both counts. Existing U-Net and Attention-U-Net Pred runs from def9002 are read or resumed in v1. The v1 UNETR runs used feature size 16 and are excluded. Stop the previous launcher before switching versions. Keep these retrainings separate from published scores. ViBE-Net shares detection and prediction weights, so the number of independent fits differs.
