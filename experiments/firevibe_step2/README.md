# FireViBE TS6 skip placement pilot

Run `bash experiments/firevibe_step2/run.sh` inside the existing SatFire GPU allocation. Requires the same cache, reference snapshot, TS6 pretrained ViT and Python environment as the global pilot. Override SATFIRE_ROOT or WORKERS as needed. The launcher runs three concurrent processes on the visible GPU and writes logs and validation scores under spacetime_vit_runs/firevibe-ts6-step2-val-v1/4211. Rerun the same command to resume from the last saved epoch. Completed arms are skipped. Use a fresh directory for changed settings.

| Arm | CLS readout | 256 skip | 128 skip |
|---|---|---|---|
| local_both | off | on | on |
| cls_mid | on | off | on |
| cls_both | on | on | on |

Each arm trains the spread model for 20 epochs using seed 4211, temporal mean, B3, boundary loss and threshold 0.5. No test inference. The 128 head uses spatial average pooling of the shared 16-channel history features followed by a zero-initialized 6x1x1 temporal convolution with 64 outputs. The 256 head retains the original 32 outputs when enabled. Both use 1 + tanh(score) on final-time skip features only. Compare against the previous local and cls validation arms. Gate placement also changes parameter counts.

Run `python step2.py --smoke` in this directory for synthetic CPU checks. The bundled network.py is for this check. HPC training loads the verified reference network through d19_clean.py.
