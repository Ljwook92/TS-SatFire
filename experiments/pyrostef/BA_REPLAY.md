# TS6 checkpoint replay by BA history

Run from this directory in the same Hellbender environment as vibe.sh. No training, no new validation search, no changes to the original model files.

    PY=/home/jlc3q/data/SatFire/envs/boundary-gpu-v1/bin/python
    "$PY" -u ba_replay.py --check
    "$PY" -u ba_replay.py

The first command builds the history cache and loads available checkpoints on CPU. The second evaluates on CUDA. The check is also integrated in a normal run. Set REPLAY_OUT for an independent rerun. The default is spacetime_vit_runs/vibe-pyrostef-ba-replay-v1. Rerunning includes newly completed seeds and reuses saved predictions. It requires the original raw inputs, PyroSTEF checkout, experiment summaries, ViBE-Net frame cache and both sets of best checkpoints. PyroSTEF uses its original batch size of eight. The two models run sequentially, sharing each input batch across available seeds of one architecture.

At each forecast date, use the full earlier record of that event, including observations outside the six model inputs. BA is the finite-pixel mask of daytime band 8. The target is BA present on the forecast date and absent at the last observation. First observation in this archive need not indicate the actual date of burning. Missing detections and changes in mapping can produce reappearances.

* all covers the entire crop.
* first covers pixels never previously mapped as BA.
* repeat covers pixels previously mapped as BA, including false positives on the last BA footprint.
* gap restricts repeat to pixels absent at the last observation.
* last_BA is the remaining part of repeat. No positives are possible there. Use its FP count only.

TP, FP and FN each satisfy all = first + repeat and repeat = gap + last_BA. Scores do not add. Scores use percentages, with zero for empty denominators following the upstream convention. Macro F1 averages the 21 within-fire F1 scores, including empty fires. The six-frame rule predicts pixels observed in the six inputs but absent in the last one. It cannot predict first observations by construction.

Check reproduction.csv first. exact_counts compares each fire with its original saved TP, FP and FN. Equal counts cannot establish identical maps. Investigate any warnings before interpreting scores. paired_summary.csv contains means and sample SD on common seeds only. by_seed.csv includes all available results and the deterministic rule (seed 0). vibe_minus_pyro_pp.csv gives paired differences in percentage points. by_window.csv and by_fire.csv provide the underlying counts. The test split was reconstructed locally. This breakdown is exploratory and does not identify the cause of model differences.
