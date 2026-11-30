"""Frozen TS4 observed-boundary validation. Fix each event-day area to the baseline prediction."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

KEY = ['event', 'date']
COUNTS = ['tp', 'fp', 'fn']
ARMS = ('boundary', 'boundary_afba')
MODES = ('boundary_05', 'afba_05', 'afba_equal_area')


def select_area(logits, eligible, count):
    """Exactly count eligible pixels. Break exact logit ties by row then column."""
    indices = np.flatnonzero(eligible)
    if not 0 <= count <= len(indices):
        raise ValueError('Infeasible baseline prediction area')
    mask = np.zeros(eligible.shape, dtype=bool)
    if count:
        ranked = np.argsort(-logits.ravel()[indices], kind='stable')
        mask.flat[indices[ranked[:count]]] = True
    return mask


def counts(pred, truth):
    return (int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum()))


@torch.inference_mode()
def compare_days(data, models, archive, device):
    records, changes = [], []
    for row in data.rows:
        key = (row.event, row.target_date)
        x, past, _ = data.inputs(row)
        x = x[None].to(device)
        eligible = ~past.numpy()
        # Evaluate augmented first, then zero the same two planes as in its control.
        augmented = models[1](x)[0]
        x[:, -2:].zero_()
        base = models[0](x)[0]
        if not (torch.isfinite(base).all() and torch.isfinite(augmented).all()):
            raise ValueError(f'Nonfinite scores at {key}')
        pred = (base.sigmoid().cpu().numpy() >= .5) & eligible
        added = (augmented.sigmoid().cpu().numpy() >= .5) & eligible
        matched = select_area(augmented.cpu().numpy(), eligible, int(pred.sum()))
        truth = data.truth(row, past).numpy()
        if matched.sum() != pred.sum() or (matched & ~eligible).any():
            raise ValueError(f'Area or mask mismatch at {key}')
        masks = (pred, added, matched)
        for mode, prediction in zip(MODES, masks):
            scores = counts(prediction, truth)
            records.append((*key, mode, *scores, int(prediction.sum())))
        for arm, mask in zip(ARMS, masks):
            if archive is None:
                continue
            expected = tuple(archive.loc[(*key, arm), COUNTS])
            if counts(mask, truth) != expected:
                raise ValueError(f'Frozen 0.5 result differs at {key}, {arm}: expected {expected}')
        for name, first, second in [('original_change', pred, added),
                                    ('equal_area_change', pred, matched),
                                    ('matched_to_original_afba', matched, added)]:
            gain, loss = second & ~first, first & ~second
            changes.append((*key, name, int((gain & truth).sum()), int((loss & truth).sum()),
                            int((gain & ~truth).sum()), int((loss & ~truth).sum())))
    frames = pd.DataFrame(records, columns=KEY+['mode']+COUNTS+['predicted_pixels'])
    swaps = pd.DataFrame(changes, columns=KEY+['comparison','gained_tp','lost_tp','added_fp','removed_fp'])
    return frames, swaps


def summarize(frames):
    rows = []
    for subset, sample in [('all', frames), ('recorded_growth', frames[frames.tp+frames.fn > 0])]:
        for mode in MODES:
            g = sample[sample['mode'] == mode]
            union = g.tp + g.fp + g.fn
            macro = (g.tp / union.where(union > 0)).fillna(1.).groupby(g.event).mean().mean()
            tp, fp, fn = g[COUNTS].sum()
            rows.append(dict(cohort=subset, mode=mode, events=g.event.nunique(), windows=len(g),
                             predicted_pixels=tp+fp, tp=tp, fp=fp, fn=fn,
                             pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else np.nan, event_macro_iou=macro))
    result = pd.DataFrame(rows)
    baseline = result[result['mode'] == MODES[0]].set_index('cohort')
    for col in ['tp','fp','fn','predicted_pixels','pooled_iou','event_macro_iou']:
        delta = result[col] - result.cohort.map(baseline[col])
        if col.endswith('iou'):
            result['delta_'+col+'_pp'] = delta*100
        else:
            result['delta_'+col] = delta
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed validation-lengths run')
    args = parser.parse_args()
    run = args.run
    # Match the dataset, masks and architecture from this specific run.
    sys.path.insert(0, str((run/'code').resolve()))
    from validate_spread_lengths import ObservedForecasts
    from spread_afba import SpreadCNN

    ref = Path((run/'reference').read_text().strip())
    config = json.loads((ref/'sources.json').read_text())
    windows = pd.read_csv(ref/'val_windows.csv', dtype={'event':str,'component':str})
    if not (windows.role.eq('val').all() and windows.ts.eq(4).all()
            and len(windows)==226 and windows.event.nunique()==13):
        raise ValueError('Unexpected TS4 validation manifest')
    common = None
    for ts in (2, 4, 6):
        f = pd.read_csv(run/f'TS{ts}/spread_frames.csv', dtype={'event':str})
        f = f[f.source.eq('observed')]
        if f.duplicated(KEY+['arm']).any() or set(f.arm) != set(ARMS):
            raise ValueError(f'Unexpected arms or duplicates for TS{ts}')
        keys = set(f[f.arm.eq(ARMS[0])].set_index(KEY).index)
        if keys != set(f[f.arm.eq(ARMS[1])].set_index(KEY).index):
            raise ValueError(f'Unpaired forecasts for TS{ts}')
        common = keys if common is None else common & keys
        if ts == 4:
            archive = f.set_index(KEY+['arm']).sort_index()
    val = windows[windows.set_index(['event','target_date']).index.isin(common)]
    if len(common)!=200 or len(val)!=200 or val.event.nunique()!=13:
        raise ValueError('Expected 200 paired validation days in 13 incidents')
    data = ObservedForecasts(val, run/'observed_inputs', Path(config['prep'])/'cache', ref/'inputs', True, 4)
    device = 'cuda'
    print('GPU', torch.cuda.get_device_name(0), flush=True)
    models = []
    for arm in ARMS:
        model = SpreadCNN(4).to(device)
        checkpoint = torch.load(run/'TS4'/('observed_'+arm)/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model'])
        models.append(model.eval())
    frames, swaps = compare_days(data, models, archive, device)
    summary = summarize(frames)
    out = Path(tempfile.mkdtemp(prefix='ts4-matched-area-',dir=run))
    frames.to_csv(out/'frames.csv', index=False)
    swaps.to_csv(out/'pixel_changes.csv', index=False)
    summary.to_csv(out/'summary.csv', index=False)
    orig = swaps[swaps.comparison.eq('original_change')]
    ranking = swaps[swaps.comparison.eq('equal_area_change')]
    matching_fp = int((ranking.added_fp-ranking.removed_fp).sum())
    original_fp = int((orig.added_fp-orig.removed_fp).sum())
    print(summary.to_string(index=False), flush=True)
    print(f'Net extra FP at 0.5: {original_fp:+,} = equal-area ranking {matching_fp:+,} '
          f'+ changing from baseline area to AFBA area {original_fp-matching_fp:+,}', flush=True)
    print('Results:',out,flush=True)


if __name__ == '__main__':
    main()
