"""Compare same-day BA updates with carrying forward yesterday's frozen TS4 prediction."""
import argparse
from datetime import date, timedelta
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from last_day import DATE, audit_split, counts, target_dates


def yesterday(day):
    return (date.fromisoformat(day) - timedelta(days=1)).isoformat()


def bordering(burned):
    """Unburned cells sharing an edge or corner with observed prior BA."""
    h, w = burned.shape
    padded = np.pad(burned, 1)
    neighbors = np.zeros_like(burned)
    for i in range(3):
        for j in range(3):
            neighbors |= padded[i:i+h, j:j+w]
    return neighbors & ~burned


def score_pair(old, today, event, day):
    prev_pred, prev_truth, prev_known = old
    pred, truth, known = today
    paired = known & prev_known
    new_truth = truth & ~prev_truth
    ring = bordering(prev_truth & prev_known)
    rows = []
    for model, decision in [('carry', prev_pred), ('update', pred)]:
        additions = decision & ~prev_pred
        for task, estimate, target, valid in [
            ('total_BA', decision, truth, known),
            ('new_BA', additions, new_truth, paired),
            ('adjacent_new_BA', additions, new_truth, paired & ring),
        ]:
            tp, fp, fn = counts(estimate, target, valid)
            rows.append(dict(event=event, date=day, model=model, task=task, known=int(valid.sum()),
                             tp=tp, fp=fp, fn=fn))
    return rows


@torch.inference_mode()
def iter_pairs(cache, net, targets, device):
    from window_run import Windows

    dataset = Windows(cache, ['test_ba'], 'dense', day_only=False, ts=4)
    eligible = set(targets[['event', 'date']].itertuples(index=False, name=None))
    needed = eligible | {(e, yesterday(d)) for e, d in eligible}
    prev_key, old = None, None
    delivered = 0
    for idx, (event, _, window) in enumerate(dataset.windows):
        end = window[-1].date
        key = (event, end)
        if key not in needed:
            continue
        if (date.fromisoformat(end) - date.fromisoformat(window[0].date)).days != 3:
            raise ValueError(f'Incomplete four-day window: {key}')
        x, labels, *_ = dataset[idx]
        pred = net(x[1].unsqueeze(0).to(device), 1)[0,-1].sigmoid().ge(.5).cpu().numpy()
        today = pred, labels[1,-1].numpy().copy(), labels[3,-1].numpy().copy()
        if key in eligible:
            if prev_key != (event, yesterday(end)):
                raise ValueError(f'Prior prediction unavailable: {key}')
            yield event, end, old, today, window[-2:]
            delivered += 1
            if delivered % 100 == 0:
                print(f'{delivered}/{len(eligible)} dates', flush=True)
        old, prev_key = today, key
    if delivered != len(eligible):
        raise ValueError('Incomplete target coverage')


def run_pairs(cache, net, targets, device):
    rows = []
    for event, day, old, today, _ in iter_pairs(cache, net, targets, device):
        rows.extend(score_pair(old, today, event, day))
    return pd.DataFrame(rows)


def summarize(rows):
    records = []
    for (task, model), part in rows.groupby(['task', 'model'], sort=False):
        for cohort in (['all'] if task=='total_BA' else ['all', 'observed_growth']):
            data = part if cohort == 'all' else part[part.tp+part.fn > 0]
            union = data.tp+data.fp+data.fn
            frame_iou = data.tp.div(union.where(union>0)).fillna(1.)
            # Retain original total-BA convention. No paired support is unscorable for change.
            if task != 'total_BA':
                frame_iou = frame_iou.where(data.known > 0)
            tp, fp, fn = (int(data[k].sum()) for k in ['tp','fp','fn'])
            by_event = frame_iou.groupby(data.event).mean().dropna()
            records.append(dict(task=task, cohort=cohort, model=model,
                                events=len(by_event), scored_dates=frame_iou.count(),
                                event_macro_iou=by_event.mean(),
                                pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else np.nan,
                                pooled_recall=tp/(tp+fn) if tp+fn else np.nan, tp=tp, fp=fp, fn=fn))
    return pd.DataFrame(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('last_day_run', type=Path)
    args = p.parse_args()
    previous = args.last_day_run
    parent = previous.parent.parent
    snap = parent/'lengths_2_4_6/code'
    sys.path[:0] = [str(snap), str(snap/'shared')]
    from window_run import NightViT

    manifest = pd.read_csv(parent/'cache/manifest.csv', dtype={'event':str})
    audit_split(parent, manifest)
    targets = target_dates(manifest).query("task=='BA'").reset_index(drop=True)
    saved = pd.read_csv(previous/'ts4-night.csv', dtype={'event':str}).query("task=='BA'").sort_values(DATE)
    pd.testing.assert_frame_equal(targets, saved[DATE].reset_index(drop=True))
    if len(targets)!=699 or targets.event.nunique()!=24:
        raise ValueError('Expected the 24-fire, 699-date BA cohort')
    print('Current GPU:', torch.cuda.get_device_name(0), flush=True)
    ck = torch.load(parent/'best.pt', map_location='cpu', weights_only=True)
    meta = pd.read_csv(parent/'summary.csv').query("protocol=='paper' and task=='BA'").iloc[0]
    if (ck.get('day_only', False) or ck.get('ts',4)!=4 or ck['epoch']!=meta.checkpoint_epoch
            or meta.threshold!=.5):
        raise ValueError('Unexpected checkpoint or decision threshold')
    net = NightViT(ts=4).to('cuda').eval()
    net.load_state_dict(ck['model'])
    rows = run_pairs(parent/'cache', net, targets, 'cuda')
    cols = ['event','date','known','tp','fp','fn']
    actual = rows.query("task=='total_BA' and model=='update'").sort_values(['event','date'])
    pd.testing.assert_frame_equal(actual[cols].reset_index(drop=True), saved[cols].reset_index(drop=True))
    result = summarize(rows)
    out = Path(tempfile.mkdtemp(prefix='ba-growth-', dir=previous))
    rows.to_csv(out/'per_date.csv', index=False)
    result.to_csv(out/'summary.csv', index=False)
    print(result.to_string(index=False, float_format='%.4f'))
    print(out/'summary.csv')


if __name__ == '__main__':
    main()
