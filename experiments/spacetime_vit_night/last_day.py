"""Score existing AF/BA models on the last day of strictly past/current windows."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATE = ['task', 'event', 'date']
LENGTHS = (2, 4, 6)
OVERLAP = {'camp_fire', 'tubbs_fire', 'creek_fire'}
# Checked against the upstream 2017-2021 ROI lists, validation IDs, AF IDs and BA selectors.
SPLIT_SHA = 'e8f8ca2125249593cf8ce9be20b461d7191cf51c4acd984b376b92a327df4a1a'


def audit_split(parent, manifest):
    path = parent/'code/assets/split.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLIT_SHA:
        raise ValueError('Run snapshot differs from the verified official split')
    split = pd.read_csv(path, dtype={'event': str})
    expected = split.loc[split.event != '24332700', ['event', 'role']]
    actual = manifest[['event', 'role']].drop_duplicates()
    pd.testing.assert_frame_equal(expected.sort_values('event').reset_index(drop=True),
                                  actual.sort_values('event').reset_index(drop=True))
    overlaps = pd.read_csv(parent/'code/assets/overlap.csv')
    if set(overlaps.loc[overlaps.role == 'train', 'test_event']) != OVERLAP:
        raise ValueError('Unexpected overlap audit')


def target_dates(manifest):
    test = manifest[manifest.role.isin(['test_af', 'test_ba'])].copy()
    test['task'] = test.role.str[5:].str.upper()
    test = test.sort_values(DATE)
    if test.duplicated(DATE).any():
        raise ValueError('Duplicate test event-date')
    days = pd.to_datetime(test.date)
    first = days.groupby([test.task, test.event]).shift(5)
    return test.loc[(days-first).dt.days.eq(5), DATE].reset_index(drop=True)


def run_folder(parent, ts, arm):
    if ts == 4:
        return parent if arm == 'night' else parent/'day_control'
    return parent/'lengths_2_4_6'/f'ts{ts}-{arm}'


def counts(pred, truth, known):
    return (int((pred & truth & known).sum()), int((pred & ~truth & known).sum()),
            int((~pred & truth & known).sum()))


@torch.inference_mode()
def evaluate(parent, targets, ts, arm, device):
    from window_run import NightViT, Windows

    cache = parent/'cache'
    run = run_folder(parent, ts, arm)
    ck = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
    if (ck.get('ts', 4), ck.get('day_only', False)) != (ts, arm == 'day'):
        raise ValueError(f'Checkpoint input mismatch in {run}')
    meta = pd.read_csv(run/'summary.csv').query("protocol == 'paper'")
    if (set(meta.task) != {'AF','BA'} or not meta.threshold.eq(.5).all()
            or not meta.checkpoint_epoch.eq(ck['epoch']).all()):
        raise ValueError(f'Archived baseline checkpoint or threshold mismatch in {run}')
    net = NightViT(ts=ts).to(device).eval()
    net.load_state_dict(ck['model'])
    archived = pd.read_csv(run/'window_slots.csv', dtype={'event': str}).query("protocol == 'paper'")
    # Same rule as lengths_report: keep the earliest ending paper window for each target day.
    baseline = archived.sort_values(['end','start']).drop_duplicates(DATE).set_index(DATE)
    eligible = set(targets.itertuples(index=False, name=None))
    dataset = Windows(cache, ['test_af','test_ba'], 'dense', day_only=arm == 'day', ts=ts)
    records = []
    for idx, (event, role, window) in enumerate(dataset.windows):
        task = role[5:].upper()
        day = window[-1].date
        key = (task, event, day)
        if key not in eligible:
            continue
        start = window[0].date
        if (pd.Timestamp(day) - pd.Timestamp(start)).days != ts-1:
            raise ValueError(f'Nonconsecutive window: {key}')
        x, labels, _, _, _ = dataset[idx]
        head = 0 if task == 'AF' else 1
        pred = net(x[head].unsqueeze(0).to(device), head)[0,-1].sigmoid().ge(.5).cpu().numpy()
        truth = labels[head,-1].numpy()
        known = labels[head+2,-1].numpy()
        tp, fp, fn = counts(pred, truth, known)
        old = baseline.loc[key]
        path = run/'maps'/task/event/f'{old.start}_{old.end}.npz'
        slot = int(old.slot)-1
        with np.load(path) as m:
            if str(m['dates'][slot]) != day or not np.array_equal(m['known'][slot], np.packbits(known, axis=-1)):
                raise ValueError(f'Archived target day or pixel mask differs: {path}, {day}')
            old_pred = np.unpackbits(m['pred'][slot], axis=-1).astype(bool)
        old_counts = counts(old_pred, truth, known)
        if old_counts != (old.tp, old.fp, old.fn) or known.sum() != old.known:
            raise ValueError(f'Archived confusion counts differ: {key}')
        records.append(dict(task=task, event=event, date=day, ts=ts, inputs=arm,
                            start=start, end=day, previous_start=old.start, previous_end=old.end,
                            known=int(known.sum()), tp=tp, fp=fp, fn=fn,
                            previous_tp=old_counts[0], previous_fp=old_counts[1], previous_fn=old_counts[2]))
        if len(records)%100 == 0:
            print(f'TS={ts} {arm}: {len(records)}/{len(eligible)}', flush=True)
    frame = pd.DataFrame(records)
    pd.testing.assert_frame_equal(frame[DATE].sort_values(DATE).reset_index(drop=True), targets)
    return frame


def summarize(frame):
    summaries, events = [], []
    for cohort, part in [('AF_all', frame[frame.task == 'AF']),
                         ('AF_without_overlap', frame[(frame.task == 'AF') & ~frame.event.isin(OVERLAP)]),
                         ('BA_all', frame[frame.task == 'BA'])]:
        for (ts, arm), rows in part.groupby(['ts','inputs']):
            summary = dict(cohort=cohort, ts=ts, inputs=arm, events=rows.event.nunique(), dates=len(rows))
            event = rows.groupby('event').size().rename('dates').to_frame()
            for name, prefix in [('previous', 'previous_'), ('last', '')]:
                tallies = rows[[prefix+k for k in ['tp','fp','fn']]].copy()
                tallies.columns = ['tp','fp','fn']
                union = tallies.sum(axis=1)
                iou = tallies.tp.div(union.where(union > 0)).fillna(1.)
                event[name+'_mean_iou'] = iou.groupby(rows.event).mean()
                summary[name+'_macro'] = event[name+'_mean_iou'].mean()
                summary[name+'_pooled'] = tallies.tp.sum()/union.sum() if union.sum() else 1.
                summary.update({name+'_'+k:int(v) for k,v in tallies.sum().items()})
            for metric in ('macro','pooled'):
                summary['delta_'+metric+'_pp'] = 100*(summary['last_'+metric]-summary['previous_'+metric])
            event['delta_pp'] = 100*(event.last_mean_iou-event.previous_mean_iou)
            events.append(event.reset_index().assign(cohort=cohort, ts=ts, inputs=arm))
            summaries.append(summary)
    return pd.DataFrame(summaries), pd.concat(events, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    parent, out = args.parent, args.out
    snap = parent/'lengths_2_4_6/code'
    sys.path[:0] = [str(snap), str(snap/'shared')]
    manifest = pd.read_csv(parent/'cache/manifest.csv', dtype={'event': str})
    audit_split(parent, manifest)
    targets = target_dates(manifest)
    sizes = targets.groupby('task').agg(events=('event','nunique'), dates=('date','size'))
    if sizes.to_dict('index') != {'AF':{'events':17,'dates':85},'BA':{'events':24,'dates':699}}:
        raise ValueError(f'Unexpected common evaluation cohort: {sizes}')
    targets.to_csv(out/'targets.csv', index=False)
    frames = []
    for ts in LENGTHS:
        for arm in ('day', 'night'):
            frame = evaluate(parent, targets, ts, arm, 'cuda')
            frame.to_csv(out/f'ts{ts}-{arm}.csv', index=False)
            frames.append(frame)
    summary, events = summarize(pd.concat(frames, ignore_index=True))
    events.to_csv(out/'events.csv', index=False)
    summary.to_csv(out/'comparison.csv', index=False)
    print(summary.iloc[:, :5].join(summary[['previous_macro','last_macro','delta_macro_pp',
          'previous_pooled','last_pooled','delta_pooled_pp']]).to_string(index=False, float_format='%.4f'))
    print(out/'comparison.csv')


if __name__ == '__main__':
    main()
