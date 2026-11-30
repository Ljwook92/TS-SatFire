"""Validation-only count oracle: rank with the frozen CNN, supply only each segment's true count."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from segment_counts_ts4 import KEY, allocate, pixel_counts, segments


@torch.inference_mode()
def score(data, head, archived, device, daily_total=False):
    rows = []
    for i, r in enumerate(data.rows, 1):
        x, past, owner = data.inputs(r)
        logits = head(x[None].to(device))[0]
        if not logits.isfinite().all():
            raise ValueError('Nonfinite frozen CNN score')
        baseline = (logits.sigmoid().cpu().ge(.5) & ~past).numpy()
        pos, group = segments(owner.numpy(), past.numpy())
        y = data.truth(r, past).numpy()
        ref = archived.loc[(r.event, r.target_date)]
        if pixel_counts(baseline, y) != tuple(ref[['tp','fp','fn']]):
            raise ValueError(f'Frozen CNN mismatch: {r.event}/{r.target_date}')
        quotas = np.bincount(group[y.ravel()[pos]], minlength=len(np.unique(group)))
        if int(quotas.sum()) != ref.within4km_truth:
            raise ValueError('Archive and oracle candidate footprints differ')
        scores = logits.cpu().numpy()
        oracle = allocate(baseline, scores, pos, group, quotas)
        inside = owner.numpy() >= 0
        tp, fp, fn = pixel_counts(oracle, y)
        _, fp_in, fn_in = pixel_counts(oracle[inside], y[inside])
        if fp_in != fn_in or not np.array_equal(oracle[~inside],baseline[~inside]):
            raise ValueError('Oracle area or outside predictions differ')
        rows.append(dict(event=r.event,date=r.target_date,arm='oracle_count',tp=tp,fp=fp,fn=fn,
                         within4km_truth=int(quotas.sum()),within4km_fn=fn_in,outside_fn=fn-fn_in))
        if daily_total:
            # One pool for all eligible pixels, across all fronts. Same score and tie rule.
            k = int(quotas.sum())
            daily = allocate(baseline, scores, pos, np.zeros_like(group), np.array([k]))
            if (daily[inside].sum()!=k or daily.sum()!=oracle.sum() or
                    not np.array_equal(daily[~inside],oracle[~inside])):
                raise ValueError(f'Unpaired area at {r.event}/{r.target_date}')
            dtp,dfp,dfn = pixel_counts(daily,y)
            _,_,miss_in = pixel_counts(daily[inside],y[inside])
            rows.append(dict(event=r.event,date=r.target_date,arm='daily_total',tp=dtp,fp=dfp,fn=dfn,
                             within4km_truth=k,within4km_fn=miss_in,outside_fn=dfn-miss_in))
        if i%50==0:
            print(f'{i}/{len(data.rows)} paired windows',flush=True)
    return pd.DataFrame(rows)


def report(frames, out, daily_total=False):
    frames = frames.copy()
    frames['actual'] = frames.tp + frames.fn
    union = frames.actual + frames.fp
    frames['iou'] = frames.tp.div(union.where(union>0)).fillna(1.)
    frames.to_csv(out/'frames.csv',index=False)
    summaries = []
    comparisons = []
    for cohort,g in [('all',frames),('growth',frames[frames.actual>0])]:
        if g.empty:
            continue
        for arm,sub in g.groupby('arm',sort=False):
            tp,fp,fn = sub[['tp','fp','fn']].sum()
            summaries.append(dict(cohort=cohort,arm=arm,events=sub.event.nunique(),windows=len(sub),
                                  macro=sub.groupby('event').iou.mean().mean(),
                                  pooled=tp/(tp+fp+fn) if tp+fp+fn else np.nan,fp=fp,fn=fn))
    summary = pd.DataFrame(summaries)
    for cohort,g in summary.groupby('cohort',sort=False):
        by_arm = g.set_index('arm')[['macro','pooled','fp','fn']]
        pairs = [('oracle_count','baseline'),('oracle_count','segment_count')]
        if daily_total:
            pairs = [('daily_total','baseline'),('oracle_count','baseline'),('oracle_count','daily_total')]
        for arm,ref in pairs:
            d = by_arm.loc[arm]-by_arm.loc[ref]
            comparisons.append(dict(cohort=cohort,arm=arm,reference=ref,delta_macro_pp=100*d.macro,
                                    delta_pooled_pp=100*d.pooled,delta_fp=int(d.fp),delta_fn=int(d.fn)))
    changes = pd.DataFrame(comparisons)
    summary.to_csv(out/'summary.csv',index=False)
    changes.to_csv(out/'oracle_deltas.csv',index=False)
    summary['사건별 평균 IoU (pooled IoU)'] = [f'{m:.2%} ({p:.2%})' for m,p in zip(summary.macro,summary.pooled)]
    print(summary.drop(columns=['macro','pooled']).to_string(index=False))
    print('Differences (arm minus reference)')
    print(changes.round(3).to_string(index=False))


def main():
    from matched_area_lengths import validation_windows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segment_run',type=Path)
    parser.add_argument('--daily-total',action='store_true',help='Compare baseline, daily total and segment truth quotas')
    args = parser.parse_args()
    previous = args.segment_run
    lengths = previous.parent
    ref = Path((lengths/'reference').read_text().strip())
    cfg = json.loads((ref/'sources.json').read_text())
    clean,prep = Path(cfg['clean']),Path(cfg['prep'])
    for path,key in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Parent manifest changed: {path}')
    common,_ = validation_windows(prep,lengths)
    val = common[common.ts.eq(4)]
    keys = pd.MultiIndex.from_frame(val[['event','target_date']]).set_names(KEY)
    roles = pd.read_csv(clean/'split.csv',dtype=str).set_index('event',verify_integrity=True)
    if not roles.loc[val.event,'role'].eq('val').all():
        raise ValueError('Expected only validation fires')
    old = pd.read_csv(previous/'dates.csv',dtype={'event':str})
    if set(old.arm) != {'baseline','segment_count'}:
        raise ValueError('Expected both prior validation arms')
    for _,g in old.groupby('arm'):
        g = g.set_index(KEY,verify_integrity=True)
        if len(g)!=len(keys) or not keys.isin(g.index).all():
            raise ValueError('Unpaired archive dates')
        np.testing.assert_array_equal((g.tp+g.fn).loc[keys],val.nan_zero_positives)
    if (len(val),val.event.nunique(),val.nan_zero_positives.gt(0).sum()) != (200,13,141):
        raise ValueError('Unexpected validation cohort')
    snap = Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0] = [str(lengths/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from spread_afba import Forecasts, SpreadCNN
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    head = SpreadCNN(4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    baseline = old[old.arm.eq('baseline')].set_index(KEY)
    oracle = score(Forecasts(val,prep/'cache',ref/'inputs',True,4),head,baseline,'cuda',args.daily_total)
    if args.daily_total:
        old = old[old.arm.eq('baseline')]
    prefix = 'daily-total-' if args.daily_total else 'oracle-counts-'
    out = Path(tempfile.mkdtemp(prefix=prefix,dir=previous))
    oracle.to_csv(out/'oracle_footprint.csv',index=False)
    report(pd.concat([old,oracle],ignore_index=True)[KEY+['arm','tp','fp','fn']],out,args.daily_total)
    print('Results:',out)


if __name__=='__main__':
    main()
