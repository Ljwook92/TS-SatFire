"""Validation diagnostic: true segment shares at the frozen CNN's predicted daily area."""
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
from tcn_segment_shares import quotas_for_budget, report


def true_share_map(base, logits, pos, group, y):
    cap = np.bincount(group)
    count = np.bincount(group[y.ravel()[pos]], minlength=len(cap))
    k = int(base.ravel()[pos].sum())
    total = int(count.sum())
    spill = 0
    capacity_limited = bool(total and np.any(k*count.astype(np.int64) > total*cap.astype(np.int64)))
    if not total or not k:
        # Shares are undefined without in-footprint growth. Preserve the exact original map.
        pred = base.copy()
    else:
        positive = count > 0
        positive_budget = min(k, int(cap[positive].sum()))
        q = np.zeros_like(cap)
        q[positive] = quotas_for_budget(np.log(count[positive].astype(float)), cap[positive], positive_budget)
        spill = k-positive_budget
        if spill:
            # All positive-share segments are full. The truth shares cannot place the
            # remaining budget. Use CNN rank alone across zero-share segments.
            allowed = pos[~positive[group]]
            order = np.lexsort((allowed,-logits.ravel()[allowed]))
            chosen = group[~positive[group]][order[:spill]]
            q += np.bincount(chosen,minlength=len(q))
        pred = allocate(base,logits,pos,group,q)
    if pred.ravel()[pos].sum()!=k or pred.sum()!=base.sum():
        raise ValueError('Oracle changed the forecast area')
    return pred, dict(budget4km=k,actual4km=total,segments=len(cap),undefined_share=total==0,
                      capacity_limited=capacity_limited,spill_pixels=spill)


@torch.inference_mode()
def evaluate(data, head, archive, device):
    records = []
    for i,r in enumerate(data.rows,1):
        x,past,owner = data.inputs(r)
        score = head(x[None].to(device))[0]
        if not score.isfinite().all():
            raise ValueError('Nonfinite frozen logits')
        base = (score.sigmoid().cpu().ge(.5)&~past).numpy()
        y = data.truth(r,past).numpy()
        key = (r.event,r.target_date)
        old = archive.loc[key]
        if pixel_counts(base,y)!=tuple(old[['tp','fp','fn']]):
            raise ValueError(f'Baseline differs at {key}')
        owner = owner.numpy()
        pos,g = segments(owner,past.numpy())
        pred,info = true_share_map(base,score.cpu().numpy(),pos,g,y)
        if (not np.array_equal(pred[owner<0],base[owner<0]) or
                (info['budget4km'],info['segments'])!=(old.budget4km,old.segments)):
            raise ValueError(f'Changed candidate geometry or outside mask at {key}')
        tp,fp,fn = pixel_counts(pred,y)
        records.append(dict(event=r.event,date=r.target_date,arm='true_shares',tp=tp,fp=fp,fn=fn,**info))
        if i%50==0:
            print(f'{i}/{len(data.rows)} paired validation windows',flush=True)
    return pd.DataFrame(records)


def main():
    from matched_area_lengths import validation_windows
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tcn_run',type=Path)
    previous=p.parse_args().tcn_run
    lengths=previous.parent
    ref=Path((lengths/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    prep,clean=Path(cfg['prep']),Path(cfg['clean'])
    for path,name in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[name]:
            raise ValueError(f'Parent manifest changed: {path}')
    common,_=validation_windows(prep,lengths)
    val=common[common.ts.eq(4)]
    keys=pd.MultiIndex.from_frame(val[['event','target_date']]).set_names(KEY)
    split=pd.read_csv(clean/'split.csv',dtype=str).set_index('event',verify_integrity=True)
    if (not split.loc[val.event,'role'].eq('val').all() or len(val)!=200 or val.event.nunique()!=13
            or val.nan_zero_positives.gt(0).sum()!=141):
        raise ValueError('Unexpected validation cohort')
    old=pd.read_csv(previous/'dates.csv',dtype={'event':str})
    if set(old.arm)!={'baseline','tcn_shares'}:
        raise ValueError('Expected frozen CNN and TCN validation results')
    arms={}
    for name,sub in old.groupby('arm'):
        f=sub.set_index(KEY,verify_integrity=True)
        if len(f)!=len(keys) or not keys.isin(f.index).all():
            raise ValueError('Archive dates mismatch')
        arms[name]=f.loc[keys]
        np.testing.assert_array_equal((f.tp+f.fn).loc[keys],val.nan_zero_positives)
    for field in ['budget4km','segments']:
        pd.testing.assert_series_equal(arms['baseline'][field],arms['tcn_shares'][field])
    np.testing.assert_array_equal(arms['baseline'].tp+arms['baseline'].fp,arms['tcn_shares'].tp+arms['tcn_shares'].fp)
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(lengths/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from spread_afba import Forecasts,SpreadCNN
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    head=SpreadCNN(4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    oracle=evaluate(Forecasts(val,prep/'cache',ref/'inputs',True,4),head,arms['baseline'],'cuda')
    out=Path(tempfile.mkdtemp(prefix='oracle-fixed-area-',dir=previous))
    oracle.to_csv(out/'oracle_audit.csv',index=False)
    fields=KEY+['arm','tp','fp','fn','budget4km']
    frames=pd.concat([old[fields],oracle[fields]],ignore_index=True)
    frames['actual']=frames.tp+frames.fn
    frames['predicted']=frames.tp+frames.fp
    union=frames.actual+frames.fp
    frames['iou']=frames.tp.div(union.where(union.gt(0))).fillna(1.)
    report(frames,out)
    totals=pd.read_csv(out/'summary.csv')
    comparisons=[]
    for cohort,g in totals.groupby('cohort',sort=False):
        scores=g.set_index('arm')[['macro','pooled','fp','fn']]
        for other in ('baseline','tcn_shares'):
            diff=scores.loc['true_shares']-scores.loc[other]
            comparisons.append(dict(cohort=cohort,reference=other,delta_macro_pp=100*diff.macro,
                                    delta_pooled_pp=100*diff.pooled,delta_fp=int(diff.fp),delta_fn=int(diff.fn)))
    delta=pd.DataFrame(comparisons)
    delta.to_csv(out/'oracle_deltas.csv',index=False)
    print('True shares minus each reference')
    print(delta.round(3).to_string(index=False))
    print('Undefined-share windows:',oracle.undefined_share.sum(),'| capacity-limited windows:',
          oracle.capacity_limited.sum(),'| overflow windows:',oracle.spill_pixels.gt(0).sum(),
          '| overflow pixels:',oracle.spill_pixels.sum())
    print('Results:',out)


if __name__=='__main__':
    main()
