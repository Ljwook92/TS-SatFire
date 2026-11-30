"""Frozen TS2 label and observation-date boundary models on the archived TS4 test cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from matched_area_ts4 import compare_days, counts

KEY = ['event', 'target_date']
MODES = ['TS4_label_afba_05', 'TS2_label_afba_05', 'TS2_observed_afba_05', 'TS2_observed_afba_equal_area']


def paired_windows(prep, ref, clean):
    windows = pd.read_csv(prep/'code/assets/windows.csv.gz', dtype={'event': str})
    old = pd.read_csv(ref/'test_windows.csv', dtype={'event': str})
    official = windows[windows.split.eq('test') & windows.calendar_consecutive]
    cols = KEY + ['target_index','last_input','label_sel','nan_zero_positives']
    def indexed(frame):
        return frame[cols].set_index(KEY,verify_integrity=True).sort_index()
    anchor = indexed(old)
    pd.testing.assert_frame_equal(anchor,indexed(official[official.ts.eq(4)]))
    ts2 = official[official.ts.eq(2)]
    val = ts2[ts2.set_index(KEY).index.isin(anchor.index)].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(anchor,indexed(val))
    split = pd.read_csv(clean/'split.csv',dtype=str)
    events = set(val.event)
    test_groups = split[split.event.isin(events)]
    dev_groups = split[split.role.isin(['train','val'])]
    active = val[val.nan_zero_positives.gt(0)]
    if (len(events)!=24 or len(val)!=730 or len(active)!=551 or active.event.nunique()!=21 or
            set(test_groups.role)!={'test_ba'} or set(test_groups.event)!=events or
            set(test_groups.component) & set(dev_groups.component) or
            not (pd.to_datetime(val.target_date)-pd.to_datetime(val.last_input)).dt.days.eq(1).all() or
            not (pd.to_datetime(val.target_date)-pd.to_datetime(val.first_input)).dt.days.eq(2).all()):
        raise ValueError('Unexpected test cohort, split or input dates')
    return val


def reference_frames(rows, cache, ref):
    archived = pd.read_csv(ref/'test_frames.csv',dtype={'event':str})
    old = archived[archived.arm.eq('boundary_afba')].set_index(['event','date'],verify_integrity=True)
    result = []
    # Rescore the archived TS4 maps against the exact cached target rasters used for TS2.
    for r in rows.itertuples():
        with np.load(cache/r.event/f'{r.target_index:03d}.npz') as z:
            y = np.unpackbits(z['new']).reshape(256,256).astype(bool)
            if str(z['date'])!=r.target_date or y.sum()!=r.nan_zero_positives:
                raise ValueError(f'Target mismatch: {r.event}/{r.target_date}')
        with np.load(ref/'boundary_afba/maps/test'/r.event/(r.target_date+'.npz')) as z:
            if str(z['issued'])!=r.last_input or str(z['target'])!=r.target_date:
                raise ValueError('Archived TS4 map date mismatch')
            pred = np.unpackbits(z['prediction'],axis=-1).astype(bool)
        c = counts(pred,y)
        if pred.shape!=y.shape or c!=tuple(old.loc[(r.event,r.target_date),['tp','fp','fn']]):
            raise ValueError(f'TS4 map or scores differ: {r.event}/{r.target_date}')
        result.append((r.event,r.target_date,*c))
    return pd.DataFrame(result,columns=['event','date','tp','fp','fn'])


def summarize(frames):
    summary,events = [],[]
    for cohort,group in [('all',frames),('recorded_growth',frames[frames.tp+frames.fn>0])]:
        for mode in MODES:
            f=group[group['mode'].eq(mode)].copy()
            union=f.tp+f.fp+f.fn
            f['iou']=f.tp.div(union.where(union.gt(0))).fillna(1.)
            by_event=f.groupby('event',as_index=False).agg(mean_iou=('iou','mean'),windows=('iou','size'),
                                                           tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'))
            events.append(by_event.assign(cohort=cohort,mode=mode))
            tp,fp,fn=f[['tp','fp','fn']].sum()
            summary.append(dict(cohort=cohort,mode=mode,events=len(by_event),windows=len(f),
                                event_macro_iou=by_event.mean_iou.mean(),pooled_iou=tp/(tp+fp+fn),
                                tp=tp,fp=fp,fn=fn))
    table=pd.DataFrame(summary)
    baseline=table[table['mode'].eq(MODES[0])].set_index('cohort')
    for k in ('fp','fn','event_macro_iou','pooled_iou'):
        delta=table[k]-table.cohort.map(baseline[k])
        table['delta_'+k+('_pp' if k.endswith('iou') else '')]=delta*(100 if k.endswith('iou') else 1)
    return table,pd.concat(events,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
    ref=Path((run/'reference').read_text().strip())
    config=json.loads((ref/'sources.json').read_text())
    clean,prep,raw=(Path(config[k]) for k in ('clean','prep','raw'))
    for file,key in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=config[key]:
            raise ValueError(f'Source changed: {file}')
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from clean_ts4 import dataset
    from window_run import NightViT
    from spread_afba import SpreadCNN, write_maps, evaluate, Forecasts
    from validate_spread_lengths import ObservedForecasts
    from observed_boundary import build_event, preparation
    from af_rise_validation import verify_grid

    rows=paired_windows(prep,ref,clean)
    truth_cache=prep/'cache'
    ts4=reference_frames(rows,truth_cache,ref)
    ts2=run/'TS2'
    net=NightViT(ts=2).cuda().eval()
    ck=torch.load(ts2/'vit/best.pt',map_location='cpu',weights_only=True)
    if ck['ts']!=2 or ck['day_only']:
        raise ValueError('Expected a TS2 day/night ViT')
    net.load_state_dict(ck['model'])
    def load_head(name):
        model=SpreadCNN(2).cuda().eval()
        checkpoint=torch.load(ts2/name/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model'])
        return model

    label_head=load_head('label_boundary_afba')
    obs_heads=[load_head('observed_'+a) for a in ['boundary','boundary_afba']]
    out=Path(tempfile.mkdtemp(prefix='official-ts2-three-',dir=run))
    print('GPU',torch.cuda.get_device_name(0),'| output',out,flush=True)
    fir=pd.read_csv(prep/'code/assets/firms.csv.gz',dtype={'event':str})
    points=dict(tuple(fir[fir.event.isin(rows.event)].groupby(['event','acq_date'])))
    mod=preparation(prep/'code')
    with tempfile.TemporaryDirectory(prefix='inputs-',dir=out) as tmp:
        proxy,maps=Path(tmp)/'observed',Path(tmp)/'afba'
        for event,g in rows.groupby('event'):
            print('Test boundary',event,flush=True)
            verify_grid(raw,clean/'cache',event)
            build_event(event,g,raw,prep,points,proxy,mod)
        print('TS2 day/night AF+BA inference',flush=True)
        write_maps(net,dataset(clean/'cache',['test_ba'],ts=2),rows,maps,'cuda',2)
        del net
        label=evaluate(label_head,Forecasts(rows,truth_cache,maps,True,2),'cuda')
        observed=ObservedForecasts(rows,proxy,truth_cache,maps,True,2)
        obs,swaps=compare_days(observed,obs_heads,None,'cuda')

    obs=obs[obs['mode'].isin(['afba_05','afba_equal_area'])].copy()
    obs['mode']='TS2_observed_'+obs['mode']
    frames=pd.concat([ts4.assign(mode=MODES[0]),label.assign(mode=MODES[1]),obs],ignore_index=True)
    frames['predicted_pixels']=frames.tp+frames.fp
    keys=['event','date']
    truth=(ts4.tp+ts4.fn).set_axis(ts4.set_index(keys).index).sort_index()
    for name in MODES:
        f=frames[frames['mode']==name].set_index(keys,verify_integrity=True)
        pd.testing.assert_series_equal((f.tp+f.fn).sort_index(),truth,check_names=False)
    table,events=summarize(frames)
    frames.to_csv(out/'frames.csv',index=False)
    table.to_csv(out/'summary.csv',index=False)
    events.to_csv(out/'events.csv',index=False)
    swaps.to_csv(out/'observed_pixel_changes.csv',index=False)
    table['사건별 평균 IoU (pooled IoU)']=[f'{a:.2%} ({b:.2%})' for a,b in zip(table.event_macro_iou,table.pooled_iou)]
    print(table[['cohort','mode','events','windows','사건별 평균 IoU (pooled IoU)','fp','fn','delta_fp','delta_fn']].to_string(index=False))
    print('Results:',out,flush=True)


if __name__=='__main__':
    main()
