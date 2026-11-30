"""Retrain only the TS4 spread head with a one-calendar-day delay on label geometry."""
import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

KEY = ['event','date']
FIXED = [2,3,4,7,9,12,13,16,18,19]


def delayed_masks(cache, event, index, day):
    empty = np.zeros((256,256),dtype=bool)
    if not index:
        return empty, empty, None
    with np.load(cache/event/f'{index-1:03d}.npz') as z:
        source = date.fromisoformat(str(z['date']))
        if source >= day:
            raise ValueError(f'Duplicate or unordered observation: {event}/{day}')
        past = np.unpackbits(z['past']).reshape(256,256).astype(bool)
        recent = (np.unpackbits(z['new']).reshape(256,256).astype(bool)
                  if day-source == timedelta(days=1) else empty)
    return past, recent, source


def build_event(event, rows, raw, prep, points, dest, mod):
    import rasterio
    folder=dest/event
    folder.mkdir(parents=True,exist_ok=True)
    paths=sorted((raw/event/'VIIRS_Day').glob('[0-9]*.tif'))
    required={i for target in rows.target_index for i in range(target-4,target)}
    if min(required)<0 or max(required)>=len(paths):
        raise ValueError(f'Missing input images for {event}')
    grid=None
    audit=[]
    for i in sorted(required):
        path=paths[i]
        day=date.fromisoformat(path.name[:10])
        with rasterio.open(path) as ds:
            ref=dict(full=ds.transform,crop=ds.window_transform(mod.CROP),crs=ds.crs,shape=ds.shape)
            if grid is None:
                xy,tr=mod.geometry(ref)
                grid=ref
            if ref!=grid:
                raise ValueError(f'Grid changed at {path}')
            i4=mod.aligned(ds,[4],ref)[0]
        past,new,source=delayed_masks(prep/'cache',event,i,day)
        previous=np.full_like(i4,np.nan)
        if source==day-timedelta(days=1):
            if paths[i-1].name[:10]!=str(source):
                raise ValueError('Raw image date differs from boundary cache')
            with rasterio.open(paths[i-1]) as ds:
                previous=mod.aligned(ds,[4],ref)[0]
        aux=path.parent.parent/'FirePred'/path.name.replace('VIIRS_Day','FirePred')
        with rasterio.open(aux) as ds:
            env=mod.aligned(ds,range(1,20),ref,[5,11,14,17])
        x,owner=mod.local_features(xy,tr,points.get((event,str(day))),past,new,env,i4,previous)
        with np.load(prep/'cache'/event/f'{i:03d}.npz') as original:
            if str(original['date'])!=str(day) or not np.array_equal(x[FIXED],original['local'][FIXED]):
                raise ValueError(f'An environmental input changed: {event}/{day}')
        np.savez(folder/f'{i:03d}.npz',date=str(day),local=x,owner=owner,past=np.packbits(past))
        audit.append((event,str(day),str(source) if source else '',int(past.sum()),int(new.sum())))
    return audit


def summarize(frames):
    rows=[]
    for cohort,g in [('all',frames),('recorded_growth',frames[frames.tp+frames.fn>0])]:
        for mode,sub in g.groupby('mode',sort=False):
            union=sub.tp+sub.fp+sub.fn
            macro=(sub.tp/union.where(union>0)).fillna(1.).groupby(sub.event).mean().mean()
            tp,fp,fn=sub[['tp','fp','fn']].sum()
            rows.append(dict(cohort=cohort,mode=mode,events=sub.event.nunique(),windows=len(sub),
                             macro=macro,pooled=tp/(tp+fp+fn),tp=tp,fp=fp,fn=fn))
    result=pd.DataFrame(rows)
    ref=result[result['mode'].eq('original')].set_index('cohort')
    for metric in ['macro','pooled','fp','fn']:
        delta=result[metric]-result.cohort.map(ref[metric])
        result['delta_'+metric+('_pp' if metric in ('macro','pooled') else '')]=(
            delta*100 if metric in ('macro','pooled') else delta)
    return result


def main():
    import torch
    from matched_area_lengths import validation_windows

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
    ref=Path((run/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    clean,prep,raw=(Path(cfg[k]) for k in ('clean','prep','raw'))
    for path,k in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[k]:
            raise ValueError(f'Parent inputs changed: {path}')
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    import spread_afba as spread
    from observed_boundary import preparation
    from validate_spread_lengths import ObservedForecasts, frames_for_ts

    rows=frames_for_ts(prep,clean,ref)
    order=pd.read_csv(ref/'training_windows.csv',dtype={'event':str})
    tr=rows[(rows.role=='train') & rows.ts.eq(4)].set_index(['event','target_date']).loc[
        order.set_index(['event','target_date']).index].reset_index()
    val=rows[(rows.role=='val') & rows.ts.eq(4)]
    common,_=validation_windows(prep,run)
    common=common[common.ts.eq(4)]
    scored=val[val.set_index(['event','target_date']).index.isin(common.set_index(['event','target_date']).index)]
    if (len(tr),len(val),len(scored),scored.event.nunique(),len(scored[scored.nan_zero_positives.gt(0)]))!=(1408,226,200,13,141):
        raise ValueError('Unexpected train, selection or evaluation windows')

    print('GPU',torch.cuda.get_device_name(0),flush=True)
    out=Path(tempfile.mkdtemp(prefix='ts4-label-lag1-',dir=run))
    print('Results:',out,flush=True)
    maps=ref/'inputs'  # frozen incident OOF maps for training and frozen ViT maps for validation
    control=spread.SpreadCNN(4).cuda().eval()
    control.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    base=spread.evaluate(control,spread.Forecasts(scored,prep/'cache',maps,True,4),'cuda')
    archived=pd.read_csv(ref/'val_frames.csv',dtype={'event':str}).query("arm=='boundary_afba'").set_index(KEY)
    metrics=['tp','fp','fn']
    pd.testing.assert_frame_equal(base.set_index(KEY)[metrics],archived.loc[base.set_index(KEY).index,metrics])
    print('Reproduced baseline on 200 paired windows.',flush=True)
    del control
    mod=preparation(prep/'code')
    both=pd.concat([tr,val],ignore_index=True)
    firms=pd.read_csv(prep/'code/assets/firms.csv.gz',dtype={'event':str})
    points=dict(tuple(firms[firms.event.isin(both.event)].groupby(['event','acq_date'])))
    with tempfile.TemporaryDirectory(prefix='lag1-inputs-',dir=out) as tmp:
        cache=Path(tmp)
        audit=[]
        for n,(e,g) in enumerate(both.groupby('event'),1):
            if n==1 or n%10==0:
                print(f'Preparing delayed history for fire {n}/{both.event.nunique()}',flush=True)
            audit.extend(build_event(e,g,raw,prep,points,cache,mod))
        pd.DataFrame(audit,columns=['event','input_date','latest_boundary','past_area','new_area']).to_csv(
            out/'boundary_dates.csv',index=False)
        def data(f):
            return ObservedForecasts(f,cache,prep/'cache',maps,True,4)
        spread.fit_head(data(tr),data(val),out/'lag1','cuda')
        model=spread.SpreadCNN(4).cuda().eval()
        model.load_state_dict(torch.load(out/'lag1/best.pt',map_location='cpu',weights_only=True)['model'])
        lag=spread.evaluate(model,data(scored),'cuda')
    pd.testing.assert_frame_equal(base[KEY],lag[KEY])
    pd.testing.assert_series_equal(base.tp+base.fn,lag.tp+lag.fn)
    frames=pd.concat([base.assign(mode='original'),lag.assign(mode='lag1')],ignore_index=True)
    frames.to_csv(out/'frames.csv',index=False)
    table=summarize(frames)
    table.to_csv(out/'summary.csv',index=False)
    table['사건별 평균 IoU (pooled IoU)']=[f'{m:.2%} ({p:.2%})' for m,p in zip(table.macro,table.pooled)]
    print(table[['cohort','mode','events','windows','사건별 평균 IoU (pooled IoU)','fp','fn',
                 'delta_macro_pp','delta_pooled_pp','delta_fp','delta_fn']].to_string(index=False))
    print('Results:',out)


if __name__=='__main__':
    main()
