"""Validation-only TS2/4/6 paired boundary and AF/BA experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import clean_ts4 as clean_vit
import spread_afba as spread
from observed_boundary import build_event, preparation

LENGTHS = (4,2,6)
KEY = ['event','date']


class ObservedForecasts(spread.Forecasts):
    def __init__(self, rows, proxy, truth_cache, maps, augmented, ts):
        super().__init__(rows,proxy,maps,augmented,ts)
        self.truth_cache = truth_cache

    def truth(self,r,past):
        # A positive under the proxy exclusion mask still counts as a false negative.
        with np.load(self.truth_cache/r.event/f'{r.target_index:03d}.npz') as z:
            y = np.unpackbits(z['new']).reshape(256,256).astype(bool)
            if str(z['date'])!=r.target_date or y.sum()!=r.nan_zero_positives:
                raise ValueError(f'Forecast truth mismatch {r.event}/{r.target_date}')
        return torch.from_numpy(y)


def frames_for_ts(cache, clean, reference):
    w = pd.read_csv(cache/'code/assets/windows.csv.gz',dtype={'event':str})
    groups = pd.read_csv(clean/'split.csv',dtype=str)
    rows = w[w.ts.isin(LENGTHS)&w.calendar_consecutive].merge(
        groups[groups.role.isin(['train','val'])],on='event',validate='many_to_one')
    if (not rows.role.eq(rows.split).all() or rows.groupby('component').role.nunique().max()!=1 or
            rows.duplicated(['ts','event','target_date']).any() or
            not (pd.to_datetime(rows.target_date)-pd.to_datetime(rows.last_input)).dt.days.eq(1).all() or
            not (pd.to_datetime(rows.target_date)-pd.to_datetime(rows.first_input)).dt.days.eq(rows.ts).all()):
        raise ValueError('Invalid incident partition or windows')
    for name, role in [('training_windows','train'),('val_windows','val')]:
        old = pd.read_csv(reference/f'{name}.csv',dtype={'event':str,'component':str})
        cols = ['event','target_date','target_index','nan_zero_positives','component']
        def comparable(f):
            return f[cols].sort_values(cols[:2]).reset_index(drop=True)
        pd.testing.assert_frame_equal(comparable(old),comparable(rows[(rows.ts==4)&(rows.role==role)]))
    counts = rows[rows.role=='val'].groupby('ts').event.agg(['nunique','size'])
    if counts.to_numpy().tolist()!=[[13,252],[13,226],[13,200]]:
        raise ValueError(f'Unexpected validation cohort: {counts}')
    return rows


def vit_maps(ts,train,val,clean,reference,dest,epochs,batch):
    from window_run import NightViT
    cache = clean/'cache'
    data = clean_vit.dataset(cache,['val'],ts=ts)
    maps = reference/'inputs' if ts==4 else dest/'inputs'
    modeldir = clean if ts==4 else dest/'vit'
    if ts!=4:
        modeldir.mkdir(exist_ok=True)
    if ts!=4 and not (modeldir/'best.pt').exists():
        clean_vit.train(cache,modeldir,'cuda',epochs,batch,ts)
    ck = torch.load(modeldir/'best.pt',map_location='cpu',weights_only=True)
    if ck['ts']!=ts or ck['day_only']:
        raise ValueError('Wrong clean ViT checkpoint')
    net = NightViT(ts=ts).cuda().eval()
    net.load_state_dict(ck['model'])
    issue = val[['event','last_input']].rename(columns={'last_input':'date'})
    metrics = clean_vit.score(net,data,'cuda').merge(issue,on=KEY,validate='many_to_one')
    if len(metrics)!=2*len(val):
        raise ValueError('Missing AF/BA validation days')
    metrics.to_csv(dest/'vit_frames.csv',index=False)
    if ts!=4:
        spread.write_maps(net,data,val,maps,'cuda',ts)
    del net
    if ts!=4:
        all_train = clean_vit.dataset(cache,['train'],ts=ts)
        meta = pd.read_csv(cache/'manifest.csv',dtype={'event':str})
        folds = train.component.map(spread.fold_assignment(train))
        train.assign(fold=folds).to_csv(dest/'training_windows.csv',index=False)
        for k in (0,1):
            fit = set(train.loc[folds!=k,'event'])
            hold = train[folds==k]
            if fit.intersection(hold.event) or set(train.loc[folds!=k,'component']).intersection(hold.component):
                raise ValueError('OOF incident overlap')
            net,mu,sd = spread.oof_model(all_train,meta,fit,dest/f'fold_{k}','cuda',ts)
            subset = spread.restrict(all_train,set(hold.event))
            subset.mu,subset.sd = mu,sd
            spread.write_maps(net,subset,hold,maps,'cuda',ts)
            del net
    for r in pd.concat([train,val]).itertuples():
        if not (maps/r.event/(r.last_input+'.npy')).is_file():
            raise FileNotFoundError(f'Missing AF/BA map {r.event}/{r.last_input}')
    return maps


def make_dataset(rows,source,augmented,ts,prep,proxy,maps):
    if source=='label':
        return spread.Forecasts(rows,prep/'cache',maps,augmented,ts)
    return ObservedForecasts(rows,proxy,prep/'cache',maps,augmented,ts)


def audit_masks(val,prep,proxy,dest):
    counts = []
    for r in val.itertuples():
        with np.load(prep/'cache'/r.event/f'{r.target_index:03d}.npz') as target:
            truth = np.unpackbits(target['new']).astype(bool)
        for name,folder in [('label',prep/'cache'),('observed',proxy)]:
            with np.load(folder/r.event/f'{r.target_index-1:03d}.npz') as source:
                if str(source['date'])!=r.last_input:
                    raise ValueError(f'Mismatched exclusion date for {r.event}')
                mask = np.unpackbits(source['past']).astype(bool)
            counts.append((r.event,r.target_date,name,int(mask.sum()),int(truth.sum()),int((truth&mask).sum())))
    pd.DataFrame(counts,columns=['event','date','source','excluded_pixels','truth','truth_excluded']).to_csv(
        dest/'mask_audit.csv',index=False)


def spread_models(ts,train,val,prep,reference,dest,proxy,maps):
    results = []
    for source in ['label','observed']:
        for augmented,arm in enumerate(spread.ARMS):
            fitdir = dest/f'{source}_{arm}'
            valid = make_dataset(val,source,augmented,ts,prep,proxy,maps)
            weights = reference/arm if ts==4 and source=='label' else fitdir
            if not (weights/'best.pt').is_file():
                if weights!=fitdir:
                    raise FileNotFoundError(weights/'best.pt')
                training = make_dataset(train,source,augmented,ts,prep,proxy,maps)
                spread.fit_head(training,valid,fitdir,'cuda')
            net = spread.SpreadCNN(ts).cuda()
            net.load_state_dict(torch.load(weights/'best.pt',map_location='cpu',weights_only=True)['model'])
            f = spread.evaluate(net,valid,'cuda')
            expected = val.rename(columns={'target_date':'date'}).set_index(KEY).nan_zero_positives
            scored = f.set_index(KEY)
            pd.testing.assert_series_equal((scored.tp+scored.fn).sort_index(),expected.sort_index(),check_names=False)
            if ts==4 and source=='label':
                old = pd.read_csv(reference/'val_frames.csv',dtype={'event':str})
                cols = ['tp','fp','fn']
                pd.testing.assert_frame_equal(scored[cols].sort_index(),
                    old[old.arm==arm].set_index(KEY)[cols].sort_index())
            results.append(f.assign(source=source,arm=arm))
    pd.concat(results,ignore_index=True).to_csv(dest/'spread_frames.csv',index=False)


def summarize(out,lengths):
    for task in ['vit','spread']:
        parts = [pd.read_csv(out/f'TS{ts}'/f'{task}_frames.csv',dtype={'event':str}).assign(ts=ts) for ts in lengths]
        common = set.intersection(*(set(map(tuple,f[KEY].to_numpy())) for f in parts))
        rows = []
        for frame in parts:
            cohorts = [('all_dates',frame)]
            if len(lengths)==3:
                if len(common)!=200:
                    raise ValueError(f'Expected 200 common dates for {task}, found {len(common)}')
                cohorts.append(('common_dates',frame[frame.set_index(KEY).index.isin(common)]))
            for dates,f in cohorts:
                if task=='vit':
                    cohorts2 = [('known',f[f.known>0])]
                    by = ['ts','task']
                else:
                    cohorts2 = [('all',f),('recorded_growth',f[f.tp+f.fn>0])]
                    by = ['ts','source','arm']
                for cohort,sub in cohorts2:
                    for key,g in sub.groupby(by):
                        union = g.tp+g.fp+g.fn
                        macro = g.tp.div(union.where(union>0)).fillna(1.).groupby(g.event).mean().mean()
                        tp,fp,fn = g[['tp','fp','fn']].sum()
                        rows.append(dict(zip(by,key),dates=dates,cohort=cohort,events=g.event.nunique(),
                            windows=len(g),event_macro_iou=macro,pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else np.nan,
                            tp=tp,fp=fp,fn=fn))
        result = pd.DataFrame(rows)
        if task=='spread':
            metrics = ['event_macro_iou','pooled_iou','fp','fn']
            for keys,baseline,suffix in [(['ts','dates','cohort','source'],result.arm=='boundary','afba'),
                                         (['ts','dates','cohort','arm'],result.source=='label','observed')]:
                ref = result.loc[baseline,keys+metrics].set_index(keys)
                for m in metrics:
                    vals = result.set_index(keys).index.map(ref[m])
                    result['delta_'+suffix+'_'+m] = (result[m]-vals)*(100 if 'iou' in m else 1)
        result.to_csv(out/f'{task}_summary.csv',index=False)
        print(result.to_string(index=False),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['reference','out','root']:
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    out,reference = args.out,args.reference
    clean = Path((reference/'clean_source').read_text().strip())
    config = json.loads((reference/'sources.json').read_text())
    prep = args.root/'boundary_runs'/Path(config['prep']).name
    raw = args.root/'ts-satfire'
    if not (reference/'validation_done').exists() or not all([
        clean.samefile(config['clean']),prep.samefile(config['prep']),raw.samefile(config['raw'])]):
        raise ValueError('Unexpected parent data or incomplete validation run')
    for file,key in [(clean/'best.pt','vit_sha256'),(clean/'split.csv','split_sha256'),
                     (prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=config[key]:
            raise ValueError(f'Parent provenance changed: {file}')
    parent = Path((clean/'source').read_text().strip())
    snap = parent/'lengths_2_4_6/code'
    sys.path[:0] = [str(snap),str(snap/'shared'),str(prep/'code')]
    epochs,batch = map(int,(parent/'settings').read_text().split())
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    rows = frames_for_ts(prep,clean,reference)
    print(rows.groupby(['role','ts']).event.agg(['nunique','size']),flush=True)
    points = pd.read_csv(prep/'code/assets/firms.csv.gz',dtype={'event':str})
    groups = dict(tuple(points[points.event.isin(rows.event)].groupby(['event','acq_date'])))
    proxy = out/'observed_inputs'
    mod = preparation(prep/'code')
    for event,g in rows.groupby('event'):
        print('Preparing observed perimeter',event,flush=True)
        build_event(event,g,raw,prep,groups,proxy,mod)
    done = []
    for ts in LENGTHS:
        dest = out/f'TS{ts}'
        dest.mkdir(exist_ok=True)
        train = rows[(rows.role=='train')&(rows.ts==ts)]
        val = rows[(rows.role=='val')&(rows.ts==ts)]
        print('Starting TS',ts,flush=True)
        if not (dest/'complete').is_file():
            audit_masks(val,prep,proxy,dest)
            maps = vit_maps(ts,train,val,clean,reference,dest,epochs,batch)
            spread_models(ts,train,val,prep,reference,dest,proxy,maps)
            (dest/'complete').touch()
        done.append(ts)
        summarize(out,done)


if __name__ == '__main__':
    main()
