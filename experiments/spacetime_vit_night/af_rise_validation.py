"""Validation-only matched comparison using two frozen TS4 models."""
import argparse
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit


def matched_pairs(valid, distance, score, delta):
    """Without replacement, in one event/date, 250 m x 0.025 score strata."""
    ids = np.flatnonzero(valid)
    d, p, change = (a.ravel()[ids] for a in (distance, score, delta))
    if not all(np.isfinite(x).all() for x in (d,p,change)):
        raise ValueError('Nonfinite matching data')
    strata = np.floor(d/.25).astype(int)*100 + np.floor(p/.025).astype(int)
    plus, other = [], []
    # Sort by CNN score and distance; spread selections over the larger group's ranks.
    for group in np.unique(strata):
        sel = np.flatnonzero(strata == group)
        sel = sel[np.lexsort((ids[sel],d[sel],p[sel]))]
        a,b = sel[change[sel]>0],sel[change[sel]<=0]
        n = min(len(a),len(b))
        if n:
            k = np.arange(n)+.5
            plus.extend(ids[a[(k*len(a)/n).astype(int)]])
            other.extend(ids[b[(k*len(b)/n).astype(int)]])
    return np.asarray(plus,dtype=int),np.asarray(other,dtype=int)


def eligible_events(split, windows):
    cnn = windows[['event','split']].drop_duplicates()
    if cnn.event.duplicated().any() or split.event.duplicated().any():
        raise ValueError('Ambiguous split')
    groups = cnn.merge(split,on='event',how='left',validate='one_to_one')
    if groups.component.isna().any() or not (groups.original.replace({'test_ba':'test'})==groups.split).all():
        raise ValueError('CNN and ViT original partitions do not align')
    # Original CNN trained on additional incidents dropped by the clean ViT.
    contaminated = set(groups.loc[groups.split=='train','component'])
    val = groups[groups.split=='val'].copy()
    val['status'] = np.select([val.role!='val',val.component.isin(contaminated)],
        ['excluded by clean ViT split','component includes original CNN training'],default='eligible')
    return val


def verify_grid(raw,vit_cache,event):
    from rasterio import open as raster_open
    from rasterio.crs import CRS
    from rasterio.windows import Window
    grid = json.loads((vit_cache/event/'grid.json').read_text())
    first = min((raw/event/'VIIRS_Day').glob('[0-9]*.tif'))
    with raster_open(first) as ds:
        if ds.crs != CRS.from_wkt(grid['crs']) or not np.allclose(
                tuple(ds.window_transform(Window(128,128,256,256)))[:6],grid['affine'],rtol=0,atol=1e-10):
            raise ValueError(f'Grid mismatch: {event}')


def cnn_input(r, cache, bases):
    from train import unpack
    seq = []
    for i in range(r.target_index-4,r.target_index):
        with np.load(cache/r.event/f'{i:03d}.npz') as z:
            offset=i-(r.target_index-4)
            if str(z['date']) != str(date.fromisoformat(r.first_input)+timedelta(days=offset)):
                raise ValueError(f'CNN date mismatch: {r.event}')
            frame=z['local']
            if offset==0:
                frame[[3,4,5,6]]=0
            seq.append(frame)
            if offset==3:
                past,recent,owner=unpack(z['past']),unpack(z['new']),z['owner']
    base=np.load(bases/r.event/f'{r.target_index:03d}.npy')
    return np.concatenate(seq),base,owner,past,recent,np.expm1(frame[0].astype('f4'))


def event_table(days,eligible):
    totals=days.groupby('event').agg(windows=('pairs','size'),matched_dates=('pairs',lambda x:(x>0).sum()),
        pairs=('pairs','sum'),rise_candidates=('rise_candidates','sum'),other_candidates=('other_candidates','sum'),
        rise_hits=('rise_hits','sum'),other_hits=('other_hits','sum'),
        rise_only=('rise_only','sum'),other_only=('other_only','sum'),
        sum_distance_diff=('sum_distance_diff','sum'),sum_score_diff=('sum_score_diff','sum'))
    totals=totals.reindex(sorted(eligible)).fillna(0)
    n=totals.pairs.replace(0,np.nan)
    for group in ['rise','other']:
        totals[group+'_rate_pct']=100*totals[group+'_hits']/n
    totals['difference_pp']=totals.rise_rate_pct-totals.other_rate_pct
    totals['distance_gap_m']=1000*totals.pop('sum_distance_diff')/n
    totals['score_gap']=totals.pop('sum_score_diff')/n
    return totals


@torch.inference_mode()
def run(a):
    parent=Path((a.clean/'source').read_text().strip())
    snap=parent/'lengths_2_4_6/code'
    sys.path[:0]=[str(snap),str(snap/'shared'),str(a.prep/'code')]
    from window_run import NightViT, Windows
    from train import BoundaryHead, unpack, make_bases
    from directions import Directions, corrected_scores
    windows=pd.read_csv(a.prep/'code/assets/windows.csv.gz',dtype={'event':str}).query('ts==4')
    split=pd.read_csv(a.clean/'split.csv',dtype=str)
    audit=eligible_events(split,windows)
    audit.to_csv(a.out/'eligibility.csv',index=False)
    eligible=set(audit.loc[audit.status=='eligible','event'])
    print(audit[['event','status']].to_string(index=False),flush=True)
    if not eligible:
        raise ValueError('No independent validation components remaining')
    c=a.clean/'cache'
    data=Windows(c,['val'],'dense',ts=4)
    idx={}
    for i,(event,role,seq) in enumerate(data.windows):
        if event in eligible and (date.fromisoformat(seq[-1].date)-date.fromisoformat(seq[0].date)).days==3:
            idx[event,seq[-1].date]=i
    ck=torch.load(a.clean/'best.pt',weights_only=True,map_location='cpu')
    if ck['ts']!=4 or ck['day_only']:
        raise ValueError('Expected a clean day+night TS4 ViT')
    vit=NightViT(ts=4).to(a.device).eval()
    vit.load_state_dict(ck['model'])
    cnn=BoundaryHead(4).to(a.device).eval()
    cnn.load_state_dict(torch.load(a.cnn/'best.pt',weights_only=True,map_location='cpu'))
    files=[a.clean/'best.pt',a.cnn/'best.pt',a.clean/'split.csv',a.prep/'code/assets/windows.csv.gz']
    (a.out/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                                    for p in files},indent=2))
    rows=windows[(windows.split=='val') & windows.event.isin(eligible)].sort_values(['event','target_date'])
    rows=rows[rows.calendar_consecutive.eq(True)].copy()
    rows['prior']=[str(date.fromisoformat(s)-timedelta(days=1)) for s in rows.last_input]
    rows=rows[[((r.event,r.prior) in idx and (r.event,r.last_input) in idx) for r in rows.itertuples()]]
    coverage=(rows.event.nunique(),len(rows))
    if getattr(a,'expected_coverage',None) is not None and coverage!=a.expected_coverage:
        raise ValueError(f'Frozen validation cohort differs from the independent inventory: {coverage}')
    if rows.empty:
        raise ValueError('No consecutive six-date sequences')
    rows[['event','prior','last_input','target_date']].to_csv(a.out/'eligible_dates.csv',index=False)
    for e in rows.event.unique():
        verify_grid(a.raw,c,e)
    cache=a.prep/'cache'
    dirs=Directions(a.prep/'code/assets',cache)
    bases=a.cnn/'base'
    missing=rows[[not (bases/r.event/f'{r.target_index:03d}.npy').is_file() for r in rows.itertuples()]]
    if len(missing):
        make_bases(missing,cache,a.out/'base',4,a.device)

    @lru_cache(maxsize=2)
    def af(event,day):
        x,_,_,_,dates=data[idx[event,day]]
        if dates[-1]!=day:
            raise ValueError('ViT as-of date mismatch')
        prob=vit(x[0:1].to(a.device),0)[0,-1].sigmoid().cpu().numpy()
        valid=(x[0,-1,13].numpy()>0)&(x[0,-1,14].numpy()>0)
        return prob,valid

    rec=[]
    for r in rows.itertuples():
        prev,ok1=af(r.event,r.prior)
        current,ok2=af(r.event,r.last_input)
        delta=current-prev
        src=bases if (bases/r.event/f'{r.target_index:03d}.npy').is_file() else a.out/'base'
        x,b,owner,past,recent,d=cnn_input(r,cache,src)
        tens=lambda arr: torch.from_numpy(arr[None]).to(a.device)
        logits=cnn(tens(x),tens(b),tens(owner))[0].cpu().numpy().ravel()
        logits[past.ravel()]=-np.inf
        ids,sector,q,_=dirs.get(r,past.ravel(),recent.ravel())
        score=expit(corrected_scores(logits,ids,sector,q,True)).reshape(past.shape)
        valid=(owner>=0)&~past&ok1&ok2
        up,other=matched_pairs(valid,d,score,delta)
        # Lock the comparison before opening the subsequent observation.
        if (date.fromisoformat(r.target_date)-date.fromisoformat(r.last_input)).days!=1:
            raise ValueError('Target is not the next calendar day')
        with np.load(cache/r.event/f'{r.target_index:03d}.npz') as z:
            truth=unpack(z['new'])
            if str(z['date'])!=r.target_date or truth.sum()!=r.nan_zero_positives or (truth&past).any():
                raise ValueError('Next-day outcome mismatch')
        u,v=truth.ravel()[up],truth.ravel()[other]
        dg=d.ravel()[up]-d.ravel()[other]
        sg=score.ravel()[up]-score.ravel()[other]
        if (abs(dg)>.250001).any() or (abs(sg)>.025001).any():
            raise ValueError('Out-of-caliper match')
        rec.append(dict(event=r.event,date=r.target_date,pairs=len(up),rise_candidates=int((valid&(delta>0)).sum()),
            other_candidates=int((valid&(delta<=0)).sum()),rise_hits=int(u.sum()),other_hits=int(v.sum()),
            rise_only=int((u&~v).sum()),other_only=int((v&~u).sum()),sum_distance_diff=float(dg.sum()),
            sum_score_diff=float(sg.sum())))
        dest=a.out/'pairs'/r.event
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/f'{r.target_date}.npz',rise_index=up,other_index=other,
                            rise_hit=u,other_hit=v,distance_diff_km=dg,cnn_diff=sg,
                            rise_delta=delta.ravel()[up],other_delta=delta.ravel()[other])
        if len(rec)%25==0:
            print(f'{len(rec)}/{len(rows)} validation dates',flush=True)
    days=pd.DataFrame(rec)
    days.to_csv(a.out/'by_date.csv',index=False)
    totals=event_table(days,eligible)
    totals.to_csv(a.out/'by_event.csv',index_label='event')
    print(totals.to_string(),flush=True)
    effect=totals.difference_pp.dropna()
    print(f'Matched events {len(effect)}/{len(eligible)}; positive {sum(effect>0)}, tied {sum(effect==0)}, negative {sum(effect<0)}')
    print(f'Equal-event mean difference {effect.mean():+.3f} pp; median {effect.median():+.3f} pp')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('clean','cnn','prep','raw','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    args.expected_coverage=(10,167)
    args.device='cuda'
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    run(args)
