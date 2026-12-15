"""ViBE-Net TS2 training spatial audit. No model, no GPU, no threshold search."""
import os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

def measure(dc, dn, y):
    zone = (dc > 0) & (dc <= 4)
    dist, idx = np.unique(dc[zone], return_inverse=True)
    # Each stratum is a single event, forecast date and exact cached distance.
    code = 2 * idx.ravel() + (dn[zone] <= 1)
    def counts(c):
        return np.bincount(c, minlength=2*len(dist)).reshape(-1, 2)
    n, hits = counts(code), counts(code[y[zone]])
    w = n.min(axis=1)
    rates = hits / np.maximum(n, 1)
    far, near = w @ rates
    return dict(new=int(y.sum()), inside=int(y[zone].sum()), eligible4=int(zone.sum()),
                matched_strata=int((w>0).sum()), weight=int(w.sum()),
                weighted_near=near, weighted_far=far)

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def load_training(root):
    src = root/'reference-yGqdtH/spread_windows.csv'
    d = pd.read_csv(src, dtype={'event':str})
    tr = d[(d.ts==2)&(d.role=='train')].copy()
    check(not set(tr.event) & set(d.loc[d.role!='train','event']), 'split overlap')
    check(not tr.duplicated(['event','target_date']).any(), 'duplicate event/date')
    check((len(tr),tr.event.nunique(),tr.nan_zero_positives.sum())==(2006,124,352083),'unexpected TS2 train cohort')
    gap = (pd.to_datetime(tr.target_date)-pd.to_datetime(tr.last_input)).dt.days
    check(((gap==1)&(tr.lead_days==1)&(tr.label_sel==1)&(tr.target_index>=2)).all(),'unexpected lead, selector or index')
    return tr.sort_values(['event','target_index'])

def analyze(cache,q):
    p = cache/q.event
    k = int(q.target_index)
    def mask(z,key):
        return np.unpackbits(z[key]).reshape(256,256).astype(bool)
    with np.load(p/f'{k-1:03d}.npz') as z:
        check(str(z['date'])==q.last_input,p)
        c,n=mask(z,'past'),mask(z,'new')
    with np.load(p/f'{k:03d}.npz') as z:
        check(str(z['date'])==q.target_date,p)
        y=mask(z,'new')
        check(np.array_equal(y,mask(z,'past') & ~c) and y.sum()==q.nan_zero_positives,(p,k))
    x=np.load(p/f'{k-1:03d}.npy',mmap_mode='r')
    check(x.shape==(41,256,256),(p,x.shape))
    dc,dn,m=x[38:41]
    check(np.isfinite(x[38:41]).all() and (x[38:40]>=0).all() and
          np.array_equal(dc==0,c) and np.array_equal(dn==0,n) and np.array_equal(m,n),(p,k,'B3'))
    return dict(event=q.event,last_input=q.last_input,target_date=q.target_date,**measure(dc,dn,y))

def summarize(d):
    w=d.weight.sum()
    return dict(fires=d.event.nunique(),windows=len(d),new=d.new.sum(),inside=d.inside.sum(),
        within4_pct=100*d.inside.sum()/d.new.sum() if d.new.sum() else np.nan,
        matched_fires=d.loc[d.weight>0,'event'].nunique(),matched_windows=(d.weight>0).sum(),
        weight_per_group=w,near_pct=100*d.weighted_near.sum()/w if w else np.nan,
        far_pct=100*d.weighted_far.sum()/w if w else np.nan)

def main():
    root=Path(os.environ.get('SATFIRE_ROOT','/home/jlc3q/data/SatFire'))/'spacetime_vit_runs'
    cache=Path(os.environ.get('REFERENCE_CACHE',root/'reference-inputs-v1'))
    tr=load_training(root)
    out=Path(tempfile.mkdtemp(prefix='vibe-ts2-train-space-',dir=root))
    print('Output',out,flush=True)
    rows=[]
    for i,q in enumerate(tr.itertuples(),1):
        rows.append(analyze(cache,q))
        if i%200==0: print(i,'/',len(tr),flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(out/'windows.csv',index=False)
    pd.DataFrame([dict(event=e,**summarize(g)) for e,g in d.groupby('event')]).to_csv(out/'fires.csv',index=False)
    result=pd.DataFrame([summarize(d)])
    result.to_csv(out/'summary.csv',index=False)
    print(result.T.to_string(header=False,float_format=lambda x:f'{x:.4f}'))
    print('PASS TS2 train only',out/'summary.csv')

if __name__=='__main__':
    main()
