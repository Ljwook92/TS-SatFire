"""Allocate a frozen TS4 CNN's daily 4-km budget across segments from as-of four-day histories."""
import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from segment_counts_ts4 import KEY, segments, allocate, pixel_counts

SEED = 4211
EPOCHS = 30
BATCH = 16


def history(x, owner, pos, group, folder, end, issued):
    """Sample four dates at the same candidates and their issue-day perimeter source pixels."""
    n = np.bincount(group)
    source = owner.ravel()[pos] // 4
    def mean(field, indices):
        return np.bincount(group, weights=field.ravel()[indices], minlength=len(n))/n
    def peak(field):
        result = np.full(len(n),-np.inf)
        np.maximum.at(result,group,field.ravel()[pos])
        return result

    seq = []
    previous = None
    observed = 0
    for t in range(4):
        local = x[21*t:21*(t+1)]
        # Distances to cumulative/recent fire encode front movement; recent-fire and
        # thermal validity flags distinguish missing history from no change.
        values = [mean(local[j],pos) for j in (0,1,17,20,3,4,5,6,12,13,14,15,16)]
        values.extend(mean(local[j],source) for j in (0,1,20,3,4,12))
        values.extend(peak(local[j]) for j in (3,12))
        day = (date.fromisoformat(end)-timedelta(days=3-t)).isoformat()
        af = None
        if day in issued:
            pair = np.load(folder/(day+'.npy'),mmap_mode='r')
            af = pair[0]
            if (af.shape!=(256,256) or not np.isfinite(af).all() or af.min()<0 or af.max()>1):
                raise ValueError(f'Invalid AF probabilities {folder}/{day}')
            observed += 1
            if t==3 and not np.array_equal(af,x[-2]):
                raise ValueError('AF map differs from frozen CNN input')
        if t==3 and af is None:
            raise ValueError('Missing final AF map')
        zero = np.zeros(len(n))
        values.extend([mean(af,pos),mean(af,source),peak(af)] if af is not None else [zero]*3)
        known_delta = af is not None and previous is not None
        if known_delta:
            change = af-previous
            values.extend([mean(change,pos),mean(change,source),peak(change)])
        else:
            values.extend([zero]*3)
        values.extend([np.full(len(n),af is not None),np.full(len(n),known_delta)])
        seq.append(np.column_stack(values))
        previous = af
    arr = np.stack(seq,axis=-1).astype('float32')
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite TCN feature')
    return torch.from_numpy(arr), observed


class ShareTCN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = nn.Conv1d(channels,32,2)
        self.second = nn.Conv1d(32,32,2,dilation=2)
        self.out = nn.Linear(32,1)

    def forward(self,x,cap):
        h = F.silu(self.first(F.pad(x,(1,0))))
        h = h + F.silu(self.second(F.pad(h,(2,0))))
        # Each candidate starts with equal mass before the learned history effect.
        return self.out(h[:,:,-1]).flatten()+cap.log()


def fit(samples,device,out,epochs=EPOCHS):
    if not samples:
        raise ValueError('No positive multi-segment training windows')
    joint = torch.cat([x for x,_,_ in samples])
    mu = joint.mean((0,2),keepdim=True)
    sd = joint.std((0,2),keepdim=True,unbiased=False).clamp_min(1e-4)
    del joint
    torch.manual_seed(SEED)
    model = ShareTCN(mu.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    inputs = [(((x-mu)/sd).clamp(-10,10),n,y/y.sum()) for x,n,y in samples]
    for epoch in range(1,epochs+1):
        indices = torch.randperm(len(inputs)).split(BATCH)
        for batch in indices:
            xs,ns,ys = zip(*(inputs[i] for i in batch.tolist()))
            sizes = [len(n) for n in ns]
            scores = model(torch.cat(xs).to(device),torch.cat(ns).to(device))
            padded = pad_sequence(scores.split(sizes),batch_first=True,padding_value=-torch.inf)
            logp = padded.log_softmax(1).masked_fill(torch.isneginf(padded),0)
            shares = pad_sequence(ys,batch_first=True).to(device)
            loss = -(shares*logp).sum(1).mean()
            if not loss.isfinite():
                raise ValueError('Nonfinite share loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if epoch%5==0:
            print(f'TCN epoch {epoch}/{epochs}',flush=True)
    torch.save(dict(model=model.state_dict(),mu=mu,sd=sd,epochs=epochs,seed=SEED),out/'shares.pt')
    return model.eval(),mu,sd


def quotas_for_budget(logits, cap, budget):
    """Capacity-constrained proportional allocation followed by largest-remainder rounding."""
    if budget<0 or budget>sum(cap) or not np.isfinite(logits).all():
        raise ValueError('Invalid budget or logits')
    quotas = np.zeros(len(cap),dtype=int)
    room = np.flatnonzero(cap>0)
    left = int(budget)
    while left:
        # Renormalize among remaining segments after any saturated segments are filled.
        z = logits[room].astype('float64')
        w = np.exp(z-z.max())
        expected = left*w/w.sum()
        full = expected>=cap[room]
        if full.any():
            idx = room[full]
            quotas[idx] = cap[idx]
            left -= int(cap[idx].sum())
            room = room[~full]
            continue
        whole = np.floor(expected).astype(int)
        quotas[room] = whole
        tail = left-int(whole.sum())
        priority = np.argsort(-(expected-whole),kind='stable')
        quotas[room[priority[:tail]]] += 1
        break
    if quotas.sum()!=budget or np.any(quotas>cap):
        raise ValueError('Failed to conserve daily area')
    return quotas


def train_samples(data,maps,issued):
    samples,coverage = [],[]
    for i,r in enumerate(data.rows,1):
        x,past,owner = data.inputs(r)
        owner = owner.numpy()
        pos,g = segments(owner,past.numpy())
        cap = np.bincount(g)
        truth = data.truth(r,past).numpy()
        y = np.bincount(g[truth.ravel()[pos]],minlength=len(cap))
        # A day without in-footprint growth (or a single segment) has no relative-share signal.
        if len(cap)>1 and y.sum()>0:
            feats,days = history(x.numpy(),owner,pos,g,maps/r.event,r.last_input,issued[r.event])
            samples.append((feats,torch.tensor(cap,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)))
            coverage.append((r.event,r.target_date,days))
        if i%200==0:
            print(f'Training features {i}/{len(data.rows)}',flush=True)
    return samples,pd.DataFrame(coverage,columns=['event','date','af_days'])


@torch.inference_mode()
def evaluate(data,cnn,fitted,maps,issued,archive,device):
    model,mu,sd = fitted
    rows=[]
    for i,r in enumerate(data.rows,1):
        x,past,owner = data.inputs(r)
        score = cnn(x[None].to(device))[0]
        if not score.isfinite().all():
            raise ValueError('Nonfinite CNN output')
        base = (score.sigmoid().cpu().ge(.5)&~past).numpy()
        owner = owner.numpy()
        pos,g = segments(owner,past.numpy())
        cap = np.bincount(g)
        budget = int(base.ravel()[pos].sum())
        pred = base.copy()
        days = sum((date.fromisoformat(r.last_input)-timedelta(days=k)).isoformat() in issued[r.event]
                   for k in range(4))
        if budget and len(cap)>1:
            feats,days = history(x.numpy(),owner,pos,g,maps/r.event,r.last_input,issued[r.event])
            z = ((feats-mu)/sd).clamp(-10,10).to(device)
            weights = model(z,torch.tensor(cap,device=device,dtype=torch.float32)).cpu().numpy()
            quota = quotas_for_budget(weights,cap,budget)
            pred = allocate(base,score.cpu().numpy(),pos,g,quota)
        if (pred.ravel()[pos].sum()!=budget or pred.sum()!=base.sum() or
                not np.array_equal(pred[owner<0],base[owner<0])):
            raise ValueError('Changed daily budget or out-of-footprint pixels')
        y = data.truth(r,past).numpy()
        ref = archive.loc[(r.event,r.target_date)]
        if pixel_counts(base,y)!=tuple(ref[['tp','fp','fn']]):
            raise ValueError(f'Frozen baseline mismatch at {r.event}/{r.target_date}')
        for arm,m in [('baseline',base),('tcn_shares',pred)]:
            tp,fp,fn = pixel_counts(m,y)
            rows.append(dict(event=r.event,date=r.target_date,arm=arm,tp=tp,fp=fp,fn=fn,
                             actual=tp+fn,predicted=tp+fp,budget4km=budget,segments=len(cap),af_days=days,
                             iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
        if i%50==0:
            print(f'Validation {i}/{len(data.rows)}',flush=True)
    return pd.DataFrame(rows)


def report(frames,out):
    frames.to_csv(out/'dates.csv',index=False)
    records=[]
    for cohort,g in [('all',frames),('growth',frames[frames.actual>0])]:
        for arm,sub in g.groupby('arm',sort=False):
            tp,fp,fn = sub[['tp','fp','fn']].sum()
            records.append(dict(cohort=cohort,arm=arm,events=sub.event.nunique(),windows=len(sub),
                                macro=sub.groupby('event').iou.mean().mean(),pooled=tp/(tp+fp+fn) if tp+fp+fn else np.nan,
                                tp=tp,fp=fp,fn=fn))
    df=pd.DataFrame(records)
    base=df[df.arm.eq('baseline')].set_index('cohort')
    for metric in ('macro','pooled','tp','fp','fn'):
        change=df[metric]-df.cohort.map(base[metric])
        if metric in ('macro','pooled'):
            df['delta_'+metric+'_pp']=100*change
        else:
            df['delta_'+metric]=change
    if not (df.delta_fp.eq(df.delta_fn)&df.delta_fp.eq(-df.delta_tp)).all():
        raise ValueError('Mismatched pixel budgets')
    df.to_csv(out/'summary.csv',index=False)
    df['사건별 평균 IoU (pooled IoU)']=[f'{m:.2%} ({p:.2%})' for m,p in zip(df.macro,df.pooled)]
    print(df[['cohort','arm','events','windows','사건별 평균 IoU (pooled IoU)','fp','fn',
              'delta_macro_pp','delta_pooled_pp','delta_fp','delta_fn']].round(3).to_string(index=False))


def main():
    from matched_area_lengths import validation_windows
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lengths_run',type=Path)
    run=parser.parse_args().lengths_run
    ref=Path((run/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    clean,prep=Path(cfg['clean']),Path(cfg['prep'])
    for path,key in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Parent data changed: {path}')
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from spread_afba import SpreadCNN,Forecasts,fold_assignment
    from validate_spread_lengths import frames_for_ts
    rows=frames_for_ts(prep,clean,ref)
    tr=rows[rows.role.eq('train')&rows.ts.eq(4)]
    fullval=rows[rows.role.eq('val')&rows.ts.eq(4)]
    common,_=validation_windows(prep,run)
    key=['event','target_date']
    val=fullval[fullval.set_index(key).index.isin(common.set_index(key).index)]
    tr_file=pd.read_csv(ref/'training_windows.csv',dtype={'event':str,'component':str})
    if (not tr_file.fold.eq(tr_file.component.map(fold_assignment(tr_file))).all()
            or set(tr.component)&set(val.component) or set(tr.event)&set(val.event)
            or (len(tr),tr.event.nunique(),len(val),val.event.nunique(),(val.nan_zero_positives>0).sum())
            !=(1408,102,200,13,141)):
        raise ValueError('Unexpected OOF folds or train/validation cohorts')
    device='cuda'
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    out=Path(tempfile.mkdtemp(prefix='ts4-tcn-shares-',dir=run))
    print('Output:',out,flush=True)
    maps=ref/'inputs'
    issued=pd.concat([tr,fullval]).groupby('event').last_input.agg(set).to_dict()
    def data(w):
        return Forecasts(w,prep/'cache',maps,True,4)
    samples,coverage=train_samples(data(tr),maps,issued)
    coverage.to_csv(out/'training_dates_used.csv',index=False)
    print('Days with a relative-share training signal:',len(samples),'/',len(tr),flush=True)
    fitted=fit(samples,device,out)
    head=SpreadCNN(4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    arc=pd.read_csv(ref/'val_frames.csv',dtype={'event':str}).query("arm=='boundary_afba'").set_index(['event','date'],verify_integrity=True)
    report(evaluate(data(val),head,fitted,maps,issued,arc,device),out)
    print('Results:',out)


if __name__=='__main__':
    main()
