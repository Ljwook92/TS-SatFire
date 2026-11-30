"""Fine-tune only segment offsets on a frozen TS2 label-boundary + AF/BA CNN."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from segment_counts_ts4 import KEY, segments, pixel_counts
from tcn_segment_shares import report

SEED = 4211
EPOCHS = 20
BATCH = 8
TEMP = .5


def segment_features(x, owner, pos, group):
    cap = np.bincount(group)
    src = owner.ravel()[pos] // 4
    def mean(field, loc):
        return np.bincount(group, weights=field.ravel()[loc], minlength=len(cap))/cap
    cols = [np.log1p(cap)]
    for t in range(2):
        f = x[21*t:21*(t+1)]
        for j in (0,1,20,2,3,4,12,13,8,9,10):
            cols.append(mean(f[j],pos))
        for j in (20,3,4,12):
            cols.append(mean(f[j],src))
    for f in x[-2:]:  # frozen AF and BA issued on the last input day
        cols.extend([mean(f,pos),mean(f,src)])
    arr = np.column_stack(cols).astype('float32')
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite segment features')
    return torch.from_numpy(arr)


@dataclass
class Sample:
    event: str
    features: torch.Tensor
    group: torch.Tensor
    logits: torch.Tensor
    target: torch.Tensor
    budget: int


def select(base, pos, group, score, offset):
    out = base.copy()
    k = int(base.ravel()[pos].sum())
    if not 0 < k < len(pos):
        return out
    # A constant per segment preserves its internal CNN order, including raster-index ties.
    adjusted = score.ravel()[pos].astype('float64') + offset[group]
    order = np.lexsort((pos,-adjusted))
    out.ravel()[pos] = False
    out.ravel()[pos[order[:k]]] = True
    return out


@torch.no_grad()
def inputs(data,r,cnn,device):
    x,past,owner = data.inputs(r)
    logits = cnn(x[None].to(device))[0]
    if not logits.isfinite().all():
        raise ValueError('Nonfinite frozen CNN logits')
    base = (logits.sigmoid().cpu().ge(.5)&~past).numpy()
    owner = owner.numpy()
    pos,g = segments(owner,past.numpy())
    return x.numpy(),past,owner,pos,g,logits.cpu().numpy(),base


def collect(data,cnn,device):
    samples = []
    for i,r in enumerate(data.rows,1):
        x,past,owner,pos,g,score,base = inputs(data,r,cnn,device)
        k = int(base.ravel()[pos].sum())
        if 0 < k < len(pos) and g.max()>0:
            y = data.truth(r,past).numpy().ravel()[pos]
            if y.any() and not y.all():
                samples.append(Sample(r.event,segment_features(x,owner,pos,g),torch.from_numpy(g.astype('int64')),
                                      torch.from_numpy(score.ravel()[pos]),torch.from_numpy(y.astype('float32')),k))
        if i%200==0:
            print(f'Training windows {i}/{len(data.rows)}',flush=True)
    return samples


def soft_selection(scores, valid, k):
    # Differentiable approximation to top-K for training. The scalar threshold in
    # each row is chosen so the sigmoid memberships sum to the frozen day's budget.
    with torch.no_grad():
        hi = scores.masked_fill(~valid,-torch.inf).amax(1,keepdim=True)+20
        lo = scores.masked_fill(~valid,torch.inf).amin(1,keepdim=True)-20
        for _ in range(28):
            mid = (lo+hi)/2
            above = (torch.sigmoid((scores-mid)/TEMP)*valid).sum(1,keepdim=True)>k
            lo,hi = torch.where(above,mid,lo),torch.where(above,hi,mid)
        mid = (lo+hi)/2
        p = torch.sigmoid((scores-mid)/TEMP)*valid
        deriv = p*(1-p)
        weights = deriv/deriv.sum(1,keepdim=True).clamp_min(1e-12)
    # Implicit derivative of the fixed-budget threshold.
    threshold = mid + ((scores-scores.detach())*weights).sum(1,keepdim=True)
    return torch.sigmoid((scores-threshold)/TEMP)*valid


def batch_loss(batch,layer,mu,sd,counts,total,device):
    attrs = torch.cat([s.features for s in batch]).to(device)
    offsets = layer(((attrs-mu)/sd).clamp(-8,8)).flatten().tanh()
    by_seg = offsets.split([len(s.features) for s in batch])
    scores = [s.logits.to(device)+bias[s.group.to(device)] for s,bias in zip(batch,by_seg)]
    score_pad = pad_sequence(scores,batch_first=True)
    y = pad_sequence([s.target for s in batch],batch_first=True,padding_value=-1).to(device)
    k = offsets.new_tensor([s.budget for s in batch])[:,None]
    soft = soft_selection(score_pad,y>=0,k)
    y = y.clamp_min(0)
    # Overlap and relative-segment supervision, conditional on the same daily area.
    dice_loss = 1-2*(soft*y).sum(1)/(k.flatten()+y.sum(1))
    terms = []
    for i,s in enumerate(batch):
        group = s.group.to(device)
        def shares(values):
            v = offsets.new_zeros(len(s.features)).scatter_add(0,group,values[:len(group)])
            return v/v.sum().clamp_min(1e-8)
        share_loss = (shares(soft[i])-shares(y[i])).abs().sum()/2
        event_weight = total/(len(counts)*counts[s.event])
        terms.append(event_weight*(dice_loss[i]+.25*share_loss+.01*by_seg[i].square().mean()))
    return torch.stack(terms).mean()


def fit(samples,device,out,epochs=EPOCHS):
    if not samples:
        raise ValueError('No training days with a redistributable budget and growth')
    joined = torch.cat([s.features for s in samples])
    mu,sd = joined.mean(0).to(device),joined.std(0,unbiased=False).clamp_min(1e-4).to(device)
    counts = Counter(s.event for s in samples)
    torch.manual_seed(SEED)
    layer = nn.Linear(len(mu),1,bias=False).to(device)
    nn.init.zeros_(layer.weight)
    opt = torch.optim.AdamW(layer.parameters(),lr=.001)
    print(f'Fit {len(mu)} parameters on {len(samples)} informative dates from {len(counts)} fires',flush=True)
    for epoch in range(1,epochs+1):
        for idx in torch.randperm(len(samples)).split(BATCH):
            loss = batch_loss([samples[i] for i in idx.tolist()],layer,mu,sd,counts,len(samples),device)
            if not loss.isfinite():
                raise ValueError('Nonfinite adapter loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
            opt.step()
        if epoch%5==0:
            print(f'Adapter epoch {epoch}/{epochs}',flush=True)
    torch.save(dict(model=layer.state_dict(),mu=mu,sd=sd,epochs=epochs),out/'adapter.pt')
    return layer.eval(),mu,sd


@torch.no_grad()
def evaluate(data,cnn,fitted,archive,device):
    layer,mu,sd = fitted
    rows=[]
    for r in data.rows:
        x,past,owner,pos,g,score,base = inputs(data,r,cnn,device)
        pred = base
        if len(pos):
            n = int(g.max())+1
            if not np.array_equal(select(base,pos,g,score,np.zeros(n)),base):
                raise ValueError('Zero-offset baseline identity failed')
            if n>1 and 0<base.ravel()[pos].sum()<len(pos):
                f = segment_features(x,owner,pos,g).to(device)
                bias = layer(((f-mu)/sd).clamp(-8,8)).flatten().tanh().cpu().numpy()
                pred = select(base,pos,g,score,bias)
        if (pred.ravel()[pos].sum()!=base.ravel()[pos].sum() or
                not np.array_equal(pred[owner<0],base[owner<0])):
            raise ValueError('Changed budget or exterior')
        y = data.truth(r,past).numpy()
        if pixel_counts(base,y)!=tuple(archive.loc[(r.event,r.target_date),['tp','fp','fn']]):
            raise ValueError(f'Archived TS2 label-boundary CNN disagrees at {r.event}/{r.target_date}')
        for arm,m in [('baseline',base),('adapter',pred)]:
            tp,fp,fn = pixel_counts(m,y)
            rows.append(dict(event=r.event,date=r.target_date,arm=arm,tp=tp,fp=fp,fn=fn,actual=tp+fn,
                             budget4km=int(m.ravel()[pos].sum()),predicted=tp+fp,
                             iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
    return pd.DataFrame(rows)


def event_report(frames,out):
    records=[]
    for cohort,g in [('all',frames),('growth',frames[frames.actual>0])]:
        for event,e in g.groupby('event'):
            v=e.groupby('arm')
            m=v.iou.mean()
            counts=v[['tp','fp','fn']].sum()
            delta=counts.loc['adapter']-counts.loc['baseline']
            records.append(dict(cohort=cohort,event=event,dates=int(v.size()['baseline']),
                                cnn=m.baseline,adapter=m.adapter,delta_pp=100*(m.adapter-m.baseline),
                                delta_tp=int(delta.tp),delta_fp=int(delta.fp),delta_fn=int(delta.fn)))
    event_df=pd.DataFrame(records)
    event_df.to_csv(out/'events.csv',index=False)
    print(event_df.round(4).to_string(index=False))
    for k,g in event_df.groupby('cohort'):
        d=g.delta_pp
        print(f'{k}: improved {(d>0).sum()}, tied {(d==0).sum()}, declined {(d<0).sum()}, median {d.median():+.3f} pp')


def main():
    from matched_area_lengths import validation_windows
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lengths_run',type=Path)
    run=p.parse_args().lengths_run
    dest=run/'TS2'
    ref=Path((run/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    prep,clean=Path(cfg['prep']),Path(cfg['clean'])
    for path,key in [(prep/'code/assets/windows.csv.gz','window_sha256'),(clean/'split.csv','split_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Parent data changed: {path}')
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from validate_spread_lengths import frames_for_ts
    from spread_afba import SpreadCNN,Forecasts,fold_assignment
    rows=frames_for_ts(prep,clean,ref)
    tr=rows[rows.ts.eq(2)&rows.role.eq('train')]
    common,_=validation_windows(prep,run)
    val=common[common.ts.eq(2)]
    official_val=rows[rows.ts.eq(2)&rows.role.eq('val')]
    key=['event','target_date']
    idx=val.set_index(key).index
    if not idx.isin(official_val.set_index(key).index).all():
        raise ValueError('Unexpected validation keys')
    val=official_val[official_val.set_index(key).index.isin(idx)]
    fold=pd.read_csv(dest/'training_windows.csv',dtype={'event':str,'component':str})
    cols=key+['component','target_index','last_input','nan_zero_positives']
    pd.testing.assert_frame_equal(fold[cols].sort_values(key).reset_index(drop=True),tr[cols].sort_values(key).reset_index(drop=True))
    if (not fold.component.map(fold_assignment(fold)).eq(fold.fold).all()
            or set(tr.event)&set(val.event) or set(tr.component)&set(val.component)
            or (len(tr),tr.event.nunique(),len(val),val.event.nunique(),val.nan_zero_positives.gt(0).sum())!=(1615,104,200,13,141)):
        raise ValueError('Unexpected train/validation folds or cohorts')
    arc=pd.read_csv(dest/'spread_frames.csv',dtype={'event':str}).query("source=='label' and arm=='boundary_afba'").set_index(KEY,verify_integrity=True)
    cnn=SpreadCNN(2).cuda().eval().requires_grad_(False)
    cnn.load_state_dict(torch.load(dest/'label_boundary_afba/best.pt',weights_only=True,map_location='cpu')['model'])
    out=Path(tempfile.mkdtemp(prefix='ts2-share-adapter-',dir=run))
    print('GPU',torch.cuda.get_device_name(0),'| Results:',out,flush=True)
    def data(w):
        return Forecasts(w,prep/'cache',dest/'inputs',True,2)
    samples=collect(data(tr),cnn,'cuda')
    model=fit(samples,'cuda',out)
    frames=evaluate(data(val),cnn,model,arc,'cuda')
    report(frames,out)
    event_report(frames,out)
    print('Results:',out)


if __name__=='__main__':
    main()
