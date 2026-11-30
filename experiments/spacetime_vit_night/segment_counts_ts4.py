"""Freeze the TS4 label-boundary CNN. Learn next-day counts for connected perimeter segments."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.ndimage import label
import torch
from torch import nn
from torch.nn import functional as F

TILE = 8
SEED = 4211
EPOCHS = 30
KEY = ['event','date']


def segments(owner, past):
    """Existing 4 km candidate footprint, split by connected source pixels within each tile."""
    pos = np.flatnonzero(owner >= 0)
    if not len(pos):
        return pos, np.empty(0, dtype=int)
    source = owner.ravel()[pos] // 4
    if past.ravel()[pos].any() or not past.ravel()[source].all():
        raise ValueError('Invalid cached perimeter ownership')
    r,c = np.unravel_index(source, past.shape)
    # One blank separator row/column per tile prevents cross-tile connections.
    r,c = r+r//TILE, c+c//TILE
    img = np.zeros((int(r.max())+1,int(c.max())+1), bool)
    img[r,c] = True
    ids,_ = label(img,structure=np.ones((3,3),bool))
    _,group = np.unique(ids[r,c],return_inverse=True)
    return pos,group


def features(x, owner, pos, group):
    cap = np.bincount(group)
    if not len(cap):
        return None,cap
    source = owner.ravel()[pos] // 4
    # Geography/size, all four days of raw local features, then frozen AF/BA.
    # The count model never receives in-sample spread CNN scores.
    def mean(values):
        return np.bincount(group,weights=values,minlength=len(cap))/cap
    cols = [np.log1p(cap)]
    for band in range(4):
        cols.append(mean(owner.ravel()[pos]%4==band))
    flat = x.reshape(x.shape[0],-1)
    for field in flat:
        cols.append(mean(field[pos]))
    for idx in [63+2,63+3,63+12,63+20,84,85]:
        cols.append(mean(flat[idx,source]))
        peak = np.full(len(cap),-np.inf)
        np.maximum.at(peak,group,flat[idx,pos])
        cols.append(peak)
    result=np.column_stack(cols).astype('float32')
    if not np.isfinite(result).all():
        raise ValueError('Non-finite segment feature')
    return result,cap


def train_counts(data,device,out,epochs=EPOCHS):
    xs,ns,ys = [],[],[]
    for i,row in enumerate(data.rows,1):
        x,past,owner = data.inputs(row)
        pos,g = segments(owner.numpy(),past.numpy())
        feat,cap = features(x.numpy(),owner.numpy(),pos,g)
        if len(cap):
            y = data.truth(row,past).numpy().ravel()
            xs.append(feat)
            ns.append(cap)
            ys.append(np.bincount(g,weights=y[pos],minlength=len(cap)))
        if i%200==0:
            print('Prepared training windows',i,'/',len(data.rows),flush=True)
    if not xs:
        raise ValueError('No trainable segments')
    x,n,y = [torch.as_tensor(np.concatenate(t),dtype=torch.float32,device=device) for t in (xs,ns,ys)]
    mu,sigma = x.mean(0),x.std(0,unbiased=False).clamp_min(1e-4)
    x = ((x-mu)/sigma).clamp(-10,10)
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1)).to(device)
    rate = ((y.sum()+.5)/(n.sum()+1)).item()
    nn.init.constant_(net[-1].bias,np.log(rate/(1-rate)))
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    for epoch in range(epochs):
        for idx in torch.randperm(len(x),device=device).split(512):
            logits = net(x[idx]).flatten()
            # Binomial negative log likelihood for the observed count among eligible pixels.
            loss = (n[idx]*F.binary_cross_entropy_with_logits(logits,y[idx]/n[idx],reduction='none')).sum()/n[idx].sum()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite count loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (epoch+1)%5==0:
            print('Segment model epoch',epoch+1,'/',epochs,flush=True)
    torch.save(dict(model=net.state_dict(),mu=mu.cpu(),sigma=sigma.cpu(),epochs=epochs,tile=TILE,
                    train_segments=len(x),train_pixels=int(np.concatenate(ns).sum())),out/'count_head.pt')
    return net.eval(),mu,sigma


def allocate(base, score, pos, group, quotas):
    pred = base.copy()
    if len(pos):
        # Descending logit within a segment; flat raster index breaks exact ties.
        order = np.lexsort((pos,-score.ravel()[pos],group))
        cap = np.bincount(group)
        if len(quotas)!=len(cap) or np.any((quotas<0)|(quotas>cap)):
            raise ValueError('Infeasible segment quota')
        starts = np.cumsum(cap)-cap
        local_rank = np.arange(len(pos))-starts[group[order]]
        pred.ravel()[pos[order]] = local_rank < quotas[group[order]]
        if not np.array_equal(np.bincount(group,weights=pred.ravel()[pos]),quotas):
            raise ValueError('Failed segment allocation')
    return pred


def pixel_counts(pred,y):
    return int((pred&y).sum()),int((pred&~y).sum()),int((~pred&y).sum())


@torch.inference_mode()
def evaluate(data, head, fitted, archive,device):
    net,mu,sigma = fitted
    records=[]
    for row in data.rows:
        x,past,owner = data.inputs(row)
        score = head(x[None].to(device))[0]
        if not score.isfinite().all():
            raise ValueError('Non-finite CNN logits')
        base = (score.sigmoid().cpu().ge(.5)&~past).numpy()
        pos,g = segments(owner.numpy(),past.numpy())
        feat,cap = features(x.numpy(),owner.numpy(),pos,g)
        quotas = np.empty(0,int)
        if len(cap):
            z = ((torch.from_numpy(feat).to(device)-mu)/sigma).clamp(-10,10)
            expected = cap*net(z).flatten().sigmoid().cpu().numpy()
            quotas = np.floor(expected+.5).astype(int)
        pred = allocate(base,score.cpu().numpy(),pos,g,quotas)
        y = data.truth(row,past).numpy()
        anchor = pixel_counts(base,y)
        if anchor!=tuple(archive.loc[(row.event,row.target_date),['tp','fp','fn']]):
            raise ValueError(f'Frozen CNN differs at {row.event}/{row.target_date}')
        for arm,mask in [('baseline',base),('segment_count',pred)]:
            tp,fp,fn = pixel_counts(mask,y)
            p,a = tp+fp,tp+fn
            records.append(dict(event=row.event,date=row.target_date,arm=arm,tp=tp,fp=fp,fn=fn,
                                actual=a,predicted=p,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                                over2=a>0 and p>2*a,empty_miss=a>0 and p==0,
                                empty_alarm=a==0 and p>0,within4km_truth=int(y.ravel()[pos].sum())))
    return pd.DataFrame(records)


def report(df,out):
    df.to_csv(out/'dates.csv',index=False)
    records=[]
    transitions=[]
    for cohort,block in [('all',df),('growth',df[df.actual>0])]:
        if block.empty:
            continue
        p=block[block.arm=='baseline'].set_index(KEY)
        q=block[block.arm=='segment_count'].set_index(KEY)
        pd.testing.assert_series_equal(p.actual,q.actual)
        for col in ['over2','empty_miss','empty_alarm']:
            transitions.append(dict(cohort=cohort,pattern=col,resolved=int((p[col]&~q[col]).sum()),
                                    introduced=int((~p[col]&q[col]).sum())))
        for arm,g in block.groupby('arm',sort=False):
            tp,fp,fn = g[['tp','fp','fn']].sum()
            records.append(dict(cohort=cohort,arm=arm,events=g.event.nunique(),windows=len(g),
                                macro=g.groupby('event').iou.mean().mean(),pooled=tp/(tp+fp+fn) if tp+fp+fn else np.nan,
                                fp=fp,fn=fn,over2=g.over2.sum(),empty_miss=g.empty_miss.sum(),
                                empty_alarm=g.empty_alarm.sum()))
    summary=pd.DataFrame(records)
    ref=summary[summary.arm.eq('baseline')].set_index('cohort')
    for col in ['macro','pooled','fp','fn','over2','empty_miss','empty_alarm']:
        diff=summary[col]-summary.cohort.map(ref[col])
        if col in ('macro','pooled'):
            summary['delta_'+col+'_pp']=100*diff
        else:
            summary['delta_'+col]=diff
    summary.to_csv(out/'summary.csv',index=False)
    summary.insert(4,'사건별 평균 IoU (pooled IoU)',[f'{m:.2%} ({p:.2%})' for m,p in zip(summary.macro,summary.pooled)])
    print(summary.drop(columns=['macro','pooled']).round(3).to_string(index=False))
    paired=pd.DataFrame(transitions)
    paired.to_csv(out/'transitions.csv',index=False)
    print(paired.to_string(index=False))


def main():
    from matched_area_lengths import validation_windows
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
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
    train=rows[rows.ts.eq(4)&rows.role.eq('train')]
    common,_=validation_windows(prep,run)
    val=rows[rows.ts.eq(4)&rows.role.eq('val')]
    val=val[val.set_index(['event','target_date']).index.isin(common.set_index(['event','target_date']).index)]
    manifest=pd.read_csv(ref/'training_windows.csv',dtype={'event':str,'component':str})
    folds=manifest.component.map(fold_assignment(manifest))
    if not manifest.fold.eq(folds).all():
        raise ValueError('Unexpected incident OOF map assignments')
    if ((len(train),train.event.nunique(),len(val),val.event.nunique(),val.nan_zero_positives.gt(0).sum())
            !=(1408,102,200,13,141) or set(train.component)&set(val.component) or set(train.event)&set(val.event)):
        raise ValueError('Unexpected train or paired validation cohort')
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    out=Path(tempfile.mkdtemp(prefix='ts4-segment-counts-',dir=run))
    print('Output:',out,flush=True)
    def data(windows):
        return Forecasts(windows,prep/'cache',ref/'inputs',True,4)
    fitted=train_counts(data(train),'cuda',out)
    head=SpreadCNN(4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    archive=pd.read_csv(ref/'val_frames.csv',dtype={'event':str}).query("arm=='boundary_afba'").set_index(KEY,verify_integrity=True)
    report(evaluate(data(val),head,fitted,archive,'cuda'),out)
    print('Results:',out)


if __name__=='__main__':
    main()
