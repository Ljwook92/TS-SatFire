"""Paired next-calendar-day spread experiment with grouped out-of-fold AF/BA maps."""
import argparse
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from af_rise_validation import verify_grid
from clean_ts4 import dataset

OOF_EPOCHS = 6
HEAD_EPOCHS = 20
ARMS = ('boundary', 'boundary_afba')


def fold_assignment(rows):
    sizes = rows.groupby('component').size().sort_index().sort_values(ascending=False, kind='stable')
    loads, folds = [0,0], {}
    for group,n in sizes.items():
        k = int(np.argmin(loads))
        folds[group] = k
        loads[k] += n
    if not min(loads):
        raise ValueError('Need two nonempty training folds')
    return folds


def restrict(data, events):
    import copy
    part = copy.copy(data)
    part.windows = [w for w in data.windows if w[0] in events]
    return part


def train_norm(cache, meta, events):
    stats = np.zeros((2,3,13),dtype='f8')
    for r in meta[meta.event.isin(events)].itertuples():
        with np.load(cache/r.file) as z:
            for j,name in enumerate(('AF','BA')):
                x = z[name][:,::8,::8].astype('f8')
                x[~np.isfinite(x)] = np.nan
                stats[j,0] += np.isfinite(x).sum((1,2))
                stats[j,1] += np.nansum(x,axis=(1,2))
                stats[j,2] += np.nansum(x*x,axis=(1,2))
    if (stats[:,0]==0).any():
        raise ValueError('Unobserved fold normalization channel')
    mu = stats[:,1]/stats[:,0]
    sd = np.sqrt(np.maximum(stats[:,2]/stats[:,0]-mu**2,1e-8))
    return mu.astype('f4')[:,:,None,None],sd.astype('f4')[:,:,None,None]


def oof_model(data, meta, events, folder, device, ts=4, model_factory=None):
    from window_run import NightViT
    from run import objective, save
    folder.mkdir(exist_ok=True)
    subset = restrict(data,events)
    if not subset.windows:
        raise ValueError('Empty fold training data')
    path = folder/'norm.npz'
    if not path.exists():
        mu,sd = train_norm(data.cache,meta,events)
        tmp = folder/'norm.tmp.npz'
        np.savez(tmp,mu=mu,sd=sd)
        tmp.replace(path)
    with np.load(path) as f:
        subset.mu,subset.sd = f['mu'],f['sd']
    torch.manual_seed(4200)
    net = (model_factory or NightViT)(ts=ts).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    ckpt = folder/'last.pt'
    first = 1
    if ckpt.exists():
        ck = torch.load(ckpt,map_location=device,weights_only=True)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        first = ck['epoch']+1
    for epoch in range(first,OOF_EPOCHS+1):
        net.train()
        loader = DataLoader(subset,batch_size=1,shuffle=True,
                            generator=torch.Generator().manual_seed(4200+epoch))
        for step,(x,y,*_) in enumerate(loader,1):
            opt.zero_grad(set_to_none=True)
            for j in (0,1):
                known = y[:,j+2,-1].to(device)
                if known.any():
                    logits = net(x[:,j].to(device),j)[:,-1]
                    loss = objective(logits,y[:,j,-1].to(device),known)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite ViT loss')
                    (.5*loss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step==1 or step%100==0:
                print(folder.name,'epoch',epoch,'batch',step,'/',len(loader),flush=True)
        save(dict(epoch=epoch,model=net.state_dict(),opt=opt.state_dict()),ckpt)
    return net.eval(),subset.mu,subset.sd


@torch.inference_mode()
def write_maps(net,data,rows,root,device,ts=4):
    keys = {(r.event,r.last_input) for r in rows.itertuples()}
    seen = set()
    for i,(event,_,window) in enumerate(data.windows):
        day = window[-1].date
        key = (event,day)
        if key not in keys:
            continue
        if date.fromisoformat(day)-date.fromisoformat(window[0].date)!=timedelta(days=ts-1):
            raise ValueError(f'Incomplete ViT history: {key}')
        seen.add(key)
        path = root/event/(day+'.npy')
        if path.exists():
            continue
        x,*_ = data[i]
        probs = torch.stack([net(x[j:j+1].to(device),j)[0,-1].sigmoid() for j in (0,1)])
        if not probs.isfinite().all():
            raise ValueError('Nonfinite AF/BA input')
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix('.tmp.npy')
        np.save(tmp,probs.cpu().numpy().astype('f4'))
        tmp.replace(path)
    if seen != keys:
        raise ValueError(f'Missing as-of maps: {list(keys-seen)[:5]}')


class SpreadCNN(nn.Module):
    def __init__(self,ts=4,keep_channels=None):
        super().__init__()
        self.keep_channels = keep_channels
        channels = 21*ts+2 if keep_channels is None else len(keep_channels)
        if keep_channels is not None and tuple(keep_channels[-2:]) != (21*ts,21*ts+1):
            raise ValueError('AF and BA must be the last two CNN inputs')
        self.net = nn.Sequential(nn.Conv2d(channels,24,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(24,16,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(16,1,1))
        with torch.no_grad():
            self.net[0].weight[:,-2:].zero_()

    def forward(self,x):
        if self.keep_channels is not None:
            x = x[:,self.keep_channels]
        return self.net(x)[:,0]


class Forecasts:
    def __init__(self, rows, cache, maps, augmented, ts=4):
        self.ts = ts
        self.rows = list(rows.itertuples(index=False))
        self.cache,self.maps,self.augmented = cache,maps,augmented

    def inputs(self,r):
        day = date.fromisoformat(r.target_date)
        seq = []
        for j in range(self.ts):
            i = r.target_index-self.ts+j
            with np.load(self.cache/r.event/f'{i:03d}.npz') as z:
                if str(z['date']) != str(day-timedelta(days=self.ts-j)):
                    raise ValueError(f'Input date mismatch: {r.event}/{i}')
                x = z['local']
                if j==0:
                    x[[3,4,5,6]] = 0
                seq.append(x)
                if j==self.ts-1:
                    past = np.unpackbits(z['past']).reshape(256,256).astype(bool)
                    owner = z['owner']
        extra = np.load(self.maps/r.event/(r.last_input+'.npy')) if self.augmented else np.zeros((2,256,256),'f4')
        return torch.from_numpy(np.concatenate([*seq,extra]).astype('f4')),torch.from_numpy(past),torch.from_numpy(owner)

    def truth(self,r,past):
        with np.load(self.cache/r.event/f'{r.target_index:03d}.npz') as z:
            y = np.unpackbits(z['new']).reshape(256,256).astype(bool)
            if str(z['date'])!=r.target_date or y.sum()!=r.nan_zero_positives or (y & past.numpy()).any():
                raise ValueError(f'Target mismatch: {r.event}/{r.target_date}')
        return torch.from_numpy(y)


@torch.inference_mode()
def evaluate(net,ds,device,output=None):
    net.eval()
    frames = []
    for r in ds.rows:
        x,past,_ = ds.inputs(r)
        logits = net(x[None].to(device))[0]
        if not logits.isfinite().all():
            raise ValueError('Nonfinite forecast')
        prob = logits.sigmoid().cpu().masked_fill(past,0)
        pred = prob>=.5
        if output:
            path = output/r.event/(r.target_date+'.npz')
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,issued=r.last_input,target=r.target_date,
                                probability=prob.numpy(),prediction=np.packbits(pred.numpy(),axis=-1))
            tmp.replace(path)
        y = ds.truth(r,past)
        frames.append((r.event,r.target_date,int((pred&y).sum()),int((pred&~y).sum()),int((~pred&y).sum())))
    return pd.DataFrame(frames,columns=['event','date','tp','fp','fn'])


def pooled(f):
    tp,fp,fn = f[['tp','fp','fn']].sum()
    return float(tp/(tp+fp+fn)) if tp+fp+fn else float('nan')


def fit_head(ds,val,out,device,model_factory=SpreadCNN):
    from train import boundary_loss
    from run import objective,save
    out.mkdir(exist_ok=True)
    torch.manual_seed(4211)
    net = model_factory(ds.ts).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0005)
    history,best,weights,best_epoch = [],-1.,None,0
    last = out/'last.pt'
    if last.exists():
        ck = torch.load(last,map_location=device,weights_only=True)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        history,best,weights,best_epoch = [ck[k] for k in ('history','best','weights','best_epoch')]
    for epoch in range(len(history)+1,HEAD_EPOCHS+1):
        if epoch-1-best_epoch>=6:
            break
        net.train()
        order = torch.randperm(len(ds.rows),generator=torch.Generator().manual_seed(4211+epoch)).tolist()
        for step,i in enumerate(order,1):
            r = ds.rows[i]
            x,past,owner = ds.inputs(r)
            truth = ds.truth(r,past)[None].to(device)
            known = (~past)[None].to(device)
            if not known.any():
                continue
            opt.zero_grad(set_to_none=True)
            scores = net(x[None].to(device))
            loss = objective(scores,truth,known)+boundary_loss(scores,owner[None].to(device),truth)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite spread loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step==1 or step%200==0:
                print(out.name,'epoch',epoch,'window',step,'/',len(order),flush=True)
        metric = pooled(evaluate(net,val,device))
        if not np.isfinite(metric):
            raise ValueError('No validation union')
        if metric>best:
            best,best_epoch,weights = metric,epoch,deepcopy(net.state_dict())
        history.append(dict(epoch=epoch,validation_pooled=metric))
        save(dict(model=net.state_dict(),opt=opt.state_dict(),history=history,
                  best=best,best_epoch=best_epoch,weights=weights),last)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        print(out.name,history[-1],flush=True)
    save(dict(model=weights,epoch=best_epoch),out/'best.pt')


def report(results,out,split):
    first,second = results
    keys=['event','date']
    if first.duplicated(keys).any() or not first[keys].equals(second[keys]) or not (first.tp+first.fn).equals(second.tp+second.fn):
        raise ValueError('Unpaired forecast evaluation')
    frames=pd.concat([f.assign(arm=arm) for f,arm in zip(results,ARMS)],ignore_index=True)
    frames.to_csv(out/f'{split}_frames.csv',index=False)
    union=frames.tp+frames.fp+frames.fn
    frames['iou']=frames.tp.div(union.where(union>0)).fillna(1.)
    events,summary=[],[]
    for cohort,sub in [('all',frames),('recorded_growth',frames[frames.tp+frames.fn>0])]:
        for arm,g in sub.groupby('arm',sort=False):
            ev=g.groupby('event').agg(windows=('iou','size'),mean_iou=('iou','mean'),tp=('tp','sum'),
                                      fp=('fp','sum'),fn=('fn','sum')).reset_index()
            events.append(ev.assign(arm=arm,cohort=cohort))
            tp,fp,fn = g[['tp','fp','fn']].sum()
            summary.append(dict(cohort=cohort,arm=arm,events=len(ev),windows=len(g),pooled_iou=pooled(g),
                                event_macro_iou=ev.mean_iou.mean(),tp=tp,fp=fp,fn=fn,
                                recall=tp/(tp+fn) if tp+fn else np.nan))
    table=pd.DataFrame(summary)
    for metric in ('pooled_iou','event_macro_iou','fp','fn'):
        ref=table[table.arm==ARMS[0]].set_index('cohort')[metric]
        is_rate=metric.endswith('iou')
        table['delta_'+metric+('_pp' if is_rate else '')]=(table[metric]-table.cohort.map(ref))*(100 if is_rate else 1)
    pd.concat(events).to_csv(out/f'{split}_events.csv',index=False)
    table.to_csv(out/f'{split}_summary.csv',index=False)
    print(table.to_string(index=False),flush=True)


def execute(a):
    clean,prep,out=a.clean,a.prep,a.out
    parent=Path((clean/'source').read_text().strip())
    snap=parent/'lengths_2_4_6/code'
    sys.path[:0]=[str(snap),str(snap/'shared'),str(prep/'code')]
    from window_run import NightViT
    cache=clean/'cache'
    meta=pd.read_csv(cache/'manifest.csv',dtype={'event':str})
    split=pd.read_csv(clean/'split.csv',dtype=str)
    w=pd.read_csv(prep/'code/assets/windows.csv.gz',dtype={'event':str})
    w=w[(w.ts==4)&w.calendar_consecutive.eq(True)].merge(split,on='event',validate='many_to_one')
    w=w[w.role.isin(['train','val','test_ba'])].copy()
    if not w.split.eq(w.role.replace({'test_ba':'test'})).all() or w.duplicated(['event','target_date']).any():
        raise ValueError('Invalid event split or duplicate targets')
    if w.groupby('component').split.nunique().max()!=1:
        raise ValueError('Geographic component crosses forecast partitions')
    if not ((pd.to_datetime(w.target_date)-pd.to_datetime(w.last_input)).dt.days.eq(1) &
            (pd.to_datetime(w.target_date)-pd.to_datetime(w.first_input)).dt.days.eq(4)).all():
        raise ValueError('Nonconsecutive forecast')
    windows={k:g.reset_index(drop=True) for k,g in w.groupby('split')}
    sizes={k:(g.event.nunique(),len(g)) for k,g in windows.items()}
    if a.full and sizes!={'train':(102,1408),'val':(13,226),'test':(24,730)}:
        raise ValueError(f'Unexpected forecast cohort: {sizes}')
    print('Forecast cohorts (fires, dates):',sizes,flush=True)
    # Reject resuming with different upstream weights, splits, or cache locations.
    config={'clean':str(clean.resolve()),'prep':str(prep.resolve()),'raw':str(a.raw.resolve()),
            'vit_sha256':hashlib.sha256((clean/'best.pt').read_bytes()).hexdigest(),
            'split_sha256':hashlib.sha256((clean/'split.csv').read_bytes()).hexdigest(),
            'window_sha256':hashlib.sha256((prep/'code/assets/windows.csv.gz').read_bytes()).hexdigest()}
    cfg=out/'sources.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise ValueError('Input provenance changed; use a new run')
    if not cfg.exists():
        cfg.write_text(json.dumps(config,indent=2))
    evaluation=a.stage
    tr=windows['train']
    current=windows[evaluation]
    current.to_csv(out/f'{evaluation}_windows.csv',index=False)
    inspect_events=set(current.event)
    if evaluation=='val':
        inspect_events.update(tr.event)
    for e in sorted(inspect_events):
        verify_grid(a.raw,cache,e)
    maps=out/'inputs'
    if evaluation=='val':
        folds=fold_assignment(tr)
        tr=tr.assign(fold=tr.component.map(folds))
        tr.to_csv(out/'training_windows.csv',index=False)
        data=dataset(cache,['train'])
        for k in (0,1):
            fit=set(tr.loc[tr.fold!=k,'event'])
            hold=tr[tr.fold==k]
            if fit.intersection(hold.event) or set(tr.loc[tr.fold!=k,'component']).intersection(hold.component):
                raise ValueError('OOF overlap')
            net,mu,sd=oof_model(data,meta,fit,out/f'fold_{k}',a.device)
            hold_data=restrict(data,set(hold.event))
            hold_data.mu,hold_data.sd=mu,sd
            write_maps(net,hold_data,hold,maps,a.device)
            del net
    elif not (out/'validation_done').exists():
        raise ValueError('Complete both paired validation fits before test evaluation')
    net=NightViT(ts=4).to(a.device).eval()
    ck=torch.load(clean/'best.pt',map_location='cpu',weights_only=True)
    if ck['ts']!=4 or ck['day_only']:
        raise ValueError('Expected clean TS4 day+night checkpoint')
    net.load_state_dict(ck['model'])
    role='val' if evaluation=='val' else 'test_ba'
    write_maps(net,dataset(cache,[role]),current,maps,a.device)
    del net
    frames=[]
    for arm in ARMS:
        dest=out/arm
        augmented=arm==ARMS[1]
        sample=Forecasts(current,prep/'cache',maps,augmented)
        if evaluation=='val' and not (dest/'best.pt').exists():
            fit_head(Forecasts(tr,prep/'cache',maps,augmented),sample,dest,a.device)
        head=SpreadCNN().to(a.device)
        ck=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
        head.load_state_dict(ck['model'])
        frames.append(evaluate(head,sample,a.device,dest/'maps'/evaluation))
    report(frames,out,evaluation)
    if evaluation=='val':
        (out/'validation_done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['val','test'])
    for key in ('clean','prep','out','raw'):
        p.add_argument('--'+key,required=True,type=Path)
    args=p.parse_args()
    args.device='cuda'
    args.full=True
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    execute(args)
