"""Fine-tune only segment offsets on a frozen TS2 label-boundary + AF/BA CNN."""
import argparse
from copy import deepcopy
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
    if x.shape[0] not in (44, 86):
        raise ValueError(f"Expected 2 or 4 days of 21 channels plus AF/BA, got {x.shape}")
    for t in range((x.shape[0] - 2) // 21):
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


def find_checkpoint(run, selection):
    if selection=='latest':
        paths=list(run.glob('ts2-share-adapter-*/adapter.pt'))
        if not paths:
            raise FileNotFoundError(f'No saved adapter.pt under {run}/ts2-share-adapter-*')
        path=max(paths,key=lambda f:(f.stat().st_mtime_ns,f.name,str(f)))
    else:
        path=Path(selection).expanduser()
        if path.is_dir():
            path=path/'adapter.pt'
    if not path.is_file() or path.name!='adapter.pt' or not path.parent.parent.samefile(run):
        raise ValueError(f'Expected a completed adapter under this lengths run: {path}')
    return path


def load_adapter(path,device,ts=2):
    ck=torch.load(path,map_location=device,weights_only=True)
    mu,sd=ck['mu'],ck['sd']
    if (ck['epochs']!=EPOCHS or mu.shape!=(5+15*ts,) or sd.shape!=mu.shape or
            not mu.isfinite().all() or not sd.isfinite().all() or not (sd>0).all()):
        raise ValueError(f'Invalid TS{ts} adapter checkpoint: {path}')
    layer=nn.Linear(mu.numel(),1,bias=False).to(device)
    layer.load_state_dict(ck['model'])
    if not layer.weight.isfinite().all():
        raise ValueError(f'Nonfinite adapter weights: {path}')
    return layer.eval(),mu,sd


def canonical_scores(data,cnn,device):
    # Run the original evaluation implementation from the HPC experiment snapshot.
    # Capture its actual forward output; both compared arms use this same inference.
    from spread_afba import evaluate as reference_evaluate
    captured=[]
    def capture(_net,_args,output):
        logits=output[0]
        captured.append((logits.cpu().numpy().copy(),logits.sigmoid().ge(.5).cpu().numpy()))
    cnn.eval()
    hook=cnn.register_forward_hook(capture)
    try:
        metrics=reference_evaluate(cnn,data,device)
    finally:
        hook.remove()
    if len(captured)!=len(data.rows) or list(zip(metrics.event,metrics.date))!=[
            (r.event,r.target_date) for r in data.rows]:
        raise ValueError('Snapshot evaluation returned different dates or number of forwards')
    return captured,metrics.set_index(KEY,verify_integrity=True)


@torch.no_grad()
def evaluate(data,cnn,fitted,archive,device,out):
    layer,mu,sd = fitted
    rows,audit=[],[]
    precision_probe=None
    captured,replay=canonical_scores(data,cnn,device)
    for r,(score,thresholded) in zip(data.rows,captured):
        x,past,owner=data.inputs(r)
        x,owner=x.numpy(),owner.numpy()
        base=thresholded & ~past.numpy()
        pos,g=segments(owner,past.numpy())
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
        key=(r.event,r.target_date)
        fields=['tp','fp','fn']
        current=pixel_counts(base,y)
        if current!=tuple(replay.loc[key,fields]):
            raise ValueError(f'Baseline mask differs from snapshot evaluator on the same forward: {key}')
        old=archive.loc[key,fields]
        if int(old.tp+old.fn)!=int(y.sum()):
            raise ValueError(f'Archive and replay use different target counts: {key}')
        record=dict(event=r.event,date=r.target_date,last_input=r.last_input,
                    near_zero_logits=int((np.abs(score[~past.numpy()])<=1e-4).sum()))
        for field,a,b in zip(fields,old,current):
            record['archived_'+field]=int(a)
            record['replay_'+field]=b
            record['delta_'+field]=b-int(a)
        if precision_probe is None and current!=tuple(old):
            # Diagnostic only, never choose precision on the validation labels.
            probe=deepcopy(cnn).to(dtype=torch.float64).eval()
            precise=probe(torch.from_numpy(x)[None].to(device,dtype=torch.float64))[0]
            precise_map=(precise.sigmoid().cpu().ge(.5)&~past).numpy()
            precise_counts=pixel_counts(precise_map,y)
            precision_probe=dict(event=r.event,date=r.target_date,
                                 changed_pixels_fp32_vs_fp64=int(np.count_nonzero(base!=precise_map)),
                                 fp64_tp=precise_counts[0],fp64_fp=precise_counts[1],fp64_fn=precise_counts[2],
                                 fp64_matches_archive_counts=precise_counts==tuple(old))
            (out/'precision_probe.json').write_text(json.dumps(precision_probe,indent=2))
            del probe
        audit.append(record)
        for arm,m in [('baseline',base),('adapter',pred)]:
            tp,fp,fn = pixel_counts(m,y)
            rows.append(dict(event=r.event,date=r.target_date,arm=arm,tp=tp,fp=fp,fn=fn,actual=tp+fn,
                             budget4km=int(m.ravel()[pos].sum()),predicted=tp+fp,
                             iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
    audit=pd.DataFrame(audit)
    audit.to_csv(out/'baseline_replay_audit.csv',index=False)
    delta=['delta_tp','delta_fp','delta_fn']
    mismatch=audit[audit[delta].ne(0).any(axis=1)]
    if len(mismatch):
        print(f'ARCHIVE COUNTS DIFFER on {len(mismatch)}/{len(audit)} windows. '
              'The paired comparison uses only the current frozen-CNN replay.',flush=True)
        print(mismatch.head(10).to_string(index=False))
        print('Precision check (diagnostic only):',precision_probe)
    else:
        print(f'Archived TP/FP/FN reproduced on all {len(audit)} windows.',flush=True)
    return pd.DataFrame(rows),len(mismatch)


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
    p.add_argument('--eval-only',metavar='CHECKPOINT_OR_LATEST',
                   help='Skip training; load adapter.pt from a run folder, file, or latest under lengths_run')
    args=p.parse_args()
    run=args.lengths_run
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
    def data(w):
        return Forecasts(w,prep/'cache',dest/'inputs',True,2)
    if args.eval_only:
        checkpoint=find_checkpoint(run,args.eval_only)
        model=load_adapter(checkpoint,'cuda')
        out=Path(tempfile.mkdtemp(prefix='evaluation-',dir=checkpoint.parent))
        print('Evaluation only; loaded:',checkpoint,flush=True)
    else:
        out=Path(tempfile.mkdtemp(prefix='ts2-share-adapter-',dir=run))
        print('Training directory:',out,flush=True)
        samples=collect(data(tr),cnn,'cuda')
        model=fit(samples,'cuda',out)
        checkpoint=out/'adapter.pt'
    print('GPU',torch.cuda.get_device_name(0),'| Results:',out,flush=True)
    frames,mismatches=evaluate(data(val),cnn,model,arc,'cuda',out)
    status=dict(archive_count_mismatch_windows=mismatches, paired_reference='current_snapshot_replay',
                windows=len(val),adapter=str(checkpoint),torch_version=str(torch.__version__),
                gpu=torch.cuda.get_device_name(0),cudnn_version=torch.backends.cudnn.version(),
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    for file in [checkpoint,dest/'label_boundary_afba/best.pt',dest/'spread_frames.csv',
                 run/'code/spread_afba.py']:
        status.setdefault('sha256',{})[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    (out/'baseline_status.json').write_text(json.dumps(status,indent=2))
    result_dir=out
    if mismatches:
        result_dir=out/'paired_current_baseline'
        result_dir.mkdir()
    report(frames,result_dir)
    event_report(frames,result_dir)
    print('Paired metrics:',result_dir,flush=True)
    print('Results:',out)


if __name__=='__main__':
    main()
