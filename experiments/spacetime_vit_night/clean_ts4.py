"""Train a fresh TS4 ViT and score only the final observation of each window."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

from clean_split import prepare
from last_day import DATE, audit_split, target_dates, counts


def dataset(cache, roles, targets=None, ts=4):
    from window_run import Windows
    data = Windows(cache, roles, 'dense', ts=ts)
    def keep(w):
        event,role,rows = w
        if rows[0] is None or (pd.Timestamp(rows[-1].date)-pd.Timestamp(rows[0].date)).days != ts-1:
            return False
        return targets is None or (role[5:].upper(),event,rows[-1].date) in targets
    data.windows = [w for w in data.windows if keep(w)]
    if not data.windows or len({(w[0], w[2][-1].date) for w in data.windows}) != len(data):
        raise ValueError(f'Empty or duplicate last dates for {roles}')
    return data


@torch.inference_mode()
def score(net, data, device):
    net.eval()
    rows = []
    for x,y,event,role,dates in data:
        for j,task in enumerate(('AF','BA')):
            if role != 'val' and role != 'test_'+task.lower():
                continue
            pred = net(x[j:j+1].to(device),j)[0,-1].sigmoid().ge(.5).cpu().numpy()
            known = y[j+2,-1].numpy()
            truth = y[j,-1].numpy()
            tp,fp,fn = counts(pred, truth, known)
            rows.append((task,event,dates[-1],int(known.sum()),tp,fp,fn))
    return pd.DataFrame(rows,columns=DATE+['known','tp','fp','fn'])


def frame_iou(f):
    union = f.tp+f.fp+f.fn
    return f.tp.div(union.where(union>0)).fillna(1.)


def train(cache, out, device, epochs, batch, ts=4, model_factory=None):
    from window_run import NightViT
    from run import objective, save
    torch.manual_seed(4200)
    net = (model_factory or NightViT)(ts=ts).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    training = dataset(cache,['train'],ts=ts)
    validation = dataset(cache,['val'],ts=ts)
    for name,data in [('train',training),('val',validation)]:
        index = [(e,rows[0].date,rows[-1].date) for e,_,rows in data.windows]
        pd.DataFrame(index,columns=['event','start','target']).to_csv(out/f'{name}_windows.csv',index=False)
        print(name,len(set(r[0] for r in index)),'fires',len(index),'windows',flush=True)
    history, best, age, best_weights, best_epoch = [], -1., 0, None, 0
    if (out/'last.pt').exists():
        ck = torch.load(out/'last.pt',map_location=device,weights_only=True)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        history,best,age,best_weights,best_epoch = [ck[k] for k in ('history','best','age','best_weights','best_epoch')]
    for epoch in range(len(history)+1,epochs+1):
        if age >= 12:
            break
        net.train()
        loader = DataLoader(training,batch_size=batch,shuffle=True,
                            generator=torch.Generator().manual_seed(4200+epoch))
        for step,(x,y,*_) in enumerate(loader,1):
            opt.zero_grad(set_to_none=True)
            for j in (0,1):
                known = y[:,j+2,-1].to(device)
                if known.any():
                    logits = net(x[:,j].to(device),j)[:,-1]
                    loss = objective(logits,y[:,j,-1].to(device),known)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite loss')
                    (.5*loss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step==1 or step%100==0:
                print(f'epoch {epoch} batch {step}/{len(loader)}',flush=True)
        v = score(net,validation,device).query('known>0').copy()
        v['iou'] = frame_iou(v)
        metrics = v.groupby(['task','event']).iou.mean().groupby('task').mean()
        measure = float((metrics['AF']+metrics['BA'])/2)
        age += 1
        if measure>best:
            best,best_epoch,age = measure,epoch,0
            best_weights = deepcopy(net.state_dict())
        history.append(dict(epoch=epoch,af=float(metrics.AF),ba=float(metrics.BA)))
        save(dict(model=net.state_dict(),opt=opt.state_dict(),history=history,best=best,age=age,
                  best_weights=best_weights,best_epoch=best_epoch),out/'last.pt')
        pd.DataFrame(history).to_csv(out/'validation.csv',index=False)
        print(history[-1],flush=True)
    save(dict(model=best_weights,epoch=best_epoch,ts=ts,day_only=False),out/'best.pt')


def compare(parent, out, targets, device, archive):
    from window_run import NightViT
    keys = set(targets[DATE].itertuples(index=False,name=None))
    results = []
    for model,cache,checkpoint in [('original',parent/'cache',parent/'best.pt'),
                                   ('clean',out/'cache',out/'best.pt')]:
        ck = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if ck.get('ts',4) != 4 or ck.get('day_only',False):
            raise ValueError(f'Wrong checkpoint: {checkpoint}')
        net = NightViT(ts=4).to(device)
        net.load_state_dict(ck['model'])
        f = score(net,dataset(cache,['test_af','test_ba'],keys),device).sort_values(DATE)
        if set(f[DATE].itertuples(index=False,name=None)) != keys:
            raise ValueError('Target dates differ')
        if model=='original' and archive is not None:
            cols=DATE+['known','tp','fp','fn']
            old=pd.read_csv(archive,dtype={'event':str}).sort_values(DATE)
            pd.testing.assert_frame_equal(f[cols].reset_index(drop=True),old[cols].reset_index(drop=True))
        f['truth'] = f.tp+f.fn
        if results:
            pd.testing.assert_frame_equal(results[0][DATE+['known','truth']].reset_index(drop=True),
                                          f[DATE+['known','truth']].reset_index(drop=True))
        results.append(f.assign(model=model,epoch=ck['epoch']))
    all_rows = pd.concat(results,ignore_index=True)
    all_rows['iou'] = frame_iou(all_rows)
    all_rows.to_csv(out/'test_dates.csv',index=False)
    records,events = [],[]
    for name,rows in [('AF_all',all_rows[all_rows.task=='AF']),
                      ('BA_all',all_rows[all_rows.task=='BA']),
                      ('BA_known_background',all_rows[(all_rows.task=='BA') & (all_rows.known>all_rows.truth)])]:
        if rows.empty:
            raise ValueError(f'No dates for {name}')
        for model,f in rows.groupby('model'):
            by_event=f.groupby('event',as_index=False).agg(dates=('iou','size'),mean_iou=('iou','mean'),
                                                           tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'))
            events.append(by_event.assign(cohort=name,model=model))
            tp,fp,fn = f[['tp','fp','fn']].sum()
            records.append(dict(cohort=name,model=model,events=len(by_event),dates=len(f),
                                macro_iou=by_event.mean_iou.mean(),pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                                tp=tp,fp=fp,fn=fn))
    result=pd.DataFrame(records)
    for metric in ('macro_iou','pooled_iou','fp','fn'):
        baseline=result[result.model=='original'].set_index('cohort')[metric]
        scale=100 if metric.endswith('iou') else 1
        result['delta_'+metric+('_pp' if scale==100 else '')]=scale*(result[metric]-result.cohort.map(baseline))
    pd.concat(events,ignore_index=True).to_csv(out/'test_events.csv',index=False)
    result.to_csv(out/'comparison.csv',index=False)
    print(result.to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('parent',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--archive',type=Path,required=True)
    args=parser.parse_args()
    parent,out=args.parent,args.out
    snap=parent/'lengths_2_4_6/code'
    sys.path[:0]=[str(snap),str(snap/'shared')]
    torch.ones(1,device='cuda')
    print('Current GPU:',torch.cuda.get_device_name(0),flush=True)
    table=pd.read_csv(parent/'cache/manifest.csv',dtype={'event':str})
    audit_split(parent,table)
    targets=target_dates(table)
    sizes = targets.groupby('task').agg(events=('event','nunique'),dates=('date','size'))
    if sizes.to_dict('index') != {'AF':{'events':17,'dates':85},'BA':{'events':24,'dates':699}}:
        raise ValueError('Unexpected frozen test dates')
    archived_keys = pd.read_csv(args.archive, usecols=DATE, dtype={'event':str})
    pd.testing.assert_frame_equal(archived_keys[DATE].sort_values(DATE).reset_index(drop=True),targets)
    if not (out/'cache/manifest.csv').exists():
        prepare(parent,out,table)
    epochs,batch=map(int,(parent/'settings').read_text().split())
    if not (out/'best.pt').exists():
        train(out/'cache',out,'cuda',epochs,batch)
    compare(parent,out,targets,'cuda',args.archive)


if __name__=='__main__':
    main()
