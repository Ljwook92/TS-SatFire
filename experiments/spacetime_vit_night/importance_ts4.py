"""Paired group ablation on frozen TS4 day/night ViT and label-boundary spread CNN."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import torch

VIT_GROUPS = {'day_thermal': [0,1,2,3,13], 'night_I4_I5': [11,12,14],
              'spectral_change': [4,5,6,7,8], 'hotspot_distance_density': [9,10]}
LOCAL_GROUPS = {'boundary_history': [0,1,17,20], 'day_I4': [2], 'delta_I4': [3,4,5,6],
                'wind': [7,8], 'terrain': [9,10,11], 'FRP_hotspots': [12,13,14,15,16],
                'NDVI_EVI2': [18,19]}
HEAD_GROUPS = {name: [j*21+c for j in range(4) for c in channels]
               for name,channels in LOCAL_GROUPS.items()}
HEAD_GROUPS.update({'AF_map':[84], 'BA_map':[85], 'AF_BA_maps':[84,85]})
KEY = ['event','date']


def training_medians(data):
    # One fixed spatial subsample per training window; retain a separate median per time slot.
    sample = np.empty((len(data.rows),86,16,16),dtype=np.float32)
    for i,r in enumerate(data.rows):
        x,_,_ = data.inputs(r)
        sample[i] = x[:,::16,::16].numpy()
    return np.median(sample,axis=(0,2,3))


def pixel_counts(pred,truth):
    return (int((pred&truth).sum()),int((pred&~truth).sum()),int((~pred&truth).sum()))


@torch.inference_mode()
def score_day(vit,head,images,labels,x,past,truth,medians):
    # images have shape [task, time, band, row, col]. Fixed labels and support for every perturbation.
    out = {}
    def spread_counts(local):
        pred = head(local[None])[0].sigmoid().cpu().ge(.5) & ~past
        return pixel_counts(pred,truth)
    for name,channels in {'baseline':[],**VIT_GROUPS}.items():
        inputs = images.clone()
        if channels:
            inputs[:,:,channels] = 0
        probs = torch.stack([vit(inputs[j:j+1],j)[0,-1].sigmoid() for j in (0,1)])
        if not probs.isfinite().all():
            raise ValueError('Nonfinite ViT probability')
        for j,task in enumerate(['AF','BA']):
            known = labels[2+j,-1]
            out[('vit',name,task)] = (*pixel_counts(probs[j].cpu().ge(.5)[known],labels[j,-1][known]),int(known.sum()))
        changed = x.clone()
        changed[-2:] = probs
        out[('vit',name,'spread')] = (*spread_counts(changed),truth.numel())
    out[('cnn','baseline','spread')] = (*spread_counts(x),truth.numel())
    if out[('vit','baseline','spread')]!=out[('cnn','baseline','spread')]:
        raise ValueError('Reconstructed unmodified ViT maps do not reproduce spread counts')
    for name,channels in HEAD_GROUPS.items():
        changed = x.clone()
        changed[channels] = medians[channels,None,None]
        out[('cnn',name,'spread')] = (*spread_counts(changed),truth.numel())
    return out


def report(f,out):
    events=[]
    rows=[]
    for cohort,data in [('all',f),('recorded_growth',f[f.growth])]:
        data=data[data.known>0].copy()
        union=data.tp+data.fp+data.fn
        data['iou']=data.tp.div(union.where(union>0)).fillna(1.)
        for (stage,group,task),g in data.groupby(['stage','variable_group','task']):
            e=g.groupby('event').agg(mean_iou=('iou','mean'),windows=('iou','size'),tp=('tp','sum'),
                                     fp=('fp','sum'),fn=('fn','sum')).reset_index()
            events.append(e.assign(cohort=cohort,stage=stage,variable_group=group,task=task))
            tp,fp,fn=g[['tp','fp','fn']].sum()
            rows.append(dict(cohort=cohort,stage=stage,variable_group=group,task=task,events=len(e),windows=len(g),
                             macro=e.mean_iou.mean(),pooled=tp/(tp+fp+fn) if tp+fp+fn else np.nan,fp=fp,fn=fn))
    summary=pd.DataFrame(rows)
    keys=['cohort','stage','task']
    baseline=summary[summary.variable_group.eq('baseline')].set_index(keys)
    for col in ['macro','pooled','fp','fn']:
        ref=summary.set_index(keys).index.map(baseline[col])
        if col in ['macro','pooled']:
            summary['drop_'+col+'_pp']=(ref-summary[col])*100
        else:
            summary['delta_'+col]=summary[col]-ref
    pd.concat(events,ignore_index=True).to_csv(out/'events.csv',index=False)
    f.to_csv(out/'frames.csv',index=False)
    summary.to_csv(out/'importance.csv',index=False)
    summary['사건별 평균 IoU (pooled IoU)']=[f'{a:.2%} ({b:.2%})' for a,b in zip(summary.macro,summary.pooled)]
    print(summary[summary.cohort.eq('all')].sort_values(['task','stage','drop_macro_pp'],ascending=[True,True,False])[
        ['task','stage','variable_group','사건별 평균 IoU (pooled IoU)','drop_macro_pp','drop_pooled_pp','delta_fp','delta_fn']
    ].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run
    ref=Path((run/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    clean,prep=Path(cfg['clean']),Path(cfg['prep'])
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from clean_ts4 import dataset
    from window_run import NightViT
    from spread_afba import SpreadCNN,Forecasts

    windows=pd.read_csv(ref/'val_windows.csv',dtype={'event':str})
    common=None
    for ts in [2,4,6]:
        frames=pd.read_csv(run/f'TS{ts}/spread_frames.csv',dtype={'event':str})
        arm=frames[frames.source.eq('label') & frames.arm.eq('boundary_afba')].set_index(KEY,verify_integrity=True)
        if ts==4:
            archive=arm
        common=set(arm.index) if common is None else common.intersection(arm.index)
    val=windows[windows.set_index(['event','target_date']).index.isin(common)]
    tr=pd.read_csv(ref/'training_windows.csv',dtype={'event':str,'component':str})
    if (len(common)!=200 or len(val)!=200 or val.event.nunique()!=13 or not val.role.eq('val').all()
            or not tr.role.eq('train').all() or len(tr)!=1408 or set(tr.event).intersection(val.event)):
        raise ValueError('Unexpected validation or training cohort')
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    def local(rows):
        return Forecasts(rows,prep/'cache',ref/'inputs',True,4)
    medians=torch.from_numpy(training_medians(local(tr))).cuda()
    data=local(val)
    imgs=dataset(clean/'cache',['val'],ts=4)
    by_issue={(event,slots[-1].date):i for i,(event,_,slots) in enumerate(imgs.windows)}
    vit=NightViT(ts=4).cuda().eval()
    vit.load_state_dict(torch.load(clean/'best.pt',map_location='cpu',weights_only=True)['model'])
    head=SpreadCNN(4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    records=[]
    for i,r in enumerate(data.rows):
        x,past,_=data.inputs(r)
        truth=data.truth(r,past)
        images,labels,*_=imgs[by_issue[(r.event,r.last_input)]]
        stats=score_day(vit,head,images.cuda(),labels,x.cuda(),past,truth,medians)
        expected=tuple(archive.loc[(r.event,r.target_date),['tp','fp','fn']])
        if stats[('cnn','baseline','spread')][:3]!=expected:
            raise ValueError(f'Original forecast changed for {r.event} {r.target_date}')
        growth=bool(truth.any())
        for (stage,group,task),scores in stats.items():
            date=r.target_date if task=='spread' else r.last_input
            records.append((r.event,date,stage,group,task,growth,*scores))
        if (i+1)%25==0:
            print(f'{i+1}/{len(data.rows)} windows',flush=True)
    out=Path(mkdtemp(prefix='ts4-group-importance-',dir=run))
    frame=pd.DataFrame(records,columns=KEY+['stage','variable_group','task','growth','tp','fp','fn','known'])
    report(frame,out)
    print('Results:',out)


if __name__=='__main__':
    main()
