"""Retrain reduced TS4 day/night AF/BA ViTs and boundary CNN, then score official kriging maps."""
import argparse
import fcntl
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

# Local experiment code plus the same backbone, loss and checkpoint utilities as the full model.
HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent/name) for name in ('spacetime_vit','boundary_gpu'))
import clean_ts4
import spread_afba as spread
from night_model import NightViT
from official_feature_importance import CNN, VIT
from ts4_residual_kriging import FIXED, load_windows, run_split

DROP_VIT = ('hotspot_density_2km','d_NBR2','day_I5','night_I5')
DROP_CNN = ('slope','delta_I4')
VIT_KEEP = tuple(i for i,name in enumerate(VIT) if name not in DROP_VIT)
CNN_KEEP = tuple(21*t+i for t in range(4) for i,name in enumerate(CNN[:21]) if name not in DROP_CNN)+(84,85)
vit_factory = partial(NightViT,keep_channels=VIT_KEEP)
cnn_factory = partial(spread.SpreadCNN,keep_channels=CNN_KEEP)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(old, new, out):
    keys = ['event','date']
    old = old.loc[old.strength.eq(FIXED)].set_index(keys,verify_integrity=True).sort_index()
    new = new.loc[new.strength.eq(FIXED)].set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(old.index,new.index)
    pd.testing.assert_series_equal(old.tp+old.fn,new.tp+new.fn)
    pd.testing.assert_series_equal(old.support_date.fillna(''),new.support_date.fillna(''))
    frames = pd.concat([old.assign(arm='full'),new.assign(arm='retrained_minus6')]).reset_index()
    frames.to_csv(out/'paired_dates.csv',index=False)
    records = []
    for cohort,f in [('all',frames),('growth',frames[frames.tp+frames.fn>0])]:
        for arm,g in f.groupby('arm',sort=False):
            tp,fp,fn = g[['tp','fp','fn']].sum()
            union = g.tp+g.fp+g.fn
            macro = (g.tp / union.where(union>0)).fillna(1.).groupby(g.event).mean().mean()
            records.append(dict(cohort=cohort,arm=arm,events=g.event.nunique(),windows=len(g),
                                macro=macro,pooled=tp/(tp+fp+fn),tp=tp,fp=fp,fn=fn))
    table = pd.DataFrame(records)
    base = table[table.arm.eq('full')].set_index('cohort')
    for col in ('macro','pooled','fp','fn'):
        diff = table[col]-table.cohort.map(base[col])
        if col in ('macro','pooled'):
            table['delta_'+col+'_pp'] = 100*diff
        else:
            table['delta_'+col] = diff
    table.to_csv(out/'comparison.csv',index=False)
    table['사건별 평균 IoU (pooled IoU)'] = [f'{m:.2%} ({p:.2%})' for m,p in zip(table.macro,table.pooled)]
    print(table.drop(columns=['macro','pooled']).round(4).to_string(index=False),flush=True)


def execute(prior,out):
    ref = prior.parent
    cfg = json.loads((ref/'sources.json').read_text())
    clean,prep = Path(cfg['clean']),Path(cfg['prep'])
    for file,key in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256'),
                     (clean/'best.pt','vit_sha256')]:
        if digest(file)!=cfg[key]:
            raise ValueError(f'Changed reference: {file}')
    windows = load_windows(ref,prep,clean)
    train,val,test = (windows[name] for name in ('train','val','test'))
    old = pd.read_csv(prior/'test_dates.csv',dtype={'event':str})
    archived = old[old.strength.eq(FIXED)].set_index(['event','date'],verify_integrity=True).sort_index()
    expected = test.set_index(['event','target_date']).sort_index()
    pd.testing.assert_index_equal(archived.index,expected.index.set_names(['event','date']))
    np.testing.assert_array_equal(archived.tp+archived.fn,expected.nan_zero_positives)
    folds = train.component.map(spread.fold_assignment(train))
    if not train.fold.eq(folds).all():
        raise ValueError('Different AF/BA cross-fitting folds')
    cache = clean/'cache'
    meta = pd.read_csv(cache/'manifest.csv',dtype={'event':str})
    epochs,batch = map(int,(Path((clean/'source').read_text().strip())/'settings').read_text().split())
    settings = dict(reference=str(prior.resolve()),vit_removed=DROP_VIT,cnn_removed=DROP_CNN,
                    vit_inputs=VIT_KEEP,cnn_inputs=CNN_KEEP,epochs=epochs,batch=batch,kriging_strength=FIXED,
                    baseline_dates_sha256=digest(prior/'test_dates.csv'), sources_sha256=digest(ref/'sources.json'),
                    train_sha256=digest(ref/'training_windows.csv'),norm_sha256=digest(cache/'norm.npz'),
                    code={p.name:digest(p) for p in [Path(__file__),HERE/'clean_ts4.py',HERE/'spread_afba.py',
                          HERE/'night_model.py',HERE/'ts4_residual_kriging.py']})
    path = out/'settings.json'
    text = json.dumps(settings,indent=2)
    if path.exists() and path.read_text()!=text:
        raise ValueError('Resume inputs changed')
    path.write_text(text)
    print('GPU:',torch.cuda.get_device_name(0),'| Output:',out,flush=True)
    print('Physical inputs: ViT 11, spread CNN 78 | main ViT max epochs / batch:',epochs,batch,flush=True)

    final = out/'vit'
    final.mkdir(exist_ok=True)
    if not (final/'best.pt').is_file():
        clean_ts4.train(cache,final,'cuda',epochs,batch,model_factory=vit_factory)
    all_train = clean_ts4.dataset(cache,['train'])
    maps = out/'afba'
    for k in (0,1):
        fit, hold = train[folds!=k],train[folds==k]
        if set(fit.event)&set(hold.event) or set(fit.component)&set(hold.component):
            raise ValueError('OOF incident overlap')
        net,mu,sd = spread.oof_model(all_train,meta,set(fit.event),out/f'fold_{k}','cuda',model_factory=vit_factory)
        held = spread.restrict(all_train,set(hold.event))
        held.mu,held.sd = mu,sd
        spread.write_maps(net,held,hold,maps,'cuda')
        del net
    net = vit_factory(ts=4).cuda().eval()
    net.load_state_dict(torch.load(final/'best.pt',map_location='cpu',weights_only=True)['model'])
    spread.write_maps(net,clean_ts4.dataset(cache,['val']),val,maps,'cuda')
    def forecasts(rows):
        return spread.Forecasts(rows,prep/'cache',maps,True)
    folder = out/'boundary_afba'
    if not (folder/'best.pt').is_file():
        spread.fit_head(forecasts(train),forecasts(val),folder,'cuda',model_factory=cnn_factory)
    spread.write_maps(net,clean_ts4.dataset(cache,['test_ba']),test,maps,'cuda')
    del net
    head = cnn_factory().cuda().eval()
    head.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['model'])
    data = forecasts(test)
    @torch.inference_mode()
    def probability(row):
        x,past,_ = data.inputs(row)
        return head(x[None].cuda())[0].sigmoid().cpu().masked_fill(past,0).numpy()
    new = run_split(test,prep/'cache',probability,[0.,FIXED],equal_area=True)
    budget = new.assign(area=new.tp+new.fp).pivot(index=['event','date'],columns='strength',values='area')
    if len(budget)!=730 or not budget[0.].eq(budget[FIXED]).all():
        raise ValueError('Daily kriging area disagrees with retrained CNN')
    compare(old,new,out)
    print('Results:',out,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior_equal_area_run',type=Path)
    parser.add_argument('--resume',type=Path,help='Existing retraining output from this experiment')
    args = parser.parse_args()
    prior = args.prior_equal_area_run
    if args.resume:
        out = args.resume
        if not out.parent.samefile(prior) or not (out/'settings.json').is_file():
            raise ValueError('Expected a retraining directory under the same comparison run')
    else:
        out = Path(tempfile.mkdtemp(prefix='retrained-minus6-',dir=prior))
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(prior,out)


if __name__=='__main__':
    main()
