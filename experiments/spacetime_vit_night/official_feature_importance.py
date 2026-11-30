"""Individual input-channel sensitivity of TS4 AF/BA + fixed-area residual kriging."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from importance_ts4 import training_medians
from ts4_residual_kriging import BLOCK, FIXED, archived_probability, fixed_area_mask, krige, load_windows

CNN = ('distance_km', 'recent_distance_km', 'day_I4', 'delta_I4', 'delta_I4_valid',
       'edge_delta_I4', 'edge_delta_I4_valid', 'wind_speed', 'outward_wind', 'slope',
       'uphill_alignment', 'rise_from_edge', 'frp_log', 'frp_distance', 'edge_frp_log',
       'edge_frp_distance', 'has_hotspot', 'has_edge', 'NDVI', 'EVI2', 'new_record', 'AF_map', 'BA_map')
VIT = ('day_I4', 'day_I5', 'day_I4_minus_I5', 'I4_minus_local_mean', 'd_NDVI',
       'd_NBR1', 'd_NIR', 'd_NBR2', 'd_MIRBI', 'hotspot_negative_distance',
       'hotspot_density_2km', 'night_I4', 'night_I5', 'day_valid', 'night_valid')
ARMS = [('archive','full'),('cnn','full'),('vit','full')] + [
    (stage, name) for stage, names in [('cnn', CNN), ('vit', VIT)] for name in names]


@torch.inference_mode()
def probabilities(cnn, vit, x, images, past, medians, archived, joint=None):
    def head(local):
        p = cnn(local[None])[0].sigmoid().cpu().numpy()
        p[past] = 0.
        return p
    def via_vit(inputs, local):
        local = local.clone()
        local[-2:] = torch.stack([vit(inputs[j:j+1],j)[0,-1].sigmoid() for j in (0,1)])
        return head(local)
    if joint is not None:
        maps = [archived, via_vit(images, x)]
        for group in joint.values():
            changed, local = images.clone(), x.clone()
            for stage, name in group:
                if stage == 'vit':
                    changed[:,:,VIT.index(name)] = 0
                else:
                    j = CNN.index(name)
                    channels = [j+21*t for t in range(4)] if j<21 else [84+j-21]
                    local[channels] = medians[channels,None,None]
            maps.append(via_vit(changed, local))
        stack = np.stack(maps,axis=-1)
        if not np.isfinite(stack).all():
            raise ValueError('Nonfinite probabilities')
        return stack
    maps = [archived, head(x), via_vit(images, x)]
    for j in range(len(CNN)):
        channels = [j+21*t for t in range(4)] if j<21 else [84+j-21]
        local = x.clone()
        local[channels] = medians[channels,None,None]
        maps.append(head(local))
    for j in range(len(VIT)):
        changed = images.clone()
        changed[:,:,j] = 0
        maps.append(via_vit(changed, x))
    stack = np.stack(maps,axis=-1)
    if not np.isfinite(stack).all():
        raise ValueError('Nonfinite probabilities')
    return stack


def residual_support(xy, block, eligible, y, probabilities):
    if not eligible.any():
        return None
    _, inv, n = np.unique(block[eligible], return_inverse=True, return_counts=True)
    def average(x):
        return np.bincount(inv, weights=x) / n
    centers = np.column_stack([average(v) for v in xy[eligible].T])
    error = y[eligible,None].astype(float) - probabilities[eligible]
    values = np.column_stack([average(v) for v in error.T])
    return centers, values, n


def ranking(f):
    out = []
    for cohort, g in [('all',f),('growth',f[f.tp+f.fn>0])]:
        for (stage, name), s in g.groupby(['stage','variable']):
            tp,fp,fn = s[['tp','fp','fn']].sum()
            out.append(dict(cohort=cohort,stage=stage,variable=name,events=s.event.nunique(),windows=len(s),
                            macro=s.groupby('event').iou.mean().mean(),pooled=tp/(tp+fp+fn),
                            tp=tp,fp=fp,fn=fn))
    stats = pd.DataFrame(out)
    controls = stats[stats.variable.eq('full')].set_index(['cohort','stage'])
    table = stats[~stats.variable.eq('full')].copy()
    for metric in ('macro','pooled','fp','fn'):
        base = table.set_index(['cohort','stage']).index.map(controls[metric])
        diff = table[metric]-base
        if metric in ('macro','pooled'):
            table['drop_'+metric+'_pp'] = -100*diff
        else:
            table['delta_'+metric] = diff
    table['rank'] = table.groupby('cohort').drop_macro_pp.rank(method='min',ascending=False).astype(int)
    return stats, table.sort_values(['cohort','rank','stage','variable'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior_equal_area_run',type=Path)
    parser.add_argument('--joint-negative', type=Path, metavar='RANKING_CSV',
                        help='Jointly mask inputs with negative all-date drops in the official ranking')
    args = parser.parse_args()
    prior = args.prior_equal_area_run
    joint = None
    arms = ARMS
    if args.joint_negative:
        if not args.joint_negative.parent.parent.samefile(prior):
            raise ValueError('Use the ranking from this fixed-area experiment')
        all_rows = pd.read_csv(args.joint_negative).query("cohort=='all'")
        pair = ['stage','variable']
        if (len(all_rows)!=38 or set(all_rows[pair].itertuples(index=False,name=None))!=set(ARMS[3:])
                or not (all_rows.events.eq(24) & all_rows.windows.eq(730)).all()):
            raise ValueError('Expected 38 official input-channel comparisons')
        # Use the published four-decimal drops; displayed negative zero is a tie.
        neg = all_rows[all_rows.drop_macro_pp.round(4)<0]
        both = neg[neg.drop_pooled_pp.round(4)<0]
        joint = {name:list(frame[pair].itertuples(index=False,name=None))
                 for name,frame in [('negative_macro',neg),('negative_both',both)]}
        if (len(neg),len(both))!=(15,6):
            raise ValueError('Ranking differs from the reported 15 and 6 channel sets')
        arms = [('archive','full'),('joint','full')]+[('joint',name) for name in joint]
    ref = prior.parent
    cfg = json.loads((ref/'sources.json').read_text())
    clean, prep = Path(cfg['clean']), Path(cfg['prep'])
    for file,key in [(clean/'split.csv','split_sha256'),(clean/'best.pt','vit_sha256'),
                     (prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Parent changed: {file}')
    windows = load_windows(ref,prep,clean)
    expected = pd.read_csv(prior/'test_dates.csv',dtype={'event':str}).query('strength == @FIXED')
    expected = expected.set_index(['event','date'], verify_integrity=True)
    if len(expected)!=730:
        raise ValueError('Expected all 730 previous official dates')
    snap = Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0] = [str(ref),str(snap),str(snap/'shared'),str(prep/'code')]
    from spread_afba import Forecasts, SpreadCNN
    from clean_ts4 import dataset
    from window_run import NightViT
    def local(rows):
        return Forecasts(rows,prep/'cache',ref/'inputs',True)
    head, vit = SpreadCNN().cuda().eval(), NightViT(ts=4).cuda().eval()
    head.load_state_dict(torch.load(ref/'boundary_afba/best.pt',map_location='cpu',weights_only=True)['model'])
    vit.load_state_dict(torch.load(clean/'best.pt',map_location='cpu',weights_only=True)['model'])
    prefix = 'joint-negative-' if joint else 'individual-importance-'
    out = Path(tempfile.mkdtemp(prefix=prefix,dir=prior))
    print('GPU:',torch.cuda.get_device_name(0),'| Output:',out,flush=True)
    medians = torch.from_numpy(training_medians(local(windows['train']))).cuda()
    if joint:
        (out/'masked_inputs.json').write_text(json.dumps(joint,indent=2))
    for split in (['test','val'] if joint else ['test']):
        dest = out/split if joint else out
        dest.mkdir(exist_ok=True)
        imgs = dataset(clean/'cache',['test_ba' if split=='test' else 'val'])
        lookup = {(e,slots[-1].date):i for i,(e,_,slots) in enumerate(imgs.windows)}
        data = local(windows[split].sort_values(['event','target_date']))
        print(split,flush=True)
        f = score_windows(ref, prep, split, data, imgs, lookup, head, vit, medians, arms, joint, expected)
        if split=='val':
            keys = windows['val_common'].set_index(['event','target_date']).index
            f = f[f.set_index(['event','date']).index.isin(keys)]
        write_tables(f, dest, joint)
    print('Results:',out,flush=True)


def score_windows(ref, prep, split, data, imgs, lookup, head, vit, medians, arms, joint, expected):
    records = []
    previous_event = None
    for i,r in enumerate(data.rows,1):
        if r.event!=previous_event:
            previous, previous_date = None,None
            xy = np.load(prep/'cache'/r.event/'xy.npy')
            rr,cc = np.indices(xy.shape[:2])
            blocks = rr//BLOCK*(256//BLOCK)+cc//BLOCK
            previous_event = r.event
        x,past,owner = data.inputs(r)
        eligible = owner.numpy()>=0
        if (eligible & past.numpy()).any():
            raise ValueError('Boundary overlaps burned mask')
        images = imgs[lookup[r.event,r.last_input]][0]
        probs = probabilities(head,vit,x.cuda(),images.cuda(),past.numpy(),medians,archived_probability(ref,split,r),joint)
        # Same covariance geometry for all arms. RHS contains each arm's own past residuals.
        field = None
        if previous_date==r.last_input and previous is not None and eligible.any():
            field = krige(previous,xy[eligible])
        masks = []
        for j in range(len(arms)):
            p = probs[:,:,j]
            mask = p>=.5
            if field is not None:
                mask = fixed_area_mask(mask,eligible,p[eligible]+FIXED*field[:,j])
            masks.append(mask)
        truth = data.truth(r,past).numpy()
        for (stage,name),mask in zip(arms,masks):
            tp = int((mask&truth).sum())
            fp,fn = int(mask.sum())-tp,int(truth.sum())-tp
            if split=='test' and stage=='archive' and (tp,fp,fn)!=tuple(expected.loc[(r.event,r.target_date),['tp','fp','fn']]):
                raise ValueError(f'Official fixed-area counts differ at {r.event}/{r.target_date}')
            records.append(dict(event=r.event,date=r.target_date,stage=stage,variable=name,tp=tp,fp=fp,fn=fn,
                                iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
        previous = residual_support(xy,blocks,eligible,truth,probs)
        previous_date = r.target_date
        if i%25==0:
            print(f'{i}/{len(data.rows)} windows',flush=True)
    return pd.DataFrame(records)


def write_tables(f, out, joint):
    stats, table = ranking(f)
    f.to_csv(out/'dates.csv',index=False)
    stats.to_csv(out/'scores.csv',index=False)
    if joint:
        base = stats.query("stage=='joint' and variable=='full'").set_index('cohort')
        for col in ('macro','pooled','fp','fn'):
            diff = stats[col]-stats.cohort.map(base[col])
            if col in ('macro','pooled'):
                stats['delta_'+col+'_pp'] = 100*diff
            else:
                stats['delta_'+col] = diff
        stats.to_csv(out/'comparison.csv',index=False)
        stats['사건별 평균 IoU (pooled IoU)'] = [f'{m:.2%} ({p:.2%})' for m,p in zip(stats.macro,stats.pooled)]
        print(stats[['cohort','stage','variable','events','windows','사건별 평균 IoU (pooled IoU)',
                     'fp','fn','delta_macro_pp','delta_pooled_pp','delta_fp','delta_fn']].round(4).to_string(index=False))
        return
    table.to_csv(out/'ranking.csv',index=False)
    for t in [stats[stats.variable.eq('full')].copy(),table]:
        t['사건별 평균 IoU (pooled IoU)'] = [f'{m:.2%} ({p:.2%})' for m,p in zip(t.macro,t.pooled)]
        cols = ['cohort','stage','variable','사건별 평균 IoU (pooled IoU)']
        if 'rank' in t:
            cols = ['rank']+cols+['drop_macro_pp','drop_pooled_pp','delta_fp','delta_fn']
        print(t[cols].round(4).to_string(index=False))
    print('Ranks use drops from the unmodified replay for each stage. Results:',out,flush=True)


if __name__=='__main__':
    main()
