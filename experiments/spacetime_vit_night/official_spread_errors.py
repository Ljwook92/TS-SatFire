"""Read-only diagnostics for the published TS4 boundary_afba run on 730 windows."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label


def scores(tp, fp, fn):
    union = tp + fp + fn
    return tp / union if union else 1.


def overlap_score(overlap, predicted, actual):
    return scores(overlap, predicted - overlap, actual - overlap)


def agreement_bound(bins, y, pred):
    true_counts = np.bincount(bins[y])
    pred_counts = np.bincount(bins[pred], minlength=len(true_counts))
    return np.minimum(true_counts, pred_counts[:len(true_counts)]).sum()


def bearing(angles):
    v = np.exp(1j * angles).mean()
    return np.rad2deg(np.angle(v)) % 360, abs(v)


def diagnose(past, y, pred, xy):
    if (past & (y | pred)).any():
        raise ValueError('Old burn overlaps truth or frozen prediction')
    p, a, tp = int(pred.sum()), int(y.sum()), int((y & pred).sum())
    fp, fn = p-tp, a-tp
    mass = min(p, a)
    ceiling = overlap_score(mass, p, a)
    row = dict(actual=a, predicted=p, tp=tp, fp=fp, fn=fn, iou=scores(tp, fp, fn),
               area_ceiling=ceiling, area_loss=1-ceiling, location_loss=ceiling-scores(tp, fp, fn),
               true_bearing=np.nan, pred_bearing=np.nan, angle_error=np.nan, direction_status='no_pair',
               front_loss=np.nan, sector_loss=np.nan, within_sector_loss=np.nan)
    if min(p,a)==0 or not past.any():
        if min(p,a)>0:
            row['direction_status']='no_prior_fire'
        return row
    sampling = (np.linalg.norm(xy[1,0]-xy[0,0]), np.linalg.norm(xy[0,1]-xy[0,0]))
    _, (rr,cc) = distance_transform_edt(~past, sampling=sampling, return_indices=True)
    components, _ = label(past, structure=np.ones((3,3)))
    origin = components[rr,cc]
    east, north = np.moveaxis(xy-xy[rr,cc], -1, 0)
    angle = np.arctan2(east, north)
    sector = np.floor((np.rad2deg(angle)+22.5)%360 / 45).astype(int)
    front = overlap_score(agreement_bound(origin, y, pred), p, a)
    side = overlap_score(agreement_bound(8*origin+sector, y, pred), p, a)
    row.update(front_loss=ceiling-front, sector_loss=front-side, within_sector_loss=side-row['iou'])
    # Angle only for a shared main prior component with coherent vectors on both maps.
    primary = np.bincount(origin[y]).argmax()
    yy, pp = y & (origin==primary), pred & (origin==primary)
    if yy.sum()<=a/2 or pp.sum()<=p/2:
        row['direction_status']='no_shared_majority_front'
    elif min(yy.sum(),pp.sum())<5:
        row['direction_status']='few_pixels'
    else:
        t, rt = bearing(angle[yy])
        b, rb = bearing(angle[pp])
        row.update(true_bearing=t,pred_bearing=b)
        if min(rt,rb)<0.5:
            row['direction_status']='dispersed'
        else:
            row.update(direction_status='comparable',angle_error=abs((t-b+180)%360-180))
    return row


def read_maps(run, cache, r):
    folder = cache/r.event
    with np.load(folder/f'{r.target_index:03d}.npz') as target:
        if str(target['date'])!=r.target_date:
            raise ValueError('Wrong target date')
        y = np.unpackbits(target['new']).reshape(256,256).astype(bool)
    with np.load(folder/f'{r.target_index-1:03d}.npz') as old:
        if str(old['date'])!=r.last_input:
            raise ValueError('Wrong previous date')
        past = np.unpackbits(old['past']).reshape(256,256).astype(bool)
    path = run/'boundary_afba/maps/test'/r.event/(r.target_date+'.npz')
    with np.load(path) as saved:
        if (str(saved['target']),str(saved['issued']))!=(r.target_date,r.last_input):
            raise ValueError('Wrong archived map')
        pred = np.unpackbits(saved['prediction'], axis=-1).astype(bool)
    if pred.shape!=y.shape or y.sum()!=r.nan_zero_positives:
        raise ValueError('Wrong shape or target pixel count')
    return past,y,pred


def report(g):
    tp,fp,fn = g[['tp','fp','fn']].sum()
    event = g.groupby('event')
    return dict(events=g.event.nunique(), windows=len(g), macro=event.iou.mean().mean(),
                pooled=scores(tp,fp,fn), fp=fp, fn=fn, tp=tp,
                macro_area_loss=event.area_loss.mean().mean(),
                macro_location_loss=event.location_loss.mean().mean())


def maps(run, cache, windows, df, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    active = df[df.actual.gt(0)]
    choices = [('Good overlap',active[active.tp.gt(0)],'iou'),
               ('Overprediction',active[active.fp.gt(active.fn)],'area_loss'),
               ('Underprediction',active[active.fn.gt(active.fp)],'area_loss'),
               ('Position mismatch',active,'location_loss'),
               ('Opposing bearings',active[active.angle_error.ge(135)],'angle_error')]
    colors=['#ffffff','#b6bcc2','#00856b','#db6b12','#315fb1']
    selected=[]
    for name,g,metric in choices:
        if g.empty:
            continue
        # Break ties by total new/error pixels for legible examples.
        row=g.assign(error=g.fp+g.fn).sort_values([metric,'actual','error','event','date'],
                                     ascending=[False,False,False,True,True]).iloc[0]
        r=windows[(row.event,row.date)]
        past,y,p=read_maps(run,cache,r)
        img=np.zeros(y.shape,dtype='u1')
        img[past]=1
        img[p & y]=2
        img[p & ~y]=3
        img[y & ~p]=4
        fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
        ax.imshow(img,cmap=ListedColormap(colors),vmin=0,vmax=4,interpolation='nearest')
        rr,cc=np.where(past|y|p)
        ax.set(xlim=(max(-.5,cc.min()-5),min(255.5,cc.max()+5)),
               ylim=(min(255.5,rr.max()+5),max(-.5,rr.min()-5)),xlabel='Crop column',ylabel='Crop row',
               title=f'{name}  |  {row.date}\n{row.event}\nIoU {row.iou:.1%}   TP {row.tp}   FP {row.fp}   FN {row.fn}')
        ax.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors[1:],['Prior burn','Hit','False alarm','Miss'])],
                  loc='upper center',bbox_to_anchor=(.5,-.10),ncol=4,fontsize=9)
        fname=name.lower().replace(' ','_')+'.png'
        fig.savefig(out/fname,dpi=160)
        plt.close(fig)
        selected.append(dict(example=name,event=row.event,date=row.date,file=fname))
    pd.DataFrame(selected).to_csv(out/'examples.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run=parser.parse_args().run
    prep=Path(json.loads((run/'sources.json').read_text())['prep'])
    w=pd.read_csv(run/'test_windows.csv',dtype={'event':str})
    key=['event','target_date']
    official=pd.read_csv(prep/'code/assets/windows.csv.gz',dtype={'event':str})
    official=official[official.ts.eq(4)&official.split.eq('test')&official.calendar_consecutive]
    cols=key+['target_index','last_input','nan_zero_positives']
    pd.testing.assert_frame_equal(w[cols].sort_values(key).reset_index(drop=True),
                                  official[cols].sort_values(key).reset_index(drop=True))
    saved=pd.read_csv(run/'test_frames.csv',dtype={'event':str}).query("arm=='boundary_afba'")
    reference=saved.set_index(['event','date'],verify_integrity=True)
    if len(w)!=730 or w.event.nunique()!=24 or len(reference)!=730 or w.duplicated(key).any():
        raise ValueError('Expected official TS4 cohort')
    records=[]
    windows={}
    for e,g in w.groupby('event'):
        xy=np.load(prep/'cache'/e/'xy.npy')
        for r in g.itertuples(index=False):
            masks=read_maps(run,prep/'cache',r)
            row=diagnose(*masks,xy)
            idx=(e,r.target_date)
            if tuple(row[k] for k in ('tp','fp','fn'))!=tuple(reference.loc[idx,['tp','fp','fn']]):
                raise ValueError(f'Archived counts differ: {idx}')
            records.append(dict(event=e,date=r.target_date,**row))
            windows[idx]=r
    df=pd.DataFrame(records)
    if tuple(df[['tp','fp','fn']].sum())!=(21438,37776,24733):
        raise ValueError('Expected the frozen 39.57% run')
    out=Path(tempfile.mkdtemp(prefix='official-ts4-errors-',dir=run))
    active=df[df.actual.gt(0)]
    empty=df[df.actual.eq(0)]
    cohorts={'all':df,'growth':active,'no_growth':empty,'growth_iou_ge_50':active[active.iou.ge(.5)],
             'growth_iou_lt_50':active[active.iou.lt(.5)]}
    summary=pd.DataFrame({k:report(g) for k,g in cohorts.items() if len(g)}).T
    events=pd.DataFrame([dict(event=e,cohort=k,**report(g)) for k in ['all','growth','no_growth']
                         for e,g in cohorts[k].groupby('event')])
    # A target of 0.5 on one day is feasible only if min(P,A)/max(P,A) >= 0.5.
    # These categories explain daily overlap; the benchmark target is the event macro.
    df['pattern']=np.select([
        df.actual.eq(0)&df.predicted.eq(0), df.actual.eq(0), df.iou.ge(.5),
        df.predicted.eq(0), df.predicted.gt(2*df.actual), df.actual.gt(2*df.predicted)],
        ['correct_empty','alarm_without_growth','daily_iou_ge_50','missed_all_empty_prediction',
         'over_area_ceiling_lt_50','under_area_ceiling_lt_50'],default='area_permits_50_but_position_misses')
    pattern=df.groupby('pattern').agg(days=('date','size'),tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum'))
    print(pattern.to_string())
    pattern.to_csv(out/'patterns.csv')
    df.to_csv(out/'dates.csv',index=False)
    events.to_csv(out/'events.csv',index=False)
    summary.to_csv(out/'summary.csv',index_label='cohort')
    print(summary.round(4).to_string())
    upper_empty = df.assign(perfect_empty=df.iou.where(df.actual.gt(0),1)).groupby('event').perfect_empty.mean().mean()
    print(f'Event macro if all no-growth days became perfect and growth maps stayed fixed: {upper_empty:.2%}')
    print('No-growth days with false alarms:',empty.fp.gt(0).sum(),'/',len(empty))
    print('Growth days with empty prediction:',active.predicted.eq(0).sum(),'/',len(active))
    print('Days with interpretable directions:',active.direction_status.value_counts().to_dict())
    angles=active.angle_error.dropna()
    print('Opposite (>=135 degrees):',angles.ge(135).sum(),'/',len(angles))
    print('Growth-day patterns by daily IoU (medians; angle only on comparable days)')
    bins=np.where(active.iou.ge(.5),'IoU >= 50%','IoU < 50%')
    stats=active.assign(area_ratio=active.predicted/active.actual).groupby(bins)[
        ['area_ratio','area_loss','location_loss','front_loss','sector_loss','within_sector_loss','angle_error']].median()
    print(stats.round(3).to_string())
    stats.to_csv(out/'growth_groups.csv',index_label='group')
    print('Largest contributions to the gap below perfect event macro (percentage points)')
    ranking=events[events.cohort.eq('all')].assign(gap_pp=lambda g:100*(1-g.macro)/24)
    print(ranking.nlargest(5,'gap_pp')[['event','windows','macro','fp','fn','gap_pp']].to_string(index=False))
    maps(run,prep/'cache',windows,df,out)
    print('Results:',out)


if __name__=='__main__':
    main()
