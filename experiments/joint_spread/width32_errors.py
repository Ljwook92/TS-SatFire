"""Paired, inference-only diagnostics for the TS4 width32 official forecast."""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['event', 'date']
COUNTS = ['tp', 'fp', 'fn']


def paired_days(frames):
    arms = {}
    for arm in ('CNN_AFBA', 'width32', 'width32_at_CNN_area'):
        g = frames.loc[frames.arm.eq(arm)].set_index(KEY, verify_integrity=True).sort_index()[COUNTS]
        if len(g) != 730 or g.index.get_level_values('event').nunique() != 24:
            raise ValueError(f'Expected 24 fires and 730 dates in {arm}')
        if g.isna().any().any() or (g < 0).any().any() or not (g == g.astype('int64')).all().all():
            raise ValueError(f'Invalid confusion counts for {arm}')
        arms[arm] = g.astype('int64')
    cnn, wide, matched = arms.values()
    truth = cnn.tp + cnn.fn
    for g in [wide, matched]:
        pd.testing.assert_index_equal(cnn.index, g.index)
        np.testing.assert_array_equal(truth, g.tp + g.fn)
    np.testing.assert_array_equal(cnn.tp + cnn.fp, matched.tp + matched.fp)
    d = cnn.add_prefix('cnn_').join(wide.add_prefix('width32_'))
    d['actual'] = truth
    d['cnn_area'] = cnn.tp + cnn.fp
    d['width32_area'] = wide.tp + wide.fp
    d['width32_shortfall'] = truth - d.width32_area
    d['under'] = d.width32_shortfall > 0
    d['delta_fn'] = wide.fn - cnn.fn
    d['delta_fp'] = wide.fp - cnn.fp
    d['matched_delta_fn'] = matched.fn - cnn.fn
    d['own_minus_matched_fn'] = wide.fn - matched.fn
    d['higher_fn'] = d.delta_fn.clip(lower=0)
    d['lower_fn'] = (-d.delta_fn).clip(lower=0)
    d['large_growth'] = False
    growth = d[d.actual.gt(0)]
    if len(growth) != 551 or growth.index.get_level_values('event').nunique() != 21:
        raise ValueError('Expected 21 growth fires and 551 growth dates')
    # Stable tie-break on sorted fire/date. Top decile by observed area, irrespective of model.
    largest = growth.nlargest(math.ceil(.1 * len(growth)), 'actual').index
    d.loc[largest,'large_growth'] = True
    return d.reset_index()


def totals(d):
    return dict(windows=len(d), fires=d.event.nunique(), actual=int(d.actual.sum()),
                worse_days=int(d.delta_fn.gt(0).sum()), better_days=int(d.delta_fn.lt(0).sum()),
                under_days=int(d.under.sum()), higher_fn=int(d.higher_fn.sum()),
                lower_fn=int(d.lower_fn.sum()), net_fn=int(d.delta_fn.sum()))


def save_tables(d, out):
    ev = d.groupby('event',sort=True).agg(
        dates=('date','size'), growth_days=('actual',lambda v:v.gt(0).sum()),
        under_days=('under','sum'), worse_days=('higher_fn',lambda v:v.gt(0).sum()),
        better_days=('lower_fn',lambda v:v.gt(0).sum()), actual=('actual','sum'),
        width32_area=('width32_area','sum'), cnn_area=('cnn_area','sum'),
        higher_fn=('higher_fn','sum'), lower_fn=('lower_fn','sum'), net_fn=('delta_fn','sum'),
        worst_day_delta=('delta_fn','max')).sort_values('net_fn',ascending=False,kind='stable')
    d.sort_values(['delta_fn','event','date'],ascending=[False,True,True]).to_csv(out/'days.csv',index=False)
    ev.to_csv(out/'fires.csv')
    groups = {'all':d,'growth':d[d.actual.gt(0)],'largest_growth_decile':d[d.large_growth],
              'other_growth':d[d.actual.gt(0) & ~d.large_growth],
              'width32_under':d[d.under], 'width32_equal_or_over':d[~d.under]}
    for k in [1,5,10]:
        groups[f'top_{k}_FN_increase_days'] = d[d.delta_fn.gt(0)].nlargest(k,'delta_fn')
    table=pd.DataFrame({key:totals(rows) for key,rows in groups.items()}).T
    gross = int(d.higher_fn.sum())
    table['pct_of_all_positive_deltas'] = table.higher_fn*100/gross if gross else np.nan
    table.to_csv(out/'concentration.csv',index_label='group')
    print(table.round(1).to_string())
    print(f"Net worse fires: {(ev.net_fn>0).sum()}/24; fires with at least two worse dates: {(ev.worse_days>=2).sum()}/24")
    cols = ['event','date','actual','cnn_area','width32_area','width32_shortfall','cnn_fn','width32_fn','delta_fn']
    for title,rows in [('Largest FN increases',d.nlargest(10,'delta_fn')),
                       ('Largest area shortfalls',d[d.under].nlargest(10,'width32_shortfall'))]:
        print(title, rows[cols].to_string(index=False),sep='\n')
    print(ev[['under_days','worse_days','better_days','higher_fn','lower_fn','net_fn']].to_string())


def selected_days(d, top):
    choices = [('Largest FN increase',d[d.delta_fn.gt(0)],'delta_fn'),
               ('Largest area shortfall',d[d.under],'width32_shortfall')]
    selections = {}
    for reason,rows,col in choices:
        for r in rows.nlargest(top,col).itertuples():
            selections.setdefault((r.event,r.date),[]).append(reason)
    return selections


def plot(path, row, reason, i4, past, truth, cnn, wide):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1,4,figsize=(14.2,4.65))
    series = [(truth,'Recorded new spread'), (cnn,'Boundary CNN + AF/BA'), (wide,'Width32 U-Net')]
    rr,cc = np.where(truth|cnn|wide)
    pad=9
    xlim=(max(-.5,cc.min()-pad-.5),min(255.5,cc.max()+pad+.5))
    ylim=(min(255.5,rr.max()+pad+.5),max(-.5,rr.min()-pad-.5))
    colors={'truth':'#ffca42','pred':'#46ccff','cnn':'#ff7557','wide':'#1dd8ba','both_miss':'#bc94ff'}
    def overlay(ax,mask,color):
        rgba = np.zeros((*mask.shape,4),dtype='f4')
        rgba[mask] = to_rgba(color,.9)
        ax.imshow(rgba,interpolation='nearest')
    for ax in axes:
        ax.imshow(np.ma.masked_invalid(i4),cmap='gray',vmin=290,vmax=360,interpolation='nearest')
        if past.any() and not past.all():
            ax.contour(past.astype(float),levels=[.5],colors='white',linewidths=.45)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    for j,(mask,title) in enumerate(series):
        overlay(axes[j],mask,colors['truth' if j==0 else 'pred'])
        missed=int((truth & ~mask).sum())
        axes[j].set_title(title)
        axes[j].set_xlabel(f'{mask.sum():,} pixels' + (f'   |   FN {missed:,}' if j else ''))
    lost, gained = truth & cnn & ~wide, truth & wide & ~cnn
    overlay(axes[3],lost,colors['cnn'])
    overlay(axes[3],gained,colors['wide'])
    overlay(axes[3],truth & ~cnn & ~wide,colors['both_miss'])
    axes[3].set_title('Where misses changed')
    axes[3].set_xlabel(f'CNN alone hit {lost.sum():,}   |   Width32 alone hit {gained.sum():,}')
    legend=[('truth','Observed growth'),('pred','Predicted growth'),('cnn','CNN alone hit'),
            ('wide','Width32 alone hit'),('both_miss','Both missed')]
    fig.legend(handles=[Patch(color=colors[k],label=v) for k,v in legend],loc='lower center',ncol=5,frameon=False)
    fig.suptitle(f'{row.event}   |   Target {row.target_date}   |   {reason}\n'
                 f'Daytime VIIRS I4 on {row.last_input}   ·   White outline: prior burn   ·   Width32 minus CNN misses: {int(lost.sum())-int(gained.sum()):+,}')
    fig.subplots_adjust(top=.79,bottom=.16,wspace=.07,left=.015,right=.985)
    fig.savefig(path,dpi=170,facecolor='white')
    plt.close(fig)


def maps(run, ref, d, out, top, device):
    import torch
    import joint_widths as joint
    from official_spread_errors import read_maps

    torch.backends.mha.set_fastpath_enabled(False)
    cfg = json.loads((ref/'sources.json').read_text())
    clean=Path(os.getenv('SATFIRE_CLEAN',cfg['clean']))
    spread=Path(os.getenv('SATFIRE_PREP',cfg['prep']))/'cache'
    images=Path(os.getenv('SATFIRE_VIT_CACHE',clean/'cache'))
    spec=json.loads((run/'config.json').read_text())
    for path,sha in [(ref/'test_windows.csv',spec['manifests']['test']), (images/'norm.npz',spec['norm_sha256']),
                     (clean/'best.pt',spec['source']['vit_sha256'])]:
        if joint.digest(path)!=sha: raise ValueError(f'Inputs differ from training run: {path}')
    ck=torch.load(run/'width32/best.pt',map_location='cpu',weights_only=True)
    model=joint.JointModel(clean/'best.pt',32)
    model.load_state_dict(ck['model'])
    model.to(device).eval()
    print('Selected width32 checkpoint',ck['epoch'],'threshold',ck['threshold'])
    windows=pd.read_csv(ref/'test_windows.csv',dtype={'event':str})
    ds=joint.Samples(windows,images,spread,device)
    lookup={(r.event,r.target_date):r for r in ds.rows}
    paired=d.set_index(KEY,verify_integrity=True)
    if set(lookup)!=set(paired.index): raise ValueError('Official dates differ')
    examples=[]
    for key,reasons in selected_days(d,top).items():
        r=lookup[key]
        past,truth,cnn=read_maps(ref,spread,r)
        x,local,prior,_,y,_=ds.read(r,False)
        np.testing.assert_array_equal(prior.numpy(),past)
        np.testing.assert_array_equal(y.numpy(),truth)
        with torch.inference_mode():
            prob=model(x,local)[0][0].sigmoid().cpu().numpy()
        if not np.isfinite(prob).all(): raise ValueError(f'Nonfinite width32 score for {key}')
        wide=(prob>=ck['threshold']) & ~past
        for arm,mask in [('cnn',cnn),('width32',wide)]:
            measured=joint.counts(mask,truth)
            stored=tuple(paired.loc[key,[arm+'_'+c for c in COUNTS]])
            if measured!=stored: raise ValueError(f'{key} {arm}: replay {measured}, archive {stored}. See days.csv for official counts.')
        with np.load(images/r.event/f'{r.last_input}.npz') as raster:
            i4=raster['AF'][0].astype('f4')
        name=f'{r.event}_{r.target_date}.png'
        plot(out/name,r,' / '.join(reasons),i4,past,truth,cnn,wide)
        examples.append(dict(event=r.event,date=r.target_date,file=name,selected=' / '.join(reasons),
                             cnn_only_hits=int((truth & cnn & ~wide).sum()),
                             width32_only_hits=int((truth & ~cnn & wide).sum())))
    pd.DataFrame(examples).to_csv(out/'map_index.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--ref',type=Path)
    p.add_argument('--tables-only',action='store_true')
    p.add_argument('--top',type=int,default=3)
    p.add_argument('--device',default='cuda',choices=['cuda','mps','cpu'])
    args=p.parse_args()
    if args.top<1: p.error('--top must be positive')
    out=Path(tempfile.mkdtemp(prefix='width32-errors-',dir=args.run))
    print('Results:',out,flush=True)
    d=paired_days(pd.read_csv(args.run/'test_frames.csv',dtype={'event':str}))
    save_tables(d,out)
    if not args.tables_only:
        maps(args.run,args.ref or args.run.parent,d,out,args.top,args.device)
    import shutil
    bundle=shutil.make_archive(str(out),'zip',root_dir=out)
    print('Download:',bundle,flush=True)


if __name__=='__main__':
    main()
