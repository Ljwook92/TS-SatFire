"""Within-event/day contrasts for correctly added and missed observed BA boundary growth."""
import argparse
from pathlib import Path
import sys
import tempfile
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

from ba_growth import bordering, iter_pairs
from last_day import audit_split, target_dates

FEATURES = {
    'day_dI4_K': 'Day I4 change (K)',
    'night_dI4_K': 'Night I4 change (K)',
    'distAF_km': 'Prior-day hotspot distance (km)',
    'density_km2': 'Prior-day hotspots per square km',
    'dNDVI': 'First observation NDVI minus current NDVI',
}
STATE = ['BA_min_distAF_km', 'BA_max_density_km2', 'BA_max_dNDVI']


def predictors(cache, files):
    with np.load(cache/files[0]) as data:
        before = data['AF'][[0,11]].astype('f4')
    with np.load(cache/files[1]) as data:
        today = data['AF'].astype('f4')
        peak = data['BA'][[9,10,4]].astype('f4')
    return dict(zip([*FEATURES, *STATE], [
        today[0]-before[0], today[11]-before[1], -today[9], today[10], today[4],
        -peak[0], peak[1], peak[2],
    ]))


def collect(parent, net, targets, previous, device):
    groups, scenes = [], {}
    cache = parent/'cache'
    for event, day, old, today, window in iter_pairs(cache, net, targets, device):
        before, old_truth, old_known = old
        pred, truth, known = today
        prior = old_truth & old_known
        ring = bordering(prior) & known & old_known
        new = truth & ring
        added = pred & ~before
        hit, miss, alarm = new & added, new & ~added, ring & ~truth & added
        tallies = (int(hit.sum()), int(alarm.sum()), int(miss.sum()), int(ring.sum()))
        expected = previous.loc[(event, day), ['tp','fp','fn','known']]
        if tallies != tuple(expected):
            raise ValueError(f'Boundary confusion counts differ on {event} {day}: {tallies} vs {tuple(expected)}')
        if not new.any():
            continue
        files = tuple(w.file for w in window)
        features = predictors(cache, files)
        row, col = np.where(new)
        group = pd.DataFrame(dict(event=event, date=day, row=row, col=col,
                                  group=np.where(hit[new], 'hit', 'miss'),
                                  previous_prediction=before[new], current_prediction=pred[new]))
        for name, image in features.items():
            group[name] = image[new]
        groups.append(group)
        if hit.any() and miss.any():
            masks = np.stack([prior, old_known, truth & known, known, pred, before, ring, hit, miss, alarm])
            scenes[event,day] = files, np.packbits(masks, axis=-1)
    return pd.concat(groups, ignore_index=True), scenes


def contrast(pixels):
    daily = []
    for (event, day), frame in pixels.groupby(['event','date']):
        for feature in [*FEATURES, *STATE]:
            v = frame.loc[np.isfinite(frame[feature]), ['group',feature]]
            hit = v.loc[v.group=='hit',feature]
            miss = v.loc[v.group=='miss',feature]
            nh, nm = len(hit), len(miss)
            # Rank-biserial difference with half credit for ties. Positive means higher in hits.
            effect = np.nan
            if nh and nm:
                ranks = v[feature].rank()
                u = ranks[v.group=='hit'].sum() - nh*(nh+1)/2
                effect = 2*u/(nh*nm)-1
            daily.append(dict(event=event, date=day, feature=feature, n_hit=nh, n_miss=nm,
                              hit_median=hit.median(), miss_median=miss.median(),
                              difference=hit.median()-miss.median(), rank_effect=effect))
    days = pd.DataFrame(daily)
    paired = days.dropna(subset=['difference'])
    stats = []
    for feature in [*FEATURES, *STATE]:
        g = paired.loc[paired.feature==feature]
        all_days = days.loc[days.feature==feature]
        stats.append(dict(feature=feature, valid_hits=all_days.n_hit.sum(), valid_misses=all_days.n_miss.sum(),
                          paired_events=g.event.nunique(), paired_dates=len(g),
                          paired_hits=g.n_hit.sum(), paired_misses=g.n_miss.sum(),
                          median_hit_day=g.hit_median.median(), median_miss_day=g.miss_median.median(),
                          median_paired_difference=g.difference.median(),
                          difference_q25=g.difference.quantile(.25), difference_q75=g.difference.quantile(.75),
                          median_event_difference=g.groupby('event').difference.median().median(),
                          higher_days=(g.difference>0).sum(), equal_days=(g.difference==0).sum(),
                          lower_days=(g.difference<0).sum()))
    return days, pd.DataFrame(stats)


def select_cases(days):
    # Require actual support on both sides. Rank on a unit-free scale across the five daily variables.
    ranked = days[days.feature.isin(FEATURES) & (days.n_hit>=5) & (days.n_miss>=5)].copy()
    ranked['strength'] = ranked.rank_effect.abs()
    ranked['support'] = np.minimum(ranked.n_hit,ranked.n_miss)
    return (ranked.sort_values(['strength','support','event','date','feature'],
                               ascending=[False,False,True,True,True])
            .drop_duplicates('event').head(3))


def outline(ax, mask, color, style='solid'):
    if mask.any() and not mask.all():
        ax.contour(mask.astype(float), levels=[.5], colors=[color], linewidths=.75, linestyles=style)


def plot_case(out, case, scene, cache):
    files, packed = scene
    prior, old_known, truth, known, pred, before, ring, hit, miss, alarm = np.unpackbits(packed, axis=-1).astype(bool)
    features = predictors(cache, files)
    fig, axes = plt.subplots(2,3,figsize=(17,11),layout='constrained')
    axes = axes.ravel()
    rr, cc = np.where(hit|miss|alarm)
    xl = (max(-.5,cc.min()-5.5), min(255.5,cc.max()+5.5))
    yl = (min(255.5,rr.max()+5.5), max(-.5,rr.min()-5.5))
    ax = axes[0]
    rgb = np.ones((*prior.shape,3))
    for mask, color in [(~(known & old_known),'#e9e2d7'), (prior,'#cccccc'),
                        (alarm,'#dc7900'), (miss,'#bf2571'), (hit,'#008577')]:
        rgb[mask] = matplotlib.colors.to_rgb(color)
    ax.imshow(rgb, interpolation='nearest')
    outline(ax, prior, 'black')
    outline(ax, truth, '#244fa6')
    outline(ax, pred & known, '#965a05', 'dashed')
    ax.set_title('Observed and predicted BA boundaries')
    for ax, (key,label) in zip(axes[1:], FEATURES.items()):
        a = features[key]
        field = np.where(ring & np.isfinite(a), a, np.nan)
        ax.set_facecolor('#eeeeee')
        diverges = key in ('day_dI4_K','night_dI4_K','dNDVI')
        vals = field[np.isfinite(field)]
        vmin, vmax = None, None
        if len(vals) and diverges:
            vmax = max(float(np.quantile(abs(vals), .98)),1e-6)
            vmin = -vmax
        elif key=='distAF_km':
            vmin, vmax = 0., 50.
        elif key=='density_km2':
            vmin, vmax = 0., max(float(vals.max()) if len(vals) else 0., 1/(4*np.pi))
        im = ax.imshow(field, cmap='coolwarm' if diverges else 'viridis', interpolation='nearest',
                       vmin=vmin, vmax=vmax)
        outline(ax, prior, '#555555')
        for mask, color, marker in [(hit,'#008577','s'),(miss,'#bf2571','o')]:
            y,x = np.where(mask)
            ax.scatter(x,y,s=11, marker=marker,facecolors='none',edgecolors=color,linewidths=.75)
        fig.colorbar(im,ax=ax,shrink=.68)
        ax.set_title(label, fontsize=11)
    for ax in axes:
        ax.set(xlim=xl,ylim=yl,xlabel='Crop column',ylabel='Crop row')
        ax.set_aspect('equal')
    fig.suptitle(f'{case.event}   |   {case.date}   |   hits {hit.sum()}   misses {miss.sum()}   added false alarms {alarm.sum()}\n'
                 f'Selected on {FEATURES[case.feature]}: hit median {case.hit_median:.3g}, miss median {case.miss_median:.3g}',fontsize=14)
    handles = [Patch(color=c, label=n) for c,n in [('#008577','Hit'),('#bf2571','Miss'),('#dc7900','Added false alarm'),
               ('#cccccc','Prior observed BA'),('#e9e2d7','Unpaired coverage')]]
    from matplotlib.lines import Line2D
    handles.extend(Line2D([],[],color=c,ls=ls,label=n) for c,ls,n in [
        ('black','-','Yesterday observed'),('#244fa6','-','Today observed'),('#965a05','--','Today predicted')])
    axes[0].legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,fontsize=7)
    fig.savefig(out/f'map_{case.event}_{case.date}.png',dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, help='Last-day run or completed ba-growth directory')
    growth = p.parse_args().run
    if not (growth/'per_date.csv').is_file():
        results = list(growth.glob('ba-growth-*/per_date.csv'))
        if not results:
            p.error(f'No completed ba-growth evaluation under {growth}')
        growth = max(results, key=lambda f: f.stat().st_mtime_ns).parent
    print('Paired baseline:', growth, flush=True)
    parent = growth.parent.parent.parent
    snap = parent/'lengths_2_4_6/code'
    sys.path[:0] = [str(snap), str(snap/'shared')]
    from window_run import NightViT
    cache = parent/'cache'
    manifest = pd.read_csv(cache/'manifest.csv', dtype={'event':str})
    audit_split(parent, manifest)
    targets = target_dates(manifest).query("task=='BA'")
    previous = pd.read_csv(growth/'per_date.csv',dtype={'event':str}).query(
        "task=='adjacent_new_BA' and model=='update'").set_index(['event','date']).sort_index()
    pd.testing.assert_index_equal(previous.index, targets.set_index(['event','date']).index)
    if len(previous)!=699 or previous.index.get_level_values('event').nunique()!=24 or tuple(previous[['tp','fn']].sum())!=(4907,6364):
        raise ValueError('Expected the 24-fire TS4 night BA evaluation with 4,907 hits and 6,364 misses')
    print('Current GPU:', torch.cuda.get_device_name(0), flush=True)
    ck = torch.load(parent/'best.pt', map_location='cpu', weights_only=True)
    if ck.get('ts',4)!=4 or ck.get('day_only',False):
        raise ValueError('Expected TS4 day+night checkpoint')
    net = NightViT(ts=4).to('cuda').eval()
    net.load_state_dict(ck['model'])
    pixels, scenes = collect(parent, net, targets, previous, 'cuda')
    days, summary = contrast(pixels)
    cases = select_cases(days)
    misses = pixels.loc[pixels.group=='miss']
    print('Misses already predicted burned yesterday:', int(misses.previous_prediction.sum()),
          '| misses without a prior positive prediction:', int((~misses.previous_prediction).sum()))
    out = Path(tempfile.mkdtemp(prefix='boundary-contrast-',dir=growth))
    pixels.to_csv(out/'pixels.csv.gz',index=False)
    days.to_csv(out/'within_day.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    cases.to_csv(out/'selected_cases.csv',index=False)
    for case in cases.itertuples():
        plot_case(out,case,scenes[case.event,case.date],cache)
    archive = out/'boundary_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f != archive:
                z.write(f, f.name)
    print(summary.to_string(index=False,float_format='%.4f'))
    print(cases[['event','date','feature','n_hit','n_miss','hit_median','miss_median','rank_effect']].to_string(index=False))
    print(archive)


if __name__ == '__main__':
    main()
