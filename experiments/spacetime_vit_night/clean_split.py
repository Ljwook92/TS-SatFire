"""Freeze incident components and refit normalization using retained training scenes."""
from itertools import combinations
import json

import numpy as np
import pandas as pd


def footprint(cache, event):
    grid = json.loads((cache/event/'grid.json').read_text())
    a,b,c,d,e,f = grid['affine']
    corners = [(a*x+b*y+c, d*x+e*y+f) for x in (0,256) for y in (0,256)]
    x,y = zip(*corners)
    bounds = (min(x), min(y), max(x), max(y))
    if not grid['crs'] or not np.isfinite(bounds).all() or a*e == b*d:
        raise ValueError(f'Invalid georeferencing for {event}')
    return grid['crs'], bounds


def partition(table, grids, aliases):
    if table.duplicated(['event','date']).any() or table.groupby('event').role.nunique().max() != 1:
        raise ValueError('Ambiguous event dates or roles')
    roles = table.groupby('event').role.first().to_dict()
    dates = table.groupby('event').date.agg(set).to_dict()
    parents = {e:e for e in roles}
    edges = []

    def root(x):
        while parents[x] != x:
            x = parents[x]
        return x

    def connect(a,b,why):
        common = len(dates[a] & dates[b])
        edges.append((a,b,why,common))
        left,right = sorted((root(a),root(b)))
        parents[right] = left

    for row in aliases.itertuples():
        connect(row.test_event,row.development_event,'documented incident alias')
    # Group touching/overlapping crops even on different dates of the same fire season.
    # The additional 90-day rule covers incidents spanning New Year.
    spans = {e:(pd.Timestamp(min(ds)), pd.Timestamp(max(ds))) for e,ds in dates.items()}
    crss = {crs for crs,_ in grids.values()}
    if len(crss) == 1:
        bounds = {e:g[1] for e,g in grids.items()}
    else:
        from rasterio.warp import transform_bounds
        bounds = {e:transform_bounds(crs,'EPSG:4326',*box,densify_pts=41)
                  for e,(crs,box) in grids.items()}
    for a,b in combinations(roles,2):
        a0,a1 = spans[a]
        b0,b1 = spans[b]
        if a1.year < b0.year or b1.year < a0.year:
            if (max(a0,b0)-min(a1,b1)).days > 90:
                continue
        ax,ay,ax2,ay2 = bounds[a]
        bx,by,bx2,by2 = bounds[b]
        if min(ax2,bx2) >= max(ax,bx) and min(ay2,by2) >= max(ay,by):
            connect(a,b,'seasonal crop intersection')
    groups = pd.DataFrame([(e,r,root(e)) for e,r in roles.items()],
                          columns=['event','original','component'])
    groups['role'] = groups.original
    for _,g in groups.groupby('component'):
        test = g.original.str.startswith('test_')
        if test.any():
            groups.loc[g.index[~test],'role'] = 'excluded'
        elif g.original.eq('val').any():
            groups.loc[g.index[g.original.eq('train')],'role'] = 'excluded'
    retained = groups[groups.role != 'excluded'].copy()
    retained['partition'] = retained.role.replace({'test_af':'test','test_ba':'test'})
    if retained.groupby('component').partition.nunique().max() != 1:
        raise RuntimeError('Mixed component after filtering')
    if set(retained.partition) != {'train','val','test'}:
        raise ValueError('A required partition is empty')
    return groups, pd.DataFrame(edges,columns=['event_a','event_b','reason','common_dates'])


def prepare(parent, out, table):
    cache = parent/'cache'
    if any(r.file != f'{r.event}/{r.date}.npz' for r in table.itertuples()):
        raise ValueError('Manifest event or date disagrees with its feature file')
    grids = {e:footprint(cache,e) for e in table.event.unique()}
    aliases = pd.read_csv(parent/'code/assets/overlap.csv', dtype=str)
    groups, edges = partition(table, grids, aliases)
    groups.to_csv(out/'split.csv',index=False)
    edges.to_csv(out/'overlap_edges.csv',index=False)
    print(groups.groupby(['original','role']).size().to_string(),flush=True)
    view = out/'cache'
    view.mkdir(exist_ok=True)
    filtered = table.drop(columns='role').merge(groups[['event','role']],on='event',validate='many_to_one')
    filtered = filtered[filtered.role != 'excluded'].copy()
    for e in filtered.event.unique():
        path = view/e
        if not path.exists():
            path.symlink_to((cache/e).resolve(),target_is_directory=True)
    # Per-event feature maps do not share fitted parameters. Replace the old normalization.
    moments = np.zeros((2,3,13), dtype='f8')
    for row in filtered[filtered.role == 'train'].itertuples():
        with np.load(view/row.file) as z:
            for j,task in enumerate(('AF','BA')):
                x = z[task][:,::8,::8].astype('f8')
                x[~np.isfinite(x)] = np.nan
                moments[j,0] += np.isfinite(x).sum((1,2))
                moments[j,1] += np.nansum(x,(1,2))
                moments[j,2] += np.nansum(x*x,(1,2))
    if (moments[:,0] == 0).any():
        raise ValueError('A training channel has no finite observations')
    mean = moments[:,1]/moments[:,0]
    sd = np.sqrt(np.maximum(moments[:,2]/moments[:,0]-mean**2,1.e-8))
    np.savez(view/'norm.npz', mu=mean.astype('f4'), sd=sd.astype('f4'))
    filtered.to_csv(view/'manifest.tmp',index=False)
    (view/'manifest.tmp').replace(view/'manifest.csv')
