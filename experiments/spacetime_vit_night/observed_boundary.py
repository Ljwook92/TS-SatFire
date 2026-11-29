"""Observation-date proxy. Never infer product delivery times from archive or file dates."""
import importlib.util

import numpy as np
import pandas as pd


def preparation(code):
    spec = importlib.util.spec_from_file_location('boundary_preparation', code/'prepare.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def thermal(pair):
    # A fixed bright, spectrally anomalous pixel is evidence, not an official AF label.
    i4, i5 = pair
    return np.isfinite(i4) & np.isfinite(i5) & (i4 >= 330) & (i4-i5 >= 10)


def point_mask(points, grid):
    from rasterio.transform import rowcol
    mask = np.zeros((256,256),bool)
    if points is not None:
        row,col = rowcol(grid, points.longitude, points.latitude)
        row,col = np.asarray(row),np.asarray(col)
        valid = (row>=0)&(row<256)&(col>=0)&(col<256)
        mask[row[valid],col[valid]] = True
    return mask


def build_event(event, rows, raw, prep, points, out, mod):
    import rasterio
    folder = out/event
    folder.mkdir(parents=True,exist_ok=True)
    audit = folder/'audit.csv'
    if audit.is_file():
        return
    paths = sorted((raw/event/'VIIRS_Day').glob('[0-9]*.tif'))
    label_sel, = rows.label_sel.unique()
    previous = None
    label = np.zeros((256,256),bool)
    observed = label.copy()
    prev_i4 = np.full(label.shape,np.nan,'f4')
    records = []
    # Include history before the first forecast. Never need the final target image here.
    last = int(rows.target_index.max())-1
    if last >= len(paths):
        raise ValueError(f'Incomplete inputs for {event}')
    for i,path in enumerate(paths[:last+1]):
        date = path.name[:10]
        with rasterio.open(path) as ds:
            ref = dict(full=ds.transform,crop=ds.window_transform(mod.CROP),crs=ds.crs,shape=ds.shape)
            if i==0:
                first = ref
                xy,tr = mod.geometry(ref)
            if ref != first:
                raise ValueError(f'Grid change {event} {date}')
            pair = mod.aligned(ds,[4,5],ref)
            labs = ds.read([7] if label_sel==1 else [7,8], window=mod.CROP)
        label_hit = (np.isfinite(labs)&(labs!=0)).any(0)
        label_new = label_hit & ~label
        label |= label_hit
        with np.load(prep/'cache'/event/f'{i:03d}.npz') as archive:
            if (str(archive['date']) != date or
                    not np.array_equal(np.packbits(label),archive['past']) or
                    not np.array_equal(np.packbits(label_new),archive['new'])):
                raise ValueError(f'Rebuilt reference boundary differs: {event}/{date}')
        h = points.get((event,date))
        detections = point_mask(h,ref['crop']) | thermal(pair)
        night = path.parent.parent/'VIIRS_Night'/path.name.replace('VIIRS_Day','VIIRS_Night')
        if night.exists():
            with rasterio.open(night) as ds:
                if ds.count not in (2,5):
                    raise ValueError(f'Unexpected night bands: {night}')
                detections |= thermal(mod.aligned(ds,[ds.count-1,ds.count],ref))
        new = detections & ~observed
        observed |= detections
        auxfile = path.parent.parent/'FirePred'/path.name.replace('VIIRS_Day','FirePred')
        with rasterio.open(auxfile) as ds:
            aux = mod.aligned(ds,range(1,20),ref,[5,11,14,17])
        if previous is None or (pd.Timestamp(date)-previous).days != 1:
            prev_i4.fill(np.nan)
        local,owners = mod.local_features(xy,tr,h,observed,new,aux,pair[0],prev_i4)
        target = folder/f'{i:03d}.npz'
        temp = target.with_suffix('.tmp.npz')
        np.savez(temp,date=date,local=local,owner=owners,past=np.packbits(observed))
        temp.replace(target)
        records.append((date,int(label.sum()),int(observed.sum()),int(new.sum()),night.exists()))
        previous,prev_i4 = pd.Timestamp(date),pair[0]
    pd.DataFrame(records,columns=['date','label_area','observed_area','observed_new','night_file']).to_csv(
        folder/'audit.tmp',index=False)
    (folder/'audit.tmp').replace(audit)
