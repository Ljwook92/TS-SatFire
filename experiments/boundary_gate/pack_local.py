"""Bundle the artifacts read by the full experiment for offline Mac/CPU training."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


def pack(ref, output):
    cfg = json.loads((ref/'sources.json').read_text())
    prep, clean = Path(cfg['prep']), Path(cfg['clean'])
    parts = []
    for prefix, size in [('training',(102,1408)),('val',(13,226)),('test',(24,730))]:
        w = pd.read_csv(ref/f'{prefix}_windows.csv', dtype={'event':str})
        if (w.event.nunique(), len(w)) != size or w.duplicated(['event','target_date']).any():
            raise ValueError(f'Unexpected {prefix} cohort')
        parts.append(w)
    windows = pd.concat(parts)
    days = sorted({(r.event,i) for r in windows.itertuples()
                   for i in range(r.target_index-4, r.target_index+1)})
    if output.exists():
        raise FileExistsError(output)
    def add_bytes(archive, name, data):
        item = tarfile.TarInfo('satfire-full-inputs/'+name)
        item.size = len(data)
        archive.addfile(item, BytesIO(data))
    with NamedTemporaryFile(dir=output.parent, suffix='.part') as tmp:
        # Put compressed NPZs in an uncompressed tar; pack each source frame only once.
        with tarfile.open(fileobj=tmp, mode='w') as tar:
            def add(file, name):
                tar.add(file.resolve(strict=True), 'satfire-full-inputs/'+str(name), recursive=False)
            for key in ['sources.json','training_windows.csv','val_windows.csv','test_windows.csv',
                        'val_frames.csv','test_frames.csv']:
                add(ref/key, key)
            add(clean/'split.csv','clean/split.csv')
            add(clean/'best.pt','clean/best.pt')
            add(prep/'code/assets/windows.csv.gz','prep/code/assets/windows.csv.gz')
            for r in windows.itertuples():
                name = Path('inputs')/r.event/(r.last_input+'.npy')
                add(ref/name, name)
            for event in parts[-1].event.unique():
                name = Path('cache')/event/'xy.npy'
                add(prep/name, Path('prep')/name)
            for r in parts[-1].itertuples():
                name = Path('boundary_afba/maps/test')/r.event/(r.target_date+'.npz')
                add(ref/name, name)
            for j,(event,i) in enumerate(days,1):
                name = Path('cache')/event/f'{i:03d}.npz'
                with np.load(prep/name) as z:
                    buf = BytesIO()
                    np.savez_compressed(buf, **{k:z[k] for k in ('local','past','owner','new','date')})
                    add_bytes(tar, 'prep/'+str(name), buf.getvalue())
                if j%200 == 0:
                    print(j, '/', len(days), flush=True)
            add_bytes(tar,'portable.json',json.dumps({'days':len(days),'windows':len(windows)}).encode())
        tmp.flush()
        # Publish only a fully written archive, without overwriting another run's export.
        os.link(tmp.name, output)
    print('Bundle:', output, 'GiB:', round(output.stat().st_size / 2**30, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    pack(a.reference, a.output)
