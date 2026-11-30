"""Score the frozen TS2 adapter on the official 24-fire, 730-window comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from compare_official_ts2 import paired_windows
from ts2_share_adapter import KEY, evaluate, event_report, find_checkpoint, load_adapter
from tcn_segment_shares import report


def archive_arm(saved, mode, rows):
    frames = saved[saved['mode'].eq(mode)].set_index(KEY, verify_integrity=True)
    keys = pd.MultiIndex.from_frame(rows[['event','target_date']]).set_names(KEY)
    if len(frames)!=len(keys) or not keys.isin(frames.index).all():
        raise ValueError(f'Archive dates disagree for {mode}')
    frames = frames.loc[keys]
    np.testing.assert_array_equal(frames.tp+frames.fn, rows.nan_zero_positives)
    return frames


def official_table(frames, ts2, ts4):
    rows=[]
    def add(arm, f):
        union=f.tp+f.fp+f.fn
        iou = f.tp.div(union.where(union>0)).fillna(1.)
        for cohort,mask in [('all',np.ones(len(f),bool)),('growth',(f.tp+f.fn).gt(0).to_numpy())]:
            sub=f.loc[mask]
            tp,fp,fn=sub[['tp','fp','fn']].sum()
            rows.append(dict(cohort=cohort,arm=arm,events=sub.event.nunique(),windows=len(sub),
                             macro=iou.loc[mask].groupby(sub.event).mean().mean(),
                             pooled=tp/(tp+fp+fn),fp=int(fp),fn=int(fn)))
    add('TS2_archived',ts2.reset_index())
    add('TS4_archived',ts4.reset_index())
    for arm,sub in frames.groupby('arm',sort=False):
        add('TS2_replay' if arm=='baseline' else 'TS2_adapter',sub)
    table=pd.DataFrame(rows)
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('adapter_dir',type=Path)
    p.add_argument('official_archive',type=Path)
    a=p.parse_args()
    run=a.adapter_dir.parent
    ref=Path((run/'reference').read_text().strip())
    cfg=json.loads((ref/'sources.json').read_text())
    clean,prep=Path(cfg['clean']),Path(cfg['prep'])
    if not a.official_archive.parent.samefile(run):
        raise ValueError('Official archive belongs to a different lengths run')
    for path,key in [(clean/'split.csv','split_sha256'),(prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key]:
            raise ValueError(f'Parent manifest changed: {path}')
    test=paired_windows(prep,ref,clean)
    saved=pd.read_csv(a.official_archive/'frames.csv',dtype={'event':str})
    ts2=archive_arm(saved,'TS2_label_afba_05',test)
    ts4=archive_arm(saved,'TS4_label_afba_05',test)
    trained=find_checkpoint(run,a.adapter_dir)
    adapter=load_adapter(trained,'cuda')
    snap=Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0]=[str(run/'code'),str(snap),str(snap/'shared'),str(prep/'code')]
    from clean_ts4 import dataset
    from window_run import NightViT
    from spread_afba import SpreadCNN,Forecasts,write_maps
    dest=run/'TS2'
    vit_file=dest/'vit/best.pt'
    cnn_file=dest/'label_boundary_afba/best.pt'
    ck=torch.load(vit_file,map_location='cpu',weights_only=True)
    if ck['ts']!=2 or ck['day_only']:
        raise ValueError('Expected TS2 day/night ViT')
    vit=NightViT(ts=2).cuda().eval()
    vit.load_state_dict(ck['model'])
    del ck
    cnn=SpreadCNN(2).cuda().eval()
    cnn.load_state_dict(torch.load(cnn_file,map_location='cpu',weights_only=True)['model'])
    out=Path(tempfile.mkdtemp(prefix='official-24-',dir=a.adapter_dir))
    print('Official test: 24 fires, 730 windows. GPU:',torch.cuda.get_device_name(0),'| Results:',out,flush=True)
    with tempfile.TemporaryDirectory(prefix='afba-',dir=out) as tmp:
        maps=Path(tmp)
        print('Reconstructing frozen TS2 AF/BA maps',flush=True)
        write_maps(vit,dataset(clean/'cache',['test_ba'],ts=2),test,maps,'cuda',2)
        del vit
        print('Scoring frozen CNN and adapter',flush=True)
        frames,mismatches=evaluate(Forecasts(test,prep/'cache',maps,True,2),cnn,adapter,ts2,'cuda',out)
    report(frames,out)
    event_report(frames,out)
    table=official_table(frames,ts2,ts4)
    table.to_csv(out/'official_comparison.csv',index=False)
    display=table.copy()
    display['사건별 평균 IoU (pooled IoU)']=[f'{m:.2%} ({p:.2%})' for m,p in zip(table.macro,table.pooled)]
    print(display.drop(columns=['macro','pooled']).to_string(index=False))
    all_scores=table[table.cohort=='all'].set_index('arm').macro
    score=all_scores.TS2_adapter
    print(f'24 fires / 730 windows: delta vs archived TS4 {100*(score-all_scores.TS4_archived):+.3f} pp; '
          f'event macro > 50%: {score>.5}; TS2 archived count mismatch windows: {mismatches}',flush=True)
    files=[trained,vit_file,cnn_file,a.official_archive/'frames.csv']
    (out/'sources.json').write_text(json.dumps({str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},indent=2))
    print('Results:',out)


if __name__=='__main__':
    main()
