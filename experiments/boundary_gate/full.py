"""Full TS4 grouped calibration, paired training, and official next-day spread evaluation."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent / p) for p in ('spacetime_vit_night', 'spacetime_vit', 'boundary_gpu'))
from gated_unet import BoundaryUNet
from spread_afba import Forecasts, fold_assignment
from matched_area_ts4 import counts, select_area
from ts4_residual_kriging import load_windows
from run import objective, save
from train import boundary_loss

ARMS = ('add', 'gate')
CUTS = np.arange(1, 1000, dtype=np.float32) / 1000
KEY = ['event', 'date']
EPOCHS = 20


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def fit(ds, arm, output, device):
    torch.manual_seed(4211)
    net = BoundaryUNet(arm == 'gate').to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005)
    path = output / f'{arm}.pt'
    start = 0
    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start = ck['epoch']
    for epoch in range(start + 1, EPOCHS + 1):
        order = torch.randperm(len(ds.rows), generator=torch.Generator().manual_seed(4211 + epoch))
        net.train()
        for step, i in enumerate(order.tolist(), 1):
            row = ds.rows[i]
            x, past, owner = ds.inputs(row)
            y = ds.truth(row, past)[None].to(device)
            known = (~past)[None].to(device)
            if not known.any():
                continue
            opt.zero_grad(set_to_none=True)
            logits = net(x[None].to(device))
            loss = objective(logits, y, known) + boundary_loss(logits, owner[None].to(device), y)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss at {row.event}/{row.target_date}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            if step % 300 == 0:
                print(output.name, arm, epoch, step, '/', len(order), flush=True)
        save(dict(epoch=epoch, model=net.state_dict(), opt=opt.state_dict()), path)
        print(output.name, arm, 'epoch', epoch, '/', EPOCHS, flush=True)
    return net.eval()


@torch.inference_mode()
def probability(net, x, device):
    p = net(x[None].to(device))[0].sigmoid().cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite probability map')
    return p


def calib_curve(ds, net, device):
    means = {}
    for row in ds.rows:
        x, past, _ = ds.inputs(row)
        eligible = ~past.numpy()
        p = probability(net, x, device)[eligible]
        y = ds.truth(row, past).numpy()[eligible]
        tp = y.sum() - np.searchsorted(np.sort(p[y]), CUTS)
        fp = (~y).sum() - np.searchsorted(np.sort(p[~y]), CUTS)
        union = y.sum() + fp
        means.setdefault(row.event, []).append(np.divide(tp, union, out=np.ones(len(tp)), where=union > 0))
    return pd.DataFrame({event: np.mean(vals, axis=0) for event, vals in means.items()}, index=CUTS)


def choose(train, data, out, device):
    # Within a cached OOF map fold, its ViT saw none of these fire groups.
    # Reserve about one fifth of each fold for calibration, balancing window counts.
    if not train.fold.eq(train.component.map(fold_assignment(train))).all():
        raise ValueError('Unexpected OOF map assignment')
    curves = {arm: [] for arm in ARMS}
    for fold, g in train.groupby('fold'):
        sizes = g.groupby('component').size().sort_index().sort_values(ascending=False, kind='stable')
        loads = np.zeros(5, dtype=int)
        held = set()
        for group, n in sizes.items():
            i = int(loads.argmin())
            loads[i] += n
            if i == 0:
                held.add(group)
        cal = g.component.isin(held)
        assert cal.any() and (~cal).any()
        folder = out / f'calibration_{fold}'
        folder.mkdir(exist_ok=True)
        g.assign(calibrate=cal).to_csv(folder/'partition.csv', index=False)
        for arm in ARMS:
            net = fit(data(g[~cal]), arm, folder, device)
            curves[arm].append(calib_curve(data(g[cal]), net, device))
            del net
    selected = {}
    for arm, parts in curves.items():
        events = pd.concat(parts, axis=1, verify_integrity=True)
        score = events.mean(axis=1)
        best = score[score == score.max()].index.to_numpy()
        selected[arm] = float(best[np.argmin(abs(best - .5))])
        events.to_csv(out/f'{arm}_calibration.csv', index_label='threshold')
    return selected


def paired(ds, nets, cuts, archive, device):
    records = []
    for row in ds.rows:
        key = row.event, row.target_date
        x, past, _ = ds.inputs(row)
        eligible = ~past.numpy()
        p = {k: probability(net, x, device) for k, net in nets.items()}
        masks = {k: eligible & (v >= cuts[k]) for k, v in p.items()}
        masks['gate_at_add_area'] = select_area(p['gate'], eligible, int(masks['add'].sum()))
        old = archive.loc[key]
        cnn_count = int(old.tp + old.fp)
        for arm in ARMS:
            masks[arm+'_at_CNN_area'] = select_area(p[arm], eligible, cnn_count)
        y = ds.truth(row, past).numpy()
        if old.tp + old.fn != y.sum():
            raise ValueError(f'Baseline target mismatch {key}')
        records.append((*key, 'CNN_AFBA', int(old.tp), int(old.fp), int(old.fn)))
        records.extend((*key, arm, *counts(pred, y)) for arm, pred in masks.items())
    return pd.DataFrame(records, columns=[*KEY, 'arm', 'tp', 'fp', 'fn'])


def report(frames, folder, role):
    frames.to_csv(folder / f'{role}_frames.csv', index=False)
    summaries, details = [], []
    for cohort, rows in [('all', frames), ('growth', frames[frames.tp + frames.fn > 0])]:
        for arm, g in rows.groupby('arm', sort=False):
            tp, fp, fn = g[['tp', 'fp', 'fn']].sum()
            union = g.tp + g.fp + g.fn
            iou = (g.tp / union.where(union > 0)).fillna(1)
            f1 = (2*g.tp / (union+g.tp).where(union > 0)).fillna(1)
            ev = g.assign(iou=iou, f1=f1).groupby('event').agg(
                dates=('date','size'), iou=('iou','mean'), f1=('f1','mean'),
                tp=('tp','sum'), fp=('fp','sum'), fn=('fn','sum')).reset_index()
            details.append(ev.assign(cohort=cohort, arm=arm))
            sums = tp+fp+fn
            summaries.append(dict(cohort=cohort, arm=arm, events=len(ev), windows=len(g),
                                  macro=ev.iou.mean(), pooled=tp/sums if sums else 1.,
                                  macro_f1=ev.f1.mean(), pooled_f1=2*tp/(sums+tp) if sums else 1.,
                                  fp=fp, fn=fn, tp=tp))
    summary = pd.DataFrame(summaries)
    base = summary[summary.arm=='CNN_AFBA'].set_index('cohort')
    for k in ['macro','pooled','fp','fn']:
        summary['delta_'+k+('_pp' if k in ('macro','pooled') else '')] = (
            summary[k] - summary.cohort.map(base[k])) * (100 if k in ('macro','pooled') else 1)
    pd.concat(details).to_csv(folder / f'{role}_events.csv', index=False)
    summary.to_csv(folder / f'{role}_summary.csv', index=False)
    for label, a, b in [('IoU (pooled)','macro','pooled'), ('F1 (pooled)','macro_f1','pooled_f1')]:
        summary[label] = [f'{m:.2%} ({p:.2%})' for m,p in zip(summary[a],summary[b])]
    print(role, summary[['cohort','arm','events','windows','IoU (pooled)','F1 (pooled)','fp','fn']].to_string(index=False),sep='\n',flush=True)


def run(ref, out, device):
    cfg = json.loads((ref/'sources.json').read_text())
    # A portable bundle preserves the verified source hashes and relative data layout.
    if (ref/'portable.json').exists():
        prep, clean = ref/'prep', ref/'clean'
    else:
        prep, clean = Path(cfg['prep']), Path(cfg['clean'])
    for path, key in ((prep/'code/assets/windows.csv.gz','window_sha256'),
                      (clean/'best.pt','vit_sha256'), (clean/'split.csv','split_sha256')):
        if digest(path) != cfg[key]:
            raise ValueError(f'Source changed: {path}')
    windows = load_windows(ref, prep, clean)
    info = dict(reference=str(ref.resolve()), device=device, epochs=EPOCHS, sources=cfg,
                code=[digest(HERE/p) for p in ['full.py','gated_unet.py']],
                windows={p:digest(ref/f'{p}_windows.csv') for p in ['training','val','test']},
                parameters=sum(p.numel() for p in BoundaryUNet(True).parameters()))
    config = out/'config.json'
    if config.exists() and json.loads(config.read_text()) != info:
        raise ValueError('Resume configuration changed')
    config.write_text(json.dumps(info,indent=2))
    print('Device', torch.cuda.get_device_name(0) if device=='cuda' else device, '| parameters', info['parameters'], flush=True)
    def data(rows):
        return Forecasts(rows, prep/'cache', ref/'inputs', True)
    cuts = choose(windows['train'], data, out, device)
    (out/'thresholds.json').write_text(json.dumps(cuts,indent=2))
    print('Training-derived thresholds', cuts, flush=True)
    nets = {arm:fit(data(windows['train']), arm, out, device) for arm in ARMS}
    for role in ['val','test']:
        old = pd.read_csv(ref/f'{role}_frames.csv', dtype={'event':str})
        old = old[old.arm=='boundary_afba'].set_index(KEY, verify_integrity=True)
        expected = windows[role].rename(columns={'target_date':'date'}).set_index(KEY).sort_index()
        pd.testing.assert_index_equal(old.sort_index().index, expected.index)
        frames = paired(data(windows[role]), nets, cuts, old, device)
        if role == 'test':
            # Include the published-in-this-project 39.59% comparison on identical days.
            from ts4_residual_kriging import archived_probability, run_split
            replay = run_split(windows[role], prep/'cache',
                               lambda r: archived_probability(ref,role,r), [0., .5], old, equal_area=True)
            ref_krige = replay[replay.strength.eq(.5)].assign(arm='CNN_AFBA_kriging')
            frames = pd.concat([frames, ref_krige[frames.columns]], ignore_index=True)
        report(frames, out, role)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=['auto','cuda','mps','cpu'], default='auto')
    args = parser.parse_args()
    if args.device == 'auto':
        args.device = ('cuda' if torch.cuda.is_available() else
                       'mps' if torch.backends.mps.is_available() else 'cpu')
    if args.device == 'cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.reference, args.output, args.device)
