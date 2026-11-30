"""Add previous-day residual simple kriging to frozen TS4 boundary CNN + ViT AF/BA."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matched_area_ts4 import select_area
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import torch

KEY = ['event', 'target_date']
BLOCK = 8
RANGE_KM = 2.
STRENGTHS = (0., .25, .5, 1.)
FIXED = .5


def support(xy, ids, eligible, error):
    """Represent each occupied block by the centroid and mean of eligible pixels."""
    groups, inv, counts = np.unique(ids[eligible], return_inverse=True, return_counts=True)
    if not groups.size:
        return None
    points = xy[eligible]
    def average(values):
        return np.bincount(inv, weights=values) / counts
    centers = np.column_stack([average(points[:, j]) for j in range(2)])
    return centers, average(error[eligible]), counts


def krige(source, xy):
    if source is None or not len(xy):
        return np.zeros(len(xy))
    centers, values, counts = source
    # Zero-mean simple kriging using block-centroid approximations (xy in km).
    # A fixed nugget regularizes the solve; sparse blocks receive extra shrinkage.
    cov = np.exp(-cdist(centers, centers) / RANGE_KM)
    cov.flat[::len(centers)+1] += .05 + 1. / counts
    weights = solve(cov, values, assume_a='pos')
    return np.concatenate([np.exp(-cdist(part, centers) / RANGE_KM) @ weights
                           for part in np.array_split(xy, (len(xy)+1023)//1024)])


def archived_probability(ref, split, row):
    path = ref/'boundary_afba/maps'/split/row.event/(row.target_date+'.npz')
    with np.load(path) as z:
        if (str(z['issued']), str(z['target'])) != (row.last_input, row.target_date):
            raise ValueError(f'Wrong forecast date: {path}')
        prob = z['probability']
        pred = np.unpackbits(z['prediction'], axis=-1).astype(bool)
        if not np.array_equal(pred, prob >= .5):
            raise ValueError(f'Wrong baseline threshold: {path}')
    return prob


def fixed_area_mask(baseline, eligible, corrected):
    budget = int(baseline[eligible].sum())
    # Pixels outside the correction region retain their original forecast.
    scores = np.zeros(eligible.shape, dtype=corrected.dtype)
    scores[eligible] = corrected
    pred = (baseline & ~eligible) | select_area(scores, eligible, budget)
    if pred.sum() != baseline.sum() or not np.array_equal(pred[~eligible], baseline[~eligible]):
        raise ValueError('Changed daily budget or predictions outside the correction region')
    return pred


def run_split(windows, cache, probability, strengths, archive=None, *, equal_area=False):
    records = []
    processed = 0
    for event, group in windows.groupby('event'):
        folder = cache/event
        xy = np.load(folder/'xy.npy')
        if xy.shape != (256,256,2) or not np.isfinite(xy).all():
            raise ValueError(f'Invalid projected grid: {event}')
        rr, cc = np.indices(xy.shape[:2])
        blocks = (rr//BLOCK)*(256//BLOCK) + cc//BLOCK
        previous_date, previous_support = None, None
        for row in group.sort_values('target_date').itertuples(index=False):
            with np.load(folder/f'{row.target_index-1:03d}.npz') as z:
                if str(z['date']) != row.last_input:
                    raise ValueError('Wrong boundary date')
                past = np.unpackbits(z['past']).reshape(256,256).astype(bool)
                eligible = z['owner'] >= 0
            p = probability(row)
            if (p.shape != past.shape or not np.isfinite(p).all() or
                    p.min() < 0 or p.max() > 1 or p[past].any() or (eligible & past).any()):
                raise ValueError(f'Invalid probability or boundary: {event}/{row.target_date}')
            used = previous_date == row.last_input and previous_support is not None
            field = krige(previous_support if used else None, xy[eligible])
            baseline = p >= .5
            # Freeze all forecasts before opening the current target.
            masks = []
            for strength in strengths:
                corrected = p[eligible] + strength*field
                if equal_area and strength:
                    pred = fixed_area_mask(baseline, eligible, corrected)
                    if not used and not np.array_equal(pred, baseline):
                        raise ValueError('Changed the unsupported forecast')
                else:
                    pred = baseline.copy()
                    pred[eligible] = corrected >= .5
                masks.append(pred)

            with np.load(folder/f'{row.target_index:03d}.npz') as z:
                if str(z['date']) != row.target_date:
                    raise ValueError('Wrong target date')
                y = np.unpackbits(z['new']).reshape(256,256).astype(bool)
            if int(y.sum()) != row.nan_zero_positives or (past & y).any():
                raise ValueError('Inconsistent target')
            for strength, pred in zip(strengths, masks):
                tp = int((pred & y).sum())
                fp, fn = int(pred.sum())-tp, int(y.sum())-tp
                if archive is not None and strength == 0:
                    if (tp,fp,fn) != tuple(archive.loc[(event,row.target_date), ['tp','fp','fn']]):
                        raise ValueError(f'Archived baseline mismatch: {event}/{row.target_date}')
                records.append(dict(event=event, date=row.target_date, strength=strength,
                                    support_date=previous_date if used else '',
                                    tp=tp, fp=fp, fn=fn, iou=tp/(tp+fp+fn) if tp+fp+fn else 1.))
            previous_support = support(xy, blocks, eligible, y.astype(float)-p)
            previous_date = row.target_date
            processed += 1
            if processed % 100 == 0:
                print(f'Processed {processed}/{len(windows)} windows', flush=True)
    return pd.DataFrame(records)


def summarize(frames):
    rows = []
    for cohort, group in [('all',frames), ('growth',frames[frames.tp+frames.fn > 0])]:
        for strength, part in group.groupby('strength'):
            tp,fp,fn = part[['tp','fp','fn']].sum()
            rows.append(dict(cohort=cohort, strength=strength, events=part.event.nunique(), windows=len(part),
                             days_with_support=part.support_date.ne('').sum(),
                             macro=part.groupby('event').iou.mean().mean(),
                             pooled=tp/(tp+fp+fn) if tp+fp+fn else np.nan, tp=tp,fp=fp,fn=fn))
    summary = pd.DataFrame(rows)
    base = summary[summary.strength==0].set_index('cohort')
    for col in ('macro','pooled','fp','fn'):
        diff = summary[col] - summary.cohort.map(base[col])
        if col in ('macro','pooled'):
            summary['delta_'+col+'_pp'] = 100*diff
        else:
            summary['delta_'+col] = diff
    return summary


def load_windows(ref, prep, clean):
    manifest = pd.read_csv(prep/'code/assets/windows.csv.gz', dtype={'event':str})
    official = manifest[manifest.ts.eq(4) & manifest.calendar_consecutive]
    split = pd.read_csv(clean/'split.csv', dtype=str)
    result = {}
    for role, name, size in [('train','training',(102,1408)), ('val','val',(13,226)), ('test','test',(24,730))]:
        w = pd.read_csv(ref/f'{name}_windows.csv', dtype={'event':str,'component':str})
        selected = official[official.split.eq(role)].merge(
            split[split.role.eq('test_ba' if role=='test' else role)], on='event', validate='many_to_one')
        cols = ['target_index','first_input','last_input','nan_zero_positives','component']
        def indexed(f):
            return f.set_index(KEY, verify_integrity=True)[cols].sort_index()
        pd.testing.assert_frame_equal(indexed(w), indexed(selected))
        target = pd.to_datetime(w.target_date)
        if ((w.event.nunique(),len(w)) != size or not (target-pd.to_datetime(w.last_input)).dt.days.eq(1).all()
                or not (target-pd.to_datetime(w.first_input)).dt.days.eq(4).all()):
            raise ValueError(f'Unexpected TS4 {role} cohort')
        result[role] = w
    if pd.concat(result.values()).groupby('component').split.nunique().max()!=1:
        raise ValueError('Geographic component shared across partitions')
    active = result['test'].query('nan_zero_positives > 0')
    if (active.event.nunique(), len(active)) != (21,551):
        raise ValueError('Unexpected official growth cohort')
    common = manifest[manifest.split.eq('val') & manifest.ts.isin([2,4,6]) & manifest.calendar_consecutive]
    dates = common.groupby(KEY).ts.nunique()
    val = result['val']
    result['val_common'] = val[val.set_index(KEY).index.isin(dates[dates.eq(3)].index)]
    active = result['val_common'].query('nan_zero_positives > 0')
    if (len(result['val_common']), result['val_common'].event.nunique(), len(active), active.event.nunique()) != (200,13,141,11):
        raise ValueError('Unexpected common validation dates')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('forecast_run', type=Path)
    parser.add_argument('--equal-area-test', action='store_true',
                        help='Score archived baseline vs fixed-area strength 0.5 on official dates only')
    args = parser.parse_args()
    ref = args.forecast_run
    config = json.loads((ref/'sources.json').read_text())
    prep, clean = Path(config['prep']), Path(config['clean'])
    for file, key in [(clean/'split.csv','split_sha256'),(clean/'best.pt','vit_sha256'),
                      (prep/'code/assets/windows.csv.gz','window_sha256')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=config[key]:
            raise ValueError(f'Parent changed: {file}')
    windows = load_windows(ref,prep,clean)
    if args.equal_area_test:
        rows = windows['test']
        archive = pd.read_csv(ref/'test_frames.csv', dtype={'event':str})
        archive = archive[archive.arm.eq('boundary_afba')].set_index(['event','date'], verify_integrity=True)
        frames = run_split(rows, prep/'cache', lambda row: archived_probability(ref,'test',row),
                           [0., FIXED], archive, equal_area=True)
        frames['predicted_pixels'] = frames.tp + frames.fp
        paired = frames.pivot(index=['event','date'], columns='strength', values='predicted_pixels')
        if len(paired) != 730 or not paired[0.].eq(paired[FIXED]).all():
            raise ValueError('Official daily forecast areas do not match')
        results = summarize(frames)
        results['arm'] = results.strength.map({0.: 'CNN', FIXED: 'kriging_05_equal_area'})
        out = Path(tempfile.mkdtemp(prefix='ts4-kriging-equal-area-', dir=ref))
        frames.to_csv(out/'test_dates.csv', index=False)
        results.to_csv(out/'test_summary.csv', index=False)
        results['사건별 평균 IoU (pooled IoU)'] = [
            f'{m:.2%} ({p:.2%})' for m,p in zip(results.macro,results.pooled)]
        print(results[['cohort','arm','events','windows','사건별 평균 IoU (pooled IoU)','tp','fp','fn',
                       'delta_macro_pp','delta_pooled_pp','delta_fp','delta_fn']].round(3).to_string(index=False))
        print('Matched daily prediction counts:', len(paired), '| Results:', out, flush=True)
        return
    snap = Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0] = [str(ref), str(snap), str(snap/'shared'), str(prep/'code')]
    from spread_afba import Forecasts, SpreadCNN, fold_assignment
    train = windows['train']
    if not train.fold.eq(train.component.map(fold_assignment(train))).all():
        raise ValueError('Unexpected OOF AF/BA training fold')
    cnn = SpreadCNN().cuda().eval()
    cnn_path = ref/'boundary_afba/best.pt'
    cnn.load_state_dict(torch.load(cnn_path, map_location='cpu', weights_only=True)['model'])
    cache = prep/'cache'
    dataset = Forecasts(train, cache, ref/'inputs', True)
    @torch.inference_mode()
    def train_probability(row):
        x, past, _ = dataset.inputs(row)
        return cnn(x[None].cuda())[0].sigmoid().cpu().masked_fill(past,0).numpy()

    out = Path(tempfile.mkdtemp(prefix='ts4-afba-kriging-', dir=ref))
    print('GPU:', torch.cuda.get_device_name(0), '| Output:', out, flush=True)
    frames = run_split(train,cache,train_probability,STRENGTHS)
    train_scores = summarize(frames)
    train_scores.to_csv(out/'train_summary.csv',index=False)
    # Preserve the baseline in ties; select by the declared official primary metric.
    chosen = float(train_scores.query("cohort=='all'").sort_values(
        ['macro','strength'], ascending=[False,True]).iloc[0].strength)
    settings = dict(selected_strength=chosen, fixed_diagnostic_strength=FIXED,
                    range_km=RANGE_KM, block_pixels=BLOCK, lag_days=1, threshold=.5,
                    cnn_sha256=hashlib.sha256(cnn_path.read_bytes()).hexdigest())
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    print('Training-selected strength:',chosen,'| fixed diagnostic:',FIXED,flush=True)
    for role in ('test','val'):
        archive = pd.read_csv(ref/f'{role}_frames.csv',dtype={'event':str})
        archive = archive[archive.arm.eq('boundary_afba')].set_index(['event','date'],verify_integrity=True)
        strengths = sorted({0.,FIXED,chosen})
        frames = run_split(windows[role],cache,lambda row: archived_probability(ref,role,row),strengths,archive)
        if role == 'val':
            keys = windows['val_common'].set_index(KEY).index
            frames = frames[frames.set_index(['event','date']).index.isin(keys)]
        results = summarize(frames)
        results['selected'] = results.strength.eq(chosen)
        frames.to_csv(out/f'{role}_dates.csv',index=False)
        results.to_csv(out/f'{role}_summary.csv',index=False)
        results['사건별 평균 IoU (pooled IoU)'] = [
            f'{a:.2%} ({b:.2%})' for a,b in zip(results.macro,results.pooled)]
        print(role, results[['cohort','events','windows','strength','selected','사건별 평균 IoU (pooled IoU)',
                             'fp','fn','delta_fp','delta_fn','days_with_support']].to_string(index=False),
              sep='\n',flush=True)
    print('Results:', out,flush=True)


if __name__ == '__main__':
    main()
