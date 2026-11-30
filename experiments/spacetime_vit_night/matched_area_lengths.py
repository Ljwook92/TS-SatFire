"""Compare TS2/4/6 frozen observed-boundary predictions at each length's daily CNN area."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
import torch

from matched_area_ts4 import ARMS, KEY, compare_days, summarize

LENGTHS = (2, 4, 6)


def validation_windows(prep, run):
    manifest = pd.read_csv(prep/'code/assets/windows.csv.gz', dtype={'event': str})
    manifest = manifest[manifest.split.eq('val') & manifest.calendar_consecutive & manifest.ts.isin(LENGTHS)]
    archives, keysets = {}, []
    for ts in LENGTHS:
        saved = pd.read_csv(run/f'TS{ts}/spread_frames.csv', dtype={'event': str})
        saved = saved[saved.source.eq('observed')]
        if saved.duplicated(KEY+['arm']).any() or set(saved.arm) != set(ARMS):
            raise ValueError(f'Unexpected archived validation arms for TS{ts}')
        keys = set(saved[saved.arm.eq(ARMS[0])].set_index(KEY).index)
        if keys != set(saved[saved.arm.eq(ARMS[1])].set_index(KEY).index):
            raise ValueError(f'Unpaired archived arms for TS{ts}')
        keysets.append(keys)
        archives[ts] = saved.set_index(KEY+['arm']).sort_index()

    common = set.intersection(*keysets)
    rows = manifest[manifest.set_index(['event','target_date']).index.isin(common)].sort_values(
        ['event','target_date','ts'])
    grouped = rows.groupby(['event','target_date'])
    if (len(common)!=200 or rows.event.nunique()!=13 or len(grouped)!=200
            or not grouped.ts.nunique().eq(3).all() or len(rows)!=600
            or not grouped[['target_index','last_input','nan_zero_positives']].nunique().eq(1).all().all()):
        raise ValueError('Expected identical dates and targets across 13 validation fires and 200 windows')
    if not ((pd.to_datetime(rows.target_date)-pd.to_datetime(rows.first_input)).dt.days.eq(rows.ts)
            & (pd.to_datetime(rows.target_date)-pd.to_datetime(rows.last_input)).dt.days.eq(1)).all():
        raise ValueError('Nonconsecutive input or forecast date')
    return rows, archives


def evaluate_length(ts, rows, archive, prep, ref, run, device):
    from validate_spread_lengths import ObservedForecasts
    from spread_afba import SpreadCNN

    dest = run/f'TS{ts}'
    maps = (ref if ts==4 else dest)/'inputs'
    data = ObservedForecasts(rows, run/'observed_inputs', prep/'cache', maps, True, ts)
    models = []
    for arm in ARMS:
        model = SpreadCNN(ts).to(device)
        checkpoint = torch.load(dest/('observed_'+arm)/'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        models.append(model.eval())
    return compare_days(data, models, archive, device)


def print_report(summary):
    display = summary.copy()
    display['사건별 평균 IoU (pooled IoU)'] = [
        f'{macro:.2%} ({pooled:.2%})' for macro,pooled in zip(display.event_macro_iou,display.pooled_iou)]
    columns = ['cohort','ts','mode','events','windows','사건별 평균 IoU (pooled IoU)','fp','fn','delta_fp','delta_fn']
    print(display[columns].sort_values(['cohort','ts'],kind='stable').to_string(index=False))
    matched = summary[summary['mode'].eq('afba_equal_area') & summary.cohort.eq('all')]
    for metric,label in [('event_macro_iou','사건별 평균 IoU'),('pooled_iou','pooled IoU')]:
        winners = matched.loc[matched[metric].eq(matched[metric].max()),'ts'].tolist()
        print(f'공통 200창 · 보정 후 {label} 1위: TS={winners}, {matched[metric].max():.2%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    run = parser.parse_args().run
    sys.path.insert(0, str((run/'code').resolve()))
    ref = Path((run/'reference').read_text().strip())
    prep = Path(json.loads((ref/'sources.json').read_text())['prep'])
    rows, archives = validation_windows(prep,run)
    device = 'cuda'
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    summaries, frames, swaps = [], [], []
    for ts in LENGTHS:
        print(f'Validating TS={ts}',flush=True)
        f,s = evaluate_length(ts,rows[rows.ts.eq(ts)],archives[ts],prep,ref,run,device)
        frames.append(f.assign(ts=ts))
        swaps.append(s.assign(ts=ts))
        summaries.append(summarize(f).assign(ts=ts))
    out = Path(tempfile.mkdtemp(prefix='lengths-matched-area-',dir=run))
    summary = pd.concat(summaries,ignore_index=True)
    pd.concat(frames,ignore_index=True).to_csv(out/'frames.csv',index=False)
    pd.concat(swaps,ignore_index=True).to_csv(out/'pixel_changes.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    print_report(summary)
    print('Results:',out,flush=True)


if __name__ == '__main__':
    main()
