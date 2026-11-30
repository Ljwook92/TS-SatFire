"""Fit TS4 segment offsets on training incidents and score the frozen model on official dates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd
import torch

from compare_official_ts2 import paired_windows
from matched_area_lengths import validation_windows
from ts2_share_adapter import KEY, collect, evaluate, event_report, fit, load_adapter
from tcn_segment_shares import report


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lengths_run', type=Path)
    parser.add_argument('--eval-only', type=Path, metavar='ADAPTER_DIR')
    args = parser.parse_args()
    run = args.lengths_run
    ref = Path((run/'reference').read_text().strip())
    config = json.loads((ref/'sources.json').read_text())
    prep, clean = Path(config['prep']), Path(config['clean'])
    for file, field in [(prep/'code/assets/windows.csv.gz', 'window_sha256'),
                        (clean/'split.csv', 'split_sha256'), (clean/'best.pt', 'vit_sha256')]:
        if digest(file) != config[field]:
            raise ValueError(f'Source changed: {file}')
    snap = Path((clean/'source').read_text().strip())/'lengths_2_4_6/code'
    sys.path[:0] = [str(run/'code'), str(snap), str(snap/'shared'), str(prep/'code')]
    from spread_afba import Forecasts, SpreadCNN, fold_assignment
    from validate_spread_lengths import frames_for_ts

    dev = frames_for_ts(prep, clean, ref)
    train = dev[dev.ts.eq(4) & dev.role.eq('train')]
    manifest = pd.read_csv(ref/'training_windows.csv', dtype={'event': str, 'component': str})
    if not manifest.fold.eq(manifest.component.map(fold_assignment(manifest))).all():
        raise ValueError('Incorrect training AF/BA folds')
    val, _ = validation_windows(prep, run)
    val = val[val.ts.eq(4)]
    # paired_windows verifies the official TS4 archive against the source manifest.
    # Its return value contains TS2 input ranges. Load the four-day rows for inference.
    paired = paired_windows(prep, ref, clean)
    test = pd.read_csv(ref/'test_windows.csv', dtype={'event': str, 'component': str})
    keys = ['event', 'target_date']
    if (not test.ts.eq(4).all() or
            not (pd.to_datetime(test.target_date)-pd.to_datetime(test.first_input)).dt.days.eq(4).all() or
            set(test.set_index(keys).index) != set(paired.set_index(keys).index) or
            (train.event.nunique(), len(train)) != (102, 1408) or
            set(test.event) & set(dev.event) or set(test.component) & set(dev.component)):
        raise ValueError('Unexpected TS4 windows or incident split')

    cnn_file = ref/'boundary_afba/best.pt'
    sources = {str(p): digest(p) for p in (cnn_file, ref/'training_windows.csv', ref/'sources.json')}
    cnn = SpreadCNN(4).cuda().eval().requires_grad_(False)
    cnn.load_state_dict(torch.load(cnn_file, map_location='cpu', weights_only=True)['model'])

    def dataset(rows):
        return Forecasts(rows, prep/'cache', ref/'inputs', True, 4)

    if args.eval_only:
        folder = args.eval_only
        if not folder.parent.samefile(run) or json.loads((folder/'sources.json').read_text()) != sources:
            raise ValueError('Saved adapter belongs to different inputs')
        fitted = load_adapter(folder/'adapter.pt', 'cuda', ts=4)
        out = Path(tempfile.mkdtemp(prefix='evaluation-', dir=folder))
    else:
        out = Path(tempfile.mkdtemp(prefix='ts4-share-adapter-', dir=run))
        print('Training directory:', out, '| GPU:', torch.cuda.get_device_name(0), flush=True)
        (out/'sources.json').write_text(json.dumps(sources, indent=2))
        fitted = fit(collect(dataset(train), cnn, 'cuda'), 'cuda', out)

    for split, rows in [('test', test), ('val', val)]:
        dest = out/('official-24' if split == 'test' else 'validation-13')
        dest.mkdir()
        archive = pd.read_csv(ref/f'{split}_frames.csv', dtype={'event': str})
        archive = archive[archive.arm.eq('boundary_afba')].set_index(KEY, verify_integrity=True)
        print(split, '| events:', rows.event.nunique(), '| windows:', len(rows), flush=True)
        frames, _ = evaluate(dataset(rows), cnn, fitted, archive, 'cuda', dest)
        report(frames, dest)
        event_report(frames, dest)
        if split == 'test':
            scores = pd.read_csv(dest/'summary.csv').query("cohort == 'all'").set_index('arm')
            score = scores.at['adapter', 'macro']
            union = archive.tp + archive.fp + archive.fn
            official_macro = (archive.tp / union.where(union > 0)).fillna(1.).groupby(level='event').mean().mean()
            print(f'Official TS4 archived {official_macro:.2%}, adapter {score:.2%}, '
                  f'change {(score-official_macro)*100:+.3f} pp, above 50%: {score > .5}', flush=True)
    print('Results:', out, flush=True)


if __name__ == '__main__':
    main()
