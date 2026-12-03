"""TS4 A and HM. Six new fits, two archived std=.001 controls, fixed training probes."""
import argparse
import fcntl
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import joint_widths as j

ARCH = {'A_width32': dict(width=32), 'HM_both': j.DIRECT_ARMS['HM_both']}
NEW = ('std01', 'xavier_normal', 'xavier_uniform')
AREA = '_at_CNN_area'


def read(path):
    return json.loads(path.read_text())


def shared_hash(net):
    h = hashlib.sha256()
    for name, tensor in net.state_dict().items():
        if name != 'image_projection.weight':
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def panel_indices(data):
    """Three training fires, chosen once by observed training size, never by predictions."""
    counts = np.array([r.nan_zero_positives for r in data.rows])
    positives = counts[counts > 0]
    if not len(positives):
        raise ValueError('Missing growth examples in training data')
    chosen, events = [], set()
    for size in (0, np.median(positives), np.quantile(positives, .95)):
        for i in np.argsort(abs(counts - size), kind='stable'):
            r = data.rows[i]
            if (counts[i] > 0) != (size > 0) or r.event in events:
                continue
            if j.read_batch(data, [int(i)], data.device) is not None:
                chosen.append(int(i))
                events.add(r.event)
                break
    if len(chosen) != 3:
        raise ValueError('Need three distinct training fires for fixed diagnostics')
    return chosen


def probe(net, batch):
    """Independent forward/backward pass. autograd.grad never modifies optimizer gradients."""
    images, local, known, owner, y, labels = batch
    captured = {}

    def projection_hook(module, inputs, output):
        captured.update(before=inputs[0], after=output)

    def deep_hook(module, inputs, output):
        captured['environment'] = output.mean(2)

    def gate_hook(module, inputs, output):
        captured['gain'] = 1 + output.detach().squeeze(2).tanh()

    handles = [net.image_projection.register_forward_hook(projection_hook),
               net.unet.deep.register_forward_hook(deep_hook),
               net.unet.history.register_forward_hook(gate_hook)]
    try:
        pred, aux = net(images, local, True)
    finally:
        for handle in handles:
            handle.remove()
    main, total = j.window_losses(pred, aux, known, owner, y, labels)
    patch = net.vit.patch.weight
    proj = net.image_projection.weight
    after = captured['after']
    g_proj, g_patch, g_out = torch.autograd.grad(main, (proj, patch, after), retain_graph=True)
    # Isolate the intermediate feature path even when the AF/BA maps also feed the decoder.
    g_via = torch.autograd.grad(after, patch, grad_outputs=g_out, retain_graph=True)[0]
    t_proj, t_patch = torch.autograd.grad(total, (proj, patch))
    stats = dict(spread_loss=main.item(), combined_loss=total.item(),
                 projection_weight_std=proj.detach().std(unbiased=False).item(),
                 grad_projection_spread=g_proj.norm().item(), grad_projection_total=t_proj.norm().item(),
                 grad_patch_spread=g_patch.norm().item(), grad_patch_total=t_patch.norm().item(),
                 grad_patch_via_projection=g_via.norm().item(),
                 grad_patch_via_maps=(g_patch-g_via).norm().item())
    with torch.no_grad():
        captured['merged'] = after + captured['environment']
        for key in ('before', 'after', 'environment', 'merged'):
            x = captured[key]
            stats[key+'_var'] = x.var(unbiased=False).item()
            stats[key+'_rms'] = x.square().mean().sqrt().item()
        stats['rms_ratio'] = stats['after_rms'] / max(stats['environment_rms'], 1e-12)
        gain = captured['gain']
        stats['gate_mean'] = gain.mean().item()
        stats['gate_std'] = gain.std(unbiased=False).item()
        stats['gate_saturated'] = ((gain < .05) | (gain > 1.95)).float().mean().item()
        for q, value in zip((5, 50, 95), np.percentile(gain.cpu().numpy(), [5, 50, 95])):
            stats[f'gate_p{q:02d}'] = float(value)
    if not np.isfinite(list(stats.values())).all():
        raise ValueError('Nonfinite projection diagnostics')
    return stats


class Monitor:
    def __init__(self, folder, data, indices, expected):
        self.folder, self.data, self.indices, self.expected = folder, data, indices, expected
        folder.mkdir(exist_ok=True)
        self.csv = folder/'signals.csv'
        self.rows = pd.read_csv(self.csv).to_dict('records') if self.csv.exists() else []

    def __call__(self, net, phase, epoch, updates):
        if phase == 'init' and shared_hash(net) != self.expected:
            raise ValueError('Non-projection weights differ at initialization')
        training = net.training
        net.eval()
        samples = []
        try:
            for i in self.indices:
                r = self.data.rows[i]
                batch = j.read_batch(self.data, [i], self.data.device)
                stats = probe(net, batch)
                samples.append(dict(arm=self.folder.name, phase=phase, epoch=epoch,
                                    updates_in_epoch=updates, event=r.event, date=r.target_date,
                                    actual=r.nan_zero_positives, **stats))
        finally:
            net.train(training)
        self.rows = [x for x in self.rows if (x['phase'], x['epoch'], x['updates_in_epoch'])
                     != (phase, epoch, updates)] + samples
        temp = self.csv.with_suffix('.tmp')
        pd.DataFrame(self.rows).to_csv(temp, index=False)
        temp.replace(self.csv)
        print(self.folder.name, phase, epoch, updates, 'median projected/environment RMS',
              round(float(np.median([x['rms_ratio'] for x in samples])), 5), flush=True)


def validate_pairs(frames, windows, arms):
    expected = windows.set_index(['event','target_date'], verify_integrity=True).nan_zero_positives.sort_index()
    expected.index.names = ['event','date']
    if set(frames.arm) != {'CNN_AFBA'} | set(arms) | {a+AREA for a in arms}:
        raise ValueError('Missing or unexpected evaluation arms')
    cnn = frames[frames.arm == 'CNN_AFBA'].set_index(['event','date']).sort_index()
    for name, group in frames.groupby('arm'):
        x = group.set_index(['event','date'], verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(x.index, expected.index)
        np.testing.assert_array_equal(x.tp+x.fn, expected)
        if name.endswith(AREA):
            np.testing.assert_array_equal(x.tp+x.fp, cnn.tp+cnn.fp)


def comparisons(out, role, pairs):
    table = pd.read_csv(out/f'{role}_summary.csv').set_index(['cohort','arm'], verify_integrity=True)
    rows = []
    for cohort in ('all','growth'):
        for suffix in ('', AREA):
            for arm, base in pairs:
                delta = table.loc[(cohort,arm+suffix)] - table.loc[(cohort,base+suffix)]
                row = dict(cohort=cohort, mode='CNN_area' if suffix else 'val_cut',
                           arm=arm, reference=base)
                for k in ['macro','pooled','macro_f1','pooled_f1']:
                    row['delta_'+k+'_pp'] = 100*delta[k]
                for k in ['tp','fp','fn']:
                    row['delta_'+k] = int(delta[k])
                rows.append(row)
    changes = pd.DataFrame(rows)
    changes.to_csv(out/f'{role}_deltas.csv', index=False)
    print(role, 'arm minus reference', changes.round(3).to_string(index=False), sep='\n', flush=True)


def make_model(ck, options, device):
    torch.manual_seed(j.SEED)
    return j.JointModel(ck, **options).to(device)


def check_inputs(ref, previous, clean, prep, cache, windows):
    config = read(previous/'config.json')
    old = Path(config['baseline'])
    source = read(ref/'sources.json')
    for path, field in [(clean/'best.pt','vit_sha256'), (clean/'split.csv','split_sha256'),
                        (prep/'code/assets/windows.csv.gz','window_sha256')]:
        if j.digest(path) != source[field]:
            raise ValueError(f'Mismatched source: {path}')
    expected = dict(seed=j.SEED, epochs=j.EPOCHS, source=source,
                    norm_sha256=j.digest(cache/'norm.npz'),
                    manifests={k:j.digest(ref/f'{k}_windows.csv') for k in ('training','val','test')})
    for folder in (old, previous):
        data = read(folder/'config.json')
        for k, value in expected.items():
            if data[k] != value:
                raise ValueError(f'Incompatible {folder}: {k}')
    if not config.get('direct_inputs') or config['batch_size'] != 1 or config['models'] != j.DIRECT_ARMS:
        raise ValueError('Expected the completed TS4 direct inputs run')
    paths = {'A_width32':old/'width32/best.pt', 'HM_both':previous/'HM_both/best.pt'}
    choices = read(previous/'selection.json')['arms']
    for arm, path in paths.items():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        for key in ('epoch','macro','threshold'):
            if ck[key] != choices[arm][key]:
                raise ValueError(f'Baseline selection mismatch: {path}, {key}')
    for role in ('train','val','test'):
        files = set()
        for r in windows[role].itertuples():
            first = date.fromisoformat(r.first_input)
            files.update(cache/r.event/f'{first+timedelta(days=i)}.npz' for i in range(4))
            files.update(prep/'cache'/r.event/f'{r.target_index-i:03d}.npz' for i in range(5))
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
    for role in ('val','test'):
        if j.digest(ref/f'{role}_frames.csv') != config[f'{role}_cnn_sha256']:
            raise ValueError(f'CNN baseline changed: {role}')
    return paths, {a:choices[a] for a in ARCH}, expected


def summarize_signals(out, arms):
    signals = pd.concat([pd.read_csv(out/a/'signals.csv', dtype={'event':str}) for a in arms])
    signals.to_csv(out/'signals.csv', index=False)
    columns = ['projection_weight_std','before_var','after_var','environment_var','merged_var',
               'rms_ratio','grad_projection_spread','grad_projection_total','grad_patch_spread',
               'grad_patch_total','grad_patch_via_projection','grad_patch_via_maps',
               'gate_mean','gate_std','gate_p05','gate_p50','gate_p95','gate_saturated']
    summary = signals.groupby(['arm','phase','epoch','updates_in_epoch'])[columns].median().reset_index()
    summary.to_csv(out/'signal_medians.csv', index=False)
    cols = ['arm','phase','epoch','rms_ratio','grad_patch_via_projection','gate_p05','gate_p95']
    print('Training probes, medians across three windows',
          summary[summary.phase.isin(['init','best'])][cols].to_string(index=False), sep='\n', flush=True)


def run(args):
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    device, out, previous = args.device, args.output, args.previous
    ref = previous.parent
    source = read(ref/'sources.json')
    clean, prep = args.clean or Path(source['clean']), args.prep or Path(source['prep'])
    cache = args.vit_cache or clean/'cache'
    vit = clean/'best.pt'
    windows = j.load_windows(ref, prep, clean)
    paths, choices, spec = check_inputs(ref, previous, clean, prep, cache, windows)
    ds = {k:j.Samples(windows[k], cache, prep/'cache', device) for k in ('train','val','test')}
    panel = panel_indices(ds['train'])
    arms = {a:dict(**kw, projection_init='std001') for a,kw in ARCH.items()}
    pairs = []
    for method in NEW:
        for base,kw in ARCH.items():
            name = base+'_'+method
            arms[name] = dict(**kw, projection_init=method)
            paths[name] = out/name/'best.pt'
            pairs.append((name,base))
    spec.update(arms=arms, batch_size=1, panel=panel, previous=str(previous.resolve()),
                baseline_hashes={a:j.digest(paths[a]) for a in ARCH},
                scripts={p.name:j.digest(p) for p in (Path(__file__), Path(j.__file__))})
    record = out/'config.json'
    if record.exists() and read(record) != spec:
        raise ValueError('Different resume configuration. Use a fresh output directory.')
    record.write_text(json.dumps(spec, indent=2))
    print('Device', torch.cuda.get_device_name(0) if device=='cuda' else device,
          '| windows', {k:len(d.rows) for k,d in ds.items()}, '| fixed training probes', panel, flush=True)
    monitors = {}
    for arm, kw in ARCH.items():
        model = make_model(vit, kw, device)
        expected = shared_hash(model)
        for name in [arm]+[a for a,b in pairs if b==arm]:
            monitors[name] = Monitor(out/name, ds['train'], panel, expected)
        monitors[arm](model, 'init', 0, 0)
        model.load_state_dict(torch.load(paths[arm],map_location='cpu',weights_only=True)['model'])
        monitors[arm](model, 'best', choices[arm]['epoch'], -1)
        del model
    for name, _ in pairs:
        choices[name] = j.fit(ds, ref, vit, out/name, device, arm=name, monitor=monitors[name],
                              max_epochs=j.EPOCHS, **arms[name])
    selected = max(choices, key=lambda a: choices[a]['macro'])
    by_arch = {base:max([base]+[a for a,b in pairs if b==base],key=lambda a:choices[a]['macro'])
               for base in ARCH}
    (out/'selection.json').write_text(json.dumps(dict(selected_by_validation=selected,
        by_architecture=by_arch, arms=choices), indent=2))
    print('Validation-selected:', selected, by_arch, flush=True)
    for role in ('val','test'):
        cnn = pd.read_csv(ref/f'{role}_frames.csv',dtype={'event':str})
        frames = [cnn[cnn.arm.eq('boundary_afba')].assign(arm='CNN_AFBA')]
        ablated = []
        for name, kw in arms.items():
            net = make_model(vit, kw, device)
            ck = torch.load(paths[name], map_location='cpu',weights_only=True)
            net.load_state_dict(ck['model'])
            if role == 'val' and name not in ARCH:
                monitors[name](net, 'best', ck['epoch'], -1)
            frames.append(j.evaluate(net,ds[role],role,ref,name,ck['threshold']))
            if role == 'val':
                # Hold the validation threshold, AF/BA maps and gate fixed. Remove only
                # the additive intermediate ViT path. Also compare at CNN daily counts.
                with torch.no_grad():
                    net.image_projection.weight.zero_()
                    net.image_projection.bias.zero_()
                ablated.append(j.evaluate(net,ds[role],role,ref,name+'_off',ck['threshold']))
            del net
        full = pd.concat(frames, ignore_index=True)
        validate_pairs(full, windows[role], arms)
        j.report(full, out, role)
        comparisons(out, role, pairs)
        old = pd.read_csv(previous/f'{role}_frames.csv',dtype={'event':str})
        cols = ['tp','fp','fn']
        def baseline(f):
            names = list(ARCH)+[a+AREA for a in ARCH]
            return f[f.arm.isin(names)].set_index(['arm','event','date'],verify_integrity=True)[cols].sort_index()
        a, b = baseline(full), baseline(old)
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_array_equal(a.tp+a.fn,b.tp+b.fn)
        delta = a-b
        delta.to_csv(out/f'{role}_baseline_replay_delta.csv')
        print(role, 'replay rows differing from archive', int(delta.ne(0).any(axis=1).sum()), flush=True)
        if role == 'val':
            ab = pd.concat([full,*ablated],ignore_index=True)
            validate_pairs(ab, windows[role], list(arms)+[a+'_off' for a in arms])
            j.report(ab,out,'val_ablation')
            comparisons(out,'val_ablation',[(a,a+'_off') for a in arms])
            summarize_signals(out,arms)
    print('Validation-selected:', selected, '| Results:', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous',type=Path,help='Completed ts4-direct-inputs folder')
    parser.add_argument('output',type=Path)
    for key in ('clean','prep','vit-cache'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    args = parser.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('Run in an allocated GPU shell')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
