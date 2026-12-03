"""Joint TS=4 ViT / boundary-gated U-Net for next-day new burned pixels."""
import argparse
import json
import sys
import time
import fcntl
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'boundary_gate'))
from full import (Forecasts, load_windows, boundary_loss, objective, save,
                  report, digest, counts, select_area)
from gated_unet import ENV, HISTORY, conv
from night_model import NightViT

CUTS = np.arange(1, 1000, dtype='f4')/1000
SEED = 4211
EPOCHS = 20
# Compatible with the original two-width run before depth variants were added.
ORIGINAL_WIDTH_SCRIPT = 'a9a02de1c538cd70ddf95e023a4bcd7b50ccbc31981ae62a4435514ed8448c46'
PREVIOUS_DEPTH_SCRIPT = '042411c5f5708976a69e9aa304dfb83de1a11a01c4285ac34e002650a6990bc3'
PREVIOUS_REF_SCRIPT = 'ee4c036389ebff4d5bd368e2748911816bfcefe4664812966149fe215ebcaefd'
PREVIOUS_BATCH_SCRIPT = '86cf80ca2e4705b0b55678c85f68256113a5229e87f2b73cd1f64b532b9681ac'
PREVIOUS_LONG_SCRIPT = '7a294bcaaf6eb621720a5defe06081162d99ca5971c00de55e7de817fd0a1e7d'
PREVIOUS_WIDTHS_SCRIPT = '769ec935504a6b158a8962f3cb6d62f6a7c445e1060e09bedc77cb56da76f34c'
DIRECT_SCRIPT = '8766a117f5006a1da5320ef0d9f4a67aa83984a38817b6f3e6486bfdf68f9b1a'
# A_width32 (both off) is read from the verified width experiment.
DIRECT_ARMS = {
    'H_history': dict(width=32, direct_history=True),
    'M_AFBA': dict(width=32, direct_maps=True),
    'HM_both': dict(width=32, direct_history=True, direct_maps=True),
}
DEPTH_ARMS = {
    'B_double_conv': dict(width=32, double_conv=True),
    'C_extra_scale': dict(width=32, extra_scale=True),
    'D_both': dict(width=32, double_conv=True, extra_scale=True),
}


class SpreadPyramid(nn.Module):
    """Identical spatial scales and history gate for both channel widths."""
    def __init__(self, width):
        super().__init__()
        self.full = conv(len(ENV), width, 3)
        self.mid = conv(width, 2*width, 3)
        self.deep = conv(2*width, 4*width, 3)
        self.history = nn.Sequential(conv(len(HISTORY), width//2, 3),
                                     nn.Conv3d(width//2, width, (4, 1, 1)))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)
        self.up128 = conv(6*width, 2*width, 2)
        self.up256 = conv(3*width, width, 2)
        self.out = nn.Conv2d(width, 1, 1)


class ReferenceSpread3D(nn.Module):
    """Zhao TS-SatFire U-Net-3D scales and strides, with a gated first skip.

    See zhaoyutim/TS-SatFire at da75732, spatial_models/unet.py.
    Four time slots survive every transition. Only the final logits are averaged.
    """
    def __init__(self):
        super().__init__()
        stride = (1, 2, 2)

        def down(i, o, step=stride):
            return nn.Sequential(nn.Conv3d(i, o, 3, stride=step, padding=1),
                                 nn.InstanceNorm3d(o), nn.PReLU())

        def up(i, o, final=False):
            layer = nn.ConvTranspose3d(i, o, 3, stride=stride, padding=1,
                                       output_padding=(0, 1, 1))
            return layer if final else nn.Sequential(layer, nn.InstanceNorm3d(o), nn.PReLU())

        self.down128 = down(len(ENV), 64)
        self.down64 = down(64, 128)
        self.down32 = down(128, 256)
        self.down16 = down(256, 512)
        self.bottom = down(512, 1024, 1)
        self.up32 = up(1536, 256)
        self.up64 = up(512, 128)
        self.up128 = up(256, 64)
        self.up256 = up(128, 2, final=True)
        # Match the first skip's spatial stride. Start with unit gain for every day.
        self.history = nn.Sequential(down(len(HISTORY), 32), nn.Conv3d(32, 64, 1))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)

    def forward(self, seq, video):
        a = self.down128(seq[:, ENV])
        b = self.down64(a) + video
        c = self.down32(b)
        d = self.down16(c)
        x = self.up32(torch.cat((d, self.bottom(d)), 1))
        x = self.up64(torch.cat((c, x), 1))
        x = self.up128(torch.cat((b, x), 1))
        skip = a * (1 + self.history(seq[:, HISTORY]).tanh())
        logits = self.up256(torch.cat((skip, x), 1)).mean(2)
        # sigmoid(fire - background) equals the two-class softmax fire probability.
        return logits[:, 1] - logits[:, 0]


def extend_input(layer, count):
    """Append zero-weight inputs without reinitializing the original A filters."""
    wider = type(layer)(layer.in_channels + count, layer.out_channels, layer.kernel_size,
                        padding=layer.padding)
    with torch.no_grad():
        wider.weight.zero_()
        wider.weight[:, :layer.in_channels].copy_(layer.weight)
        wider.bias.copy_(layer.bias)
    return wider


class JointModel(nn.Module):
    def __init__(self, vit_checkpoint, width, double_conv=False, extra_scale=False, reference3d=False,
                 direct_history=False, direct_maps=False, projection_init='std001'):
        super().__init__()
        self.vit = NightViT()
        self.vit.load_state_dict(torch.load(vit_checkpoint, map_location='cpu', weights_only=True)['model'])
        self.reference3d = reference3d
        if reference3d and (width != 64 or double_conv or extra_scale):
            raise ValueError('Reference 3D uses the fixed 64/128/256/512/1024 schedule')
        self.unet = ReferenceSpread3D() if reference3d else SpreadPyramid(width)
        self.image_projection = nn.Conv3d(64, 128, 1) if reference3d else nn.Conv2d(64, 4*width, 1)
        if projection_init in ('std001', 'std01'):
            nn.init.normal_(self.image_projection.weight, std=.001 if projection_init == 'std001' else .01)
        elif projection_init == 'xavier_normal':
            nn.init.xavier_normal_(self.image_projection.weight)
        elif projection_init == 'xavier_uniform':
            nn.init.xavier_uniform_(self.image_projection.weight)
        else:
            raise ValueError(f'Unknown projection initialization: {projection_init}')
        nn.init.zeros_(self.image_projection.bias)

        # Initialize shared weights first so they start identically across the depth arms.
        self.extra_scale = extra_scale
        u = self.unet
        self.direct_history, self.direct_maps = direct_history, direct_maps
        if direct_history or direct_maps:
            if width != 32 or double_conv or extra_scale or reference3d:
                raise ValueError('Direct inputs require the A_width32 architecture')
            if direct_history:
                u.full[0] = extend_input(u.full[0], len(HISTORY))
            if direct_maps:
                u.up256[0] = extend_input(u.up256[0], 2)
        if extra_scale:
            # Keep the same 128 channels at 64x64 and 32x32. Add the skip at 64x64.
            u.bottom = conv(4*width, 4*width, 3)
            u.up64 = conv(4*width, 4*width, 2)
        if double_conv:
            u.full = nn.Sequential(u.full, conv(width, width, 3))
            u.mid = nn.Sequential(u.mid, conv(2*width, 2*width, 3))
            u.deep = nn.Sequential(u.deep, conv(4*width, 4*width, 3))
            u.up128 = nn.Sequential(u.up128, conv(2*width, 2*width, 2))
            u.up256 = nn.Sequential(u.up256, conv(width, width, 2))
            if extra_scale:
                u.bottom = nn.Sequential(u.bottom, conv(4*width, 4*width, 3))
                u.up64 = nn.Sequential(u.up64, conv(4*width, 4*width, 2))

    def forward(self, images, local, auxiliary=False):
        # Keep event and stream identities independent. The ViT treats 2*B streams
        # as separate sequences, then the spread branch fuses each pair by channel.
        if images.ndim == 6:
            if not self.reference3d or images.shape[1] != 2 or local.shape[0] != images.shape[0]:
                raise ValueError('Batched inputs require paired E_ref3d streams and local maps')
            images = images.flatten(0, 1)
        batch = images.size(0) // 2
        streams, days, channels, height, width = images.shape
        flat = images.flatten(0,1)
        valid = F.max_pool2d(flat[:, -2:].amax(1,keepdim=True), 4).reshape(streams,days,64,64)>0
        z = self.vit.patch(flat).permute(0,2,3,1).reshape(streams,days,64,64,32)
        z = (z+self.vit.position+self.vit.day)*valid.unsqueeze(-1)
        for block in self.vit.blocks:
            # Limit the temporal attention batch (4096 spatial locations per stream).
            if streams <= 8:
                z = block(z, valid)
            else:
                z = torch.cat([block(a, m) for a, m in zip(z.split(8), valid.split(8))])

        seq = local.reshape(batch,4,21,height,width).transpose(1,2)
        if self.reference3d:
            # Two streams of 32 features per day, N,C,T,H,W = B,64,4,64,64.
            video = z.permute(0,4,1,2,3).reshape(batch,64,days,64,64)
            spread = self.unet(seq, self.image_projection(video))
        z = z[:, -1].permute(0,3,1,2)
        aux = []
        if auxiliary or self.direct_maps:
            hi = F.interpolate(z, size=(height,width), mode='bilinear', align_corners=False)
            inputs = torch.cat((hi,images[:,-1]),1)
            aux = [head(inputs[j::2])[:,0] for j,head in enumerate(self.vit.heads)]
        if not self.reference3d:
            # Current ViT probabilities from the final input day, never target masks.
            maps = torch.stack(aux, dim=1).sigmoid() if self.direct_maps else None
            spread = self.decode_2d(seq, z, height, width, maps)
        return spread, aux if auxiliary else []

    def decode_2d(self, seq, z, height, width, maps=None):
        u = self.unet
        channels = ENV + HISTORY if self.direct_history else ENV
        full = u.full(seq[:, channels])
        mid = u.mid(F.avg_pool3d(full, (1,2,2)))
        deep = u.deep(F.avg_pool3d(mid, (1,2,2)))
        merged = deep.mean(2) + self.image_projection(z.flatten(0,1).unsqueeze(0))
        if self.extra_scale:
            bottom = u.bottom(F.avg_pool3d(deep, (1,2,2))).mean(2)
            up64 = F.interpolate(bottom, size=merged.shape[-2:], mode='bilinear', align_corners=False)
            merged = u.up64(merged + up64)
        up = F.interpolate(merged, size=mid.shape[-2:], mode='bilinear', align_corners=False)
        decoded = u.up128(torch.cat((up,mid[:,:,-1]),1))
        skip = full[:,:,-1] * (1+u.history(seq[:,HISTORY]).squeeze(2).tanh())
        up = F.interpolate(decoded, size=(height,width), mode='bilinear', align_corners=False)
        inputs = (up, skip, maps) if maps is not None else (up, skip)
        return u.out(u.up256(torch.cat(inputs, 1)))[:,0]


class Samples(Forecasts):
    def __init__(self, rows, cache, spread_cache, device):
        super().__init__(rows, spread_cache, None, False)
        self.images = cache
        self.device = device
        with np.load(cache/'norm.npz') as z:
            self.mu = z['mu'][:,:,None,None]
            self.sd = z['sd'][:,:,None,None]

    def read(self, row, auxiliary):
        x, past, owner = self.inputs(row)
        spread = self.truth(row,past)
        days = np.empty((2,4,15,256,256), dtype='f4')
        labels = None
        for i in range(4):
            day = date.fromisoformat(row.first_input) + timedelta(days=i)
            with np.load(self.images/row.event/f'{day}.npz') as z:
                a = np.stack((z['AF'],z['BA'])).astype('f4')
                scaled = np.clip((a-self.mu)/self.sd,-12,12)
                days[:,i,:13] = np.where(np.isfinite(scaled), scaled, 0)
                days[:,i,13] = np.isfinite(a[:,0])
                days[:,i,14] = np.isfinite(a[:,11:13]).any(1)
                if auxiliary and i == 3:
                    labels = torch.from_numpy(np.unpackbits(z['labels'],axis=-1).astype(bool)).to(self.device)
        if str(day) != row.last_input: raise ValueError('ViT input dates do not match')
        return torch.from_numpy(days).to(self.device), x[:84].to(self.device), past, owner, spread, labels


@torch.inference_mode()
def evaluate(net, ds, role, ref, arm, threshold=None):
    net.eval()
    if threshold is not None:
        archived = pd.read_csv(ref/f'{role}_frames.csv', dtype={'event':str})
        gate = archived[archived.arm.eq('boundary_afba')].set_index(['event','date'],verify_integrity=True)
        if set(gate.index) != {(r.event,r.target_date) for r in ds.rows}:
            raise ValueError(f'Unpaired archived CNN baseline for {role}')
    rows, curves = [], {}
    for r in ds.rows:
        images, local, past, _, y, _ = ds.read(r, False)
        p = net(images,local)[0][0].sigmoid().cpu().numpy()
        if not np.isfinite(p).all(): raise ValueError('Nonfinite probability')
        y = y.numpy()
        ok = ~past.numpy()
        if threshold is None:
            tp = y.sum() - np.searchsorted(np.sort(p[y]), CUTS)
            fp = np.count_nonzero(ok & ~y) - np.searchsorted(np.sort(p[ok & ~y]),CUTS)
            union = y.sum()+fp
            curves.setdefault(r.event,[]).append(np.divide(tp,union,out=np.ones(len(tp)),where=union>0))
        else:
            old = gate.loc[(r.event,r.target_date)]
            if int(old.tp+old.fn) != y.sum(): raise ValueError('Different target')
            masks = {arm:ok & (p>=threshold),
                     arm+'_at_CNN_area':select_area(p,ok,int(old.tp+old.fp))}
            for name, pred in masks.items():
                rows.append((r.event,r.target_date,name,*counts(pred,y)))
    if threshold is None:
        scores = np.mean([np.mean(v,axis=0) for v in curves.values()],axis=0)
        ties = np.flatnonzero(scores == scores.max())
        idx = ties[np.argmin(abs(CUTS[ties]-.5))]
        return float(scores[idx]), float(CUTS[idx])
    return pd.DataFrame(rows, columns=['event','date','arm','tp','fp','fn'])


def read_batch(data, indices, device):
    samples = [data.read(data.rows[i], True) for i in indices]
    samples = [sample for sample in samples if not sample[2].all()]
    if not samples:
        return None
    if len(samples) == 1:
        images, local, past, owner, y, labels = samples[0]
        return images, local, (~past)[None].to(device), owner[None].to(device), y[None].to(device), labels[None]
    images, local, past, owner, y, labels = (torch.stack(col).to(device) for col in zip(*samples))
    return images, local, ~past, owner, y, labels


def window_losses(pred, aux, known, owner, y, labels):
    # Preserve the single-window Dice, boundary group and auxiliary label masks.
    # In particular, the same segment ID in two different fires must stay separate.
    primary, combined = [], []
    for i in range(len(y)):
        sl = slice(i, i+1)
        loss = objective(pred[sl], y[sl], known[sl]) + boundary_loss(pred[sl], owner[sl], y[sl])
        primary.append(loss)
        for task, logit in enumerate(aux):
            valid = labels[sl, 2+task]
            if valid.any():
                loss = loss + .25*objective(logit[sl], labels[sl, task], valid)
        combined.append(loss)
    return torch.stack(primary).mean(), torch.stack(combined).mean()


def fit(ds, ref, checkpoint, out, device, width, *, arm=None, batch_size=1, probe=False,
        max_epochs=EPOCHS, patience=0, continue_from=None, monitor=None, **options):
    torch.manual_seed(SEED)
    arm = arm or f'width{width}'
    out.mkdir(exist_ok=True)
    net = JointModel(checkpoint, width, **options).to(device)
    if monitor is not None:
        monitor(net, 'init', 0, 0)
    print(arm, 'trainable parameters', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW([{'params':net.vit.parameters(),'lr':1.e-5},
                             {'params':net.unet.parameters(),'lr':1.e-4},
                             {'params':net.image_projection.parameters(),'lr':1.e-4}])
    history = []
    best_state = None
    resume = out/'last.pt'
    if not resume.exists() and continue_from is not None:
        resume = continue_from/arm/'last.pt'
        if not resume.is_file():
            raise FileNotFoundError(resume)
    if not probe and resume.exists():
        ck = torch.load(resume, map_location='cpu', weights_only=True)
        history = ck['history']
        best_state = ck['best_state']
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        del ck
        print('Restored', resume, '| completed epochs', len(history), flush=True)
    if [h['epoch'] for h in history] != list(range(1,len(history)+1)) or len(history)>max_epochs:
        raise ValueError('Invalid checkpoint history')
    best_row = max(history, key=lambda h:h['macro'], default=None)
    best = best_row['macro'] if best_row else -1.
    best_epoch = best_row['epoch'] if best_row else 0
    print(arm, 'epoch limit', max_epochs, '| patience', patience or 'off', flush=True)
    for epoch in range(len(history)+1,max_epochs+1):
        if patience and len(history)-best_epoch >= patience:
            break
        net.train()
        order = torch.randperm(len(ds['train'].rows), generator=torch.Generator().manual_seed(SEED+epoch))
        running, seen, updates = 0., 0, 0
        batches = order.split(batch_size)
        print(arm, 'batch size', batch_size, 'batches per epoch', len(batches), flush=True)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for step,indices in enumerate(batches,1):
            opt.zero_grad(set_to_none=True)
            batch = read_batch(ds['train'], indices.tolist(), device)
            if batch is None:
                continue
            images, local, known, owner, y, labels = batch
            pred,aux = net(images,local,True)
            main_loss, loss = window_losses(pred, aux, known, owner, y, labels)
            if epoch==1 and updates==0:
                grad = torch.autograd.grad(main_loss,net.vit.patch.weight,retain_graph=True)[0].norm().item()
                if not 0 < grad < float('inf'): raise ValueError('Disconnected ViT')
                print('Verified spread-only gradient at ViT patch weights:',grad,flush=True)
            if not torch.isfinite(loss): raise ValueError(f'Invalid loss at training rows {indices.tolist()}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            updates += 1
            if monitor is not None and epoch == 1 and updates in (1, 10, 100):
                monitor(net, 'early', epoch, updates)
            running += loss.item()*len(y)
            seen += len(y)
            if updates in (1,10) or step%100==0 or step==len(batches) or probe:
                print(arm,'epoch',epoch,'step',step,'/',len(batches),'| windows',seen,
                      '| mean loss',round(running/seen,4),flush=True)
                if device == 'cuda':
                    print('Peak allocated / reserved GiB',
                          round(torch.cuda.max_memory_allocated()/2**30, 2),
                          round(torch.cuda.max_memory_reserved()/2**30, 2), flush=True)
            if probe:
                if updates == 1:
                    start = time.perf_counter()
                    warmup = seen
                if updates == 4:
                    print('Training-only probe, windows/s after warmup:',
                          round((seen-warmup)/(time.perf_counter()-start), 2), flush=True)
                    return
        if probe:
            raise ValueError('Probe requires four nonempty batches')
        if not updates:
            raise ValueError('No eligible training windows')
        if monitor is not None:
            monitor(net, 'epoch_end', epoch, updates)
        score,cut = evaluate(net,ds['val'],'val',ref,arm)
        history.append(dict(epoch=epoch,macro=score,threshold=cut))
        if score>best:
            best = score
            best_epoch = epoch
            best_state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        save(dict(model=net.state_dict(),opt=opt.state_dict(),history=history,best_state=best_state),out/'last.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(arm,'validation',history[-1], 'best epoch', best_epoch,
              'stale epochs', epoch-best_epoch, flush=True)
    if not (out/'history.json').exists():
        (out/'history.json').write_text(json.dumps(history,indent=2))
    selected = max(history,key=lambda h:h['macro'])
    if patience:
        reason = 'early stopping' if len(history)-best_epoch >= patience else 'epoch limit'
        print(arm, reason, len(history), '| best validation', selected, flush=True)
        (out/'stop.json').write_text(json.dumps(dict(reason=reason, completed=len(history),
            best=selected, patience=patience, max_epochs=max_epochs),indent=2))
    save(dict(model=best_state, **selected), out/'best.pt')
    return selected


def archived_width32(folder, role, cnn):
    """Use the previously scored width32 baseline on exactly the same event-days."""
    previous = pd.read_csv(folder/f'{role}_frames.csv', dtype={'event': str})
    key = ['event', 'date']
    cols = ['tp', 'fp', 'fn']
    reference = cnn.set_index(key, verify_integrity=True)[cols].sort_index()
    parts = []
    for arm in ('CNN_AFBA', 'width32', 'width32_at_CNN_area'):
        data = previous[previous.arm.eq(arm)].set_index(key, verify_integrity=True)[cols].sort_index()
        pd.testing.assert_index_equal(data.index, reference.index)
        np.testing.assert_array_equal(data.tp + data.fn, reference.tp + reference.fn)
        if arm == 'CNN_AFBA':
            pd.testing.assert_frame_equal(data, reference)
            continue
        if arm.endswith('_at_CNN_area'):
            np.testing.assert_array_equal(data.tp + data.fp, reference.tp + reference.fp)
        parts.append(data.reset_index().assign(arm='A_' + arm))
    return parts


def direct_comparisons(frames, out, role):
    """Verify per-day pairing and isolate each path with the other path on and off."""
    key = ['event', 'date']
    reference = frames[frames.arm.eq('CNN_AFBA')].set_index(key, verify_integrity=True).sort_index()
    for name, group in frames.groupby('arm'):
        current = group.set_index(key, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(current.index, reference.index)
        np.testing.assert_array_equal(current.tp + current.fn, reference.tp + reference.fn)
        if name.endswith('_at_CNN_area'):
            np.testing.assert_array_equal(current.tp + current.fp, reference.tp + reference.fp)
    summary = pd.read_csv(out/f'{role}_summary.csv').set_index(['cohort', 'arm'], verify_integrity=True)
    pairs = [('H_history','A_width32'), ('M_AFBA','A_width32'), ('HM_both','A_width32'),
             ('HM_both','H_history'), ('HM_both','M_AFBA')]
    rows = []
    for cohort in ('all','growth'):
        for mode, suffix in [('validation_cut',''), ('CNN_area','_at_CNN_area')]:
            for arm, base in pairs:
                delta = summary.loc[(cohort, arm+suffix)] - summary.loc[(cohort, base+suffix)]
                row = dict(cohort=cohort, mode=mode, arm=arm, reference=base)
                for col in ('macro','pooled','macro_f1','pooled_f1','tp','fp','fn'):
                    if col in ('tp','fp','fn'):
                        row['delta_'+col] = int(delta[col])
                    else:
                        row['delta_'+col+'_pp'] = 100 * delta[col]
                rows.append(row)
    changes = pd.DataFrame(rows)
    changes.to_csv(out/f'{role}_direct_deltas.csv', index=False)
    print('Direct inputs (arm minus reference)', changes.round(3).to_string(index=False),
          sep='\n', flush=True)


def check_parent(folder, expected):
    # Only the schedule may change. Keep the old run and its results read-only.
    previous = json.loads((folder/'config.json').read_text())
    if previous['script_sha256'] in (PREVIOUS_BATCH_SCRIPT, PREVIOUS_LONG_SCRIPT, PREVIOUS_WIDTHS_SCRIPT, DIRECT_SCRIPT):
        previous['script_sha256'] = expected['script_sha256']
    if previous != expected:
        raise ValueError(f"Parent must be a matching 20-epoch E_ref3d run with batch size {expected['batch_size']} (not a probe)")
    if not (folder/'E_ref3d/last.pt').is_file():
        raise FileNotFoundError(folder/'E_ref3d/last.pt')


def run(args):
    ref, cache, out = args.ref, args.vit_cache, args.output
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    config = json.loads((ref/'sources.json').read_text())
    clean = args.clean or Path(config['clean'])
    prep = args.prep or Path(config['prep'])
    cache = cache or clean/'cache'
    for path,key in [(clean/'best.pt','vit_sha256'),(clean/'split.csv','split_sha256'),
                     (prep/'code/assets/windows.csv.gz','window_sha256')]:
        if digest(path) != config[key]:
            raise ValueError(f'Input hash mismatch: {path}')
    windows = load_windows(ref,prep,clean)
    if not (cache/'norm.npz').is_file():
        raise FileNotFoundError(f'Clean ViT normalization missing: {cache}/norm.npz')
    roles = ('train',) if args.probe else ('train','val','test')
    for role in roles:
        missing = []
        for row in windows[role].itertuples():
            first = date.fromisoformat(row.first_input)
            paths = [cache/row.event/f'{first+timedelta(days=i)}.npz' for i in range(4)]
            paths += [prep/'cache'/row.event/f'{row.target_index-i:03d}.npz' for i in range(5)]
            missing.extend(str(p) for p in paths if not p.is_file())
            if missing: raise FileNotFoundError(f'Missing {role} input: {missing[0]}')
    spec = dict(seed=SEED, epochs=EPOCHS, widths=[16,32], source=config, script_sha256=digest(Path(__file__)),
                norm_sha256=digest(cache/'norm.npz'), manifests={name:digest(ref/f'{name}_windows.csv')
                for name in ('training','val','test')})
    if args.reference3d:
        spec.update(batch_size=args.batch_size, probe=args.probe)
    baseline = args.depth_baseline
    winners = {}
    models = {f'width{width}': dict(width=width) for width in spec['widths']}
    if baseline is not None:
        previous = json.loads((baseline/'config.json').read_text())
        for field in ('seed', 'epochs', 'widths', 'source', 'norm_sha256', 'manifests'):
            if previous[field] != spec[field]:
                raise ValueError(f'Incompatible width32 baseline: {field}')
        if previous['script_sha256'] not in (ORIGINAL_WIDTH_SCRIPT, PREVIOUS_DEPTH_SCRIPT, PREVIOUS_REF_SCRIPT, PREVIOUS_BATCH_SCRIPT, PREVIOUS_LONG_SCRIPT, PREVIOUS_WIDTHS_SCRIPT, DIRECT_SCRIPT, spec['script_sha256']):
            raise ValueError('Unrecognized width32 training script')
        selection = json.loads((baseline/'selection.json').read_text())
        winners['A_width32'] = selection['arms']['width32']
        models = ({'E_ref3d': dict(width=64, reference3d=True)} if args.reference3d else DEPTH_ARMS)
        if args.direct_inputs:
            models = DIRECT_ARMS
            spec.update(batch_size=1, direct_inputs=True)
            for role in ('val', 'test'):
                base = pd.read_csv(ref/f'{role}_frames.csv', dtype={'event': str})
                archived_width32(baseline, role, base[base.arm.eq('boundary_afba')])
                for label, path in [('cnn', ref), ('widths', baseline)]:
                    spec[f'{role}_{label}_sha256'] = digest(path/f'{role}_frames.csv')
        spec.pop('widths')
        spec.update(models=models, baseline=str(baseline.resolve()), baseline_choice=winners['A_width32'])
    record = out/'config.json'
    saved = json.loads(record.read_text()) if record.exists() else None
    parent = None
    if args.long_batch:
        # Validate A against its original 20-epoch setup before extending E.
        parent = args.continue_from or (saved or {}).get('continue_from')
        if parent:
            parent = Path(parent).resolve()
            if parent == out.resolve():
                raise ValueError('Choose a new directory for the extended run')
            if not (out/'E_ref3d/last.pt').exists():
                check_parent(parent, spec)
        spec.update(epochs=100, patience=15, continue_from=str(parent) if parent else None)
    if saved is not None:
        if saved['script_sha256'] in (PREVIOUS_BATCH_SCRIPT, PREVIOUS_LONG_SCRIPT, PREVIOUS_WIDTHS_SCRIPT, DIRECT_SCRIPT):
            saved['script_sha256'] = spec['script_sha256']
        if saved['script_sha256'] == PREVIOUS_REF_SCRIPT:
            if args.reference3d:
                saved.update(batch_size=1, probe=False)
            saved['script_sha256'] = spec['script_sha256']
        if ((baseline is None and saved['script_sha256'] == ORIGINAL_WIDTH_SCRIPT)
                or (not args.reference3d and saved['script_sha256'] == PREVIOUS_DEPTH_SCRIPT)):
            saved['script_sha256'] = spec['script_sha256']
        if saved != spec:
            raise ValueError('Resume configuration differs. Choose a new output directory.')
    else:
        record.write_text(json.dumps(spec,indent=2))
    ds = {role:Samples(windows[role],cache,prep/'cache',args.device) for role in roles}
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run inside a GPU allocation.')
    print('Device',torch.cuda.get_device_name(0) if args.device=='cuda' else args.device,
          '| train 102/1408, val 13/226, official 24/730',flush=True)
    for arm, options in models.items():
        winners[arm] = fit(ds, ref, clean/'best.pt', out/arm, args.device, arm=arm,
                           batch_size=args.batch_size, probe=args.probe, max_epochs=spec['epochs'],
                           patience=spec.get('patience',0), continue_from=parent,
                           **options)
    if args.probe:
        return
    chosen = max(winners,key=lambda arm:winners[arm]['macro'])
    (out/'selection.json').write_text(json.dumps(dict(selected_by_validation=chosen,arms=winners),indent=2))
    for role in ('val','test'):
        base = pd.read_csv(ref/f'{role}_frames.csv',dtype={'event':str})
        frames = [base[base.arm.eq('boundary_afba')].assign(arm='CNN_AFBA')]
        if baseline is not None:
            frames.extend(archived_width32(baseline, role, frames[0]))
        for arm, options in models.items():
            ck = torch.load(out/arm/'best.pt',map_location='cpu',weights_only=True)
            net = JointModel(clean/'best.pt', **options)
            net.load_state_dict(ck['model'])
            frames.append(evaluate(net.to(args.device),ds[role],role,ref,arm,ck['threshold']))
            del net
        frame = pd.concat(frames,ignore_index=True)
        report(frame,out,role)
        if args.direct_inputs:
            direct_comparisons(frame, out, role)
    print('Validation-selected model:',chosen,'| Results:',out,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ref',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu','mps'])
    parser.add_argument('--vit-cache',type=Path)
    parser.add_argument('--clean',type=Path)
    parser.add_argument('--prep',type=Path)
    parser.add_argument('--depth-baseline', type=Path, help='Completed widths run for the fixed-width depth experiment')
    parser.add_argument('--reference3d', action='store_true', help='Train only the full 3D reference-scale joint model')
    parser.add_argument('--direct-inputs', action='store_true',
                        help='A_width32 factorial comparison of direct boundary history and ViT probabilities')
    parser.add_argument('--batch-size', type=int, default=1, help='E_ref3d training windows per optimizer update')
    parser.add_argument('--probe', action='store_true', help='Four training batches only, no checkpoints or evaluation')
    schedule = parser.add_mutually_exclusive_group()
    for size in (32, 64):
        schedule.add_argument(f'--long{size}', dest='long_batch', action='store_const', const=size,
                              help=f'E_ref3d batch {size}, max 100 epochs, validation patience 15')
    parser.add_argument('--continue-from', type=Path, help='Source 20-epoch E batch-64 directory')
    args = parser.parse_args()
    if args.direct_inputs and (args.reference3d or args.depth_baseline is None):
        parser.error('--direct-inputs requires --depth-baseline and excludes --reference3d')
    if args.long_batch and (not args.reference3d or args.batch_size != args.long_batch or args.probe):
        parser.error(f'--long{args.long_batch} requires --reference3d --batch-size {args.long_batch} without --probe')
    if args.continue_from and not args.long_batch:
        parser.error('--continue-from requires --long32 or --long64')
    if not 1 <= args.batch_size <= 1408 or (args.probe and args.batch_size > 352):
        parser.error('Choose a positive batch size up to 1408 (352 for a four-batch probe)')
    if not args.reference3d and (args.batch_size != 1 or args.probe):
        parser.error('Batch and probe options require --reference3d')
    if args.reference3d and args.depth_baseline is None:
        parser.error('--reference3d requires --depth-baseline pointing to the completed widths run')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
