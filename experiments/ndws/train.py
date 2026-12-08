"""FireViBE adaptation for NDWS. No external observations or checkpoints."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ndws import ENV, read, records


def stats(ids):
    n, s, q = np.zeros((3, len(ENV)), dtype=np.float64)
    for item in ids:
        d = read(item)
        x = np.stack([d[k] for k in ENV]).astype("float64").reshape(len(ENV), -1)
        ok = np.isfinite(x)
        x[~ok] = 0
        n += ok.sum(1)
        s += x.sum(1)
        q += (x * x).sum(1)
    if (n == 0).any():
        raise ValueError("No valid training values")
    mean = s / n
    return np.stack((mean, np.sqrt(np.maximum(q / n - mean**2, 1e-8)))).astype(
        "float32"
    )[:, :, None, None]


def inputs(d, st):
    e = np.stack([d[k] for k in ENV])
    e = np.where(np.isfinite(e), (e - st[0]) / st[1], 0).clip(-6, 6)
    prev = d["PrevFireMask"]
    active = prev == 1
    dist = distance_transform_edt(~active) if active.any() else np.full_like(prev, 16)
    # Derived exclusively from t. Unknown is preserved as -1 in the input mask.
    proximity = (
        np.where(prev < 0, 0, np.exp(-dist / 4))
        if active.any()
        else np.zeros_like(prev)
    )
    return np.concatenate((e, prev[None])).astype("float32"), proximity[None].astype(
        "float32"
    )


class Tiles(Dataset):
    def __init__(self, ids, st):
        self.ids, self.st = ids, st

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = read(self.ids[i])
        return *inputs(d, self.st), d["FireMask"].copy()


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.GroupNorm(8, b),
        nn.GELU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(8, b),
        nn.GELU(),
    )


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(12, 32, 4, 4)
        self.position = nn.Parameter(torch.randn(1, 256, 32) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, 0.1, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ],
            nn.LayerNorm(32),
        )
        self.head = nn.Sequential(
            nn.Conv2d(44, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 2, 1)
        )

    def forward(self, x):
        h = self.blocks(self.patch(x).flatten(2).transpose(1, 2) + self.position)
        z = h.transpose(1, 2).reshape(len(x), 32, 16, 16)
        return z, self.head(torch.cat((up(z, 4), x), 1))


def up(x, factor=2):
    return F.interpolate(x, scale_factor=factor, mode="bilinear", align_corners=False)


class FireViBE(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.enc = conv(12, 32)
        self.mid = conv(32, 64)
        self.deep = conv(64, 128)
        self.half_up = conv(192, 64)
        self.out = nn.Conv2d(32, 1, 1)
        self.vit = ViT() if arm in ("vit", "both") else None
        self.project = nn.Conv2d(32, 128, 1) if self.vit else None
        self.high = conv(98 if self.vit else 96, 32)
        self.gate = (
            nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 32, 1)
            )
            if arm in ("gate", "both")
            else None
        )
        if self.gate:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x, b):
        s = self.enc(x)
        m = self.mid(F.avg_pool2d(s, 2))
        z = self.deep(F.avg_pool2d(m, 2))
        aux = None
        if self.vit:
            v, aux = self.vit(x)
            z = z + self.project(v)
        if self.gate:
            s = s * (1 + self.gate(b).tanh())
        pieces = [up(self.half_up(torch.cat((up(z), m), 1))), s]
        if aux is not None:
            pieces.append(
                aux.sigmoid() * torch.stack((x[:, 11] == 1, x[:, 11] == 0), 1)
            )
        return self.out(self.high(torch.cat(pieces, 1)))[:, 0], aux


def loss(logits, y, mask):
    t = (y == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    p = logits.sigmoid() * mask
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * mask).sum() + 1)
    return (bce * mask).sum() / mask.sum().clamp_min(1) + dice


def aux_loss(a, x, y):
    # Conditional heads: persistence if t=1, new active detection if t=0.
    return (
        sum(loss(a[:, i], y, (y >= 0) & (x[:, 11] == v)) for i, v in enumerate((1, 0)))
        / 2
    )


def step(model, batch, pre):
    x, b, y = batch
    if pre:
        return aux_loss(model.vit(x)[1], x, y)
    out, a = model(x, b)
    return loss(out, y, y >= 0) + (0 if a is None else 0.25 * aux_loss(a, x, y))


def move(batch, device):
    return [v.to(device) for v in batch]


@torch.no_grad()
def score(net, loader, device, pre):
    net.eval()
    labels, scores, previous = [], [], []
    for batch in loader:
        x, b, y = move(batch, device)
        ok = y >= 0
        if pre:
            ok = ok & (x[:, 11] >= 0)
            a = net.vit(x)[1]
            out = torch.where(x[:, 11] == 1, a[:, 0], a[:, 1])
        else:
            out = net(x, b)[0]
        labels.append(y[ok].cpu().numpy().astype("uint8"))
        scores.append(out[ok].sigmoid().cpu().numpy())
        previous.append(x[:, 11][ok].cpu().numpy().astype("int8"))
    return tuple(np.concatenate(z) for z in (labels, scores, previous))


def metrics(y, p, cut):
    pred = p >= cut
    tp = int(y[pred].sum())
    fp = int(pred.sum()) - tp
    fn = int(y.sum()) - tp
    return dict(
        threshold=float(cut),
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        iou=tp / max(tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
    )


FUSION_ARMS = ("vit_only", "latent_only", "prob_only")


class SinglePath(FireViBE):
    """Keep the original pretraining weights and physically remove unused layers."""

    def __init__(self, arm, checkpoint):
        super().__init__("vit")
        self.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        self.arm = arm
        if arm == "vit_only":
            for name in ("enc", "mid", "deep", "half_up", "out", "high"):
                delattr(self, name)
        if arm != "latent_only":
            self.project = None
        else:
            # The two probability channels were appended last in FireViBE.forward.
            first = self.high[0]
            first.weight = nn.Parameter(first.weight[:, :96].detach().clone())
            first.in_channels = 96

    def forward(self, x, b):
        v, aux = self.vit(x)
        if self.arm == "vit_only":
            prev = x[:, 11]
            # No known state at t: marginalize with equal weights in probability space.
            avg = torch.logsumexp(F.logsigmoid(aux), 1) - torch.logsumexp(
                F.logsigmoid(-aux), 1
            )
            return (
                torch.where(
                    prev == 1, aux[:, 0], torch.where(prev == 0, aux[:, 1], avg)
                ),
                aux,
            )
        s = self.enc(x)
        m = self.mid(F.avg_pool2d(s, 2))
        z = self.deep(F.avg_pool2d(m, 2))
        if self.project is not None:
            z = z + self.project(v)
        pieces = [up(self.half_up(torch.cat((up(z), m), 1))), s]
        if self.arm == "prob_only":
            pieces.append(
                aux.sigmoid() * torch.stack((x[:, 11] == 1, x[:, 11] == 0), 1)
            )
        return self.out(self.high(torch.cat(pieces, 1)))[:, 0], aux


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--arm", choices=["unet", "gate", "vit", "both", *FUSION_ARMS], default="both"
    )
    p.add_argument("--out", type=Path, default=Path("ndws_runs"))
    p.add_argument("--seed", type=int, default=4211)
    p.add_argument("--pretrain", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Short training and validation, no test evaluation",
    )
    p.add_argument(
        "--from-vit", type=Path, help="Original vit-SEED directory for fusion controls"
    )
    p.add_argument("--recover-from", type=Path)
    a = p.parse_args()
    if a.recover_from and not a.from_vit:
        p.error("Recovery is for fusion controls only")
    if (a.arm in FUSION_ARMS) != (a.from_vit is not None):
        p.error("Supply --from-vit exactly for the three fusion controls")
    if a.epochs < 1 or a.pretrain < 0:
        p.error("Invalid epoch count")
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = {s: records(a.data, s) for s in ["train", "eval", "test"]}
    if a.smoke:
        ids.update(train=ids["train"][:64], eval=ids["eval"][:16])
    print(a.arm, device, {k: len(v) for k, v in ids.items()}, flush=True)
    st = stats(ids["train"][:32] if a.check else ids["train"])

    def loader(split):
        return DataLoader(
            Tiles(ids[split], st),
            batch_size=a.batch,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(a.seed),
            num_workers=a.workers,
        )

    if a.from_vit:
        if not a.check:
            np.testing.assert_array_equal(st, np.load(a.from_vit / "stats.npy"))
        net = SinglePath(a.arm, a.from_vit / "pretrain.pt").to(device)
        print("Loaded validation-selected pretraining", a.from_vit, flush=True)
    else:
        net = FireViBE(a.arm).to(device)
    print("parameters", sum(v.numel() for v in net.parameters()))
    if a.check:
        d = read(ids["train"][0])
        swapped = dict(d, FireMask=1 - d["FireMask"])
        for original, changed in zip(inputs(d, st), inputs(swapped, st)):
            np.testing.assert_array_equal(original, changed)
        batch = move(next(iter(loader("train"))), device)
        if a.from_vit:
            # Isolate the main forecast gradient from auxiliary supervision.
            x, b, y = batch
            out, aux = net(x, b)
            grad = torch.autograd.grad(loss(out, y, y >= 0), aux, allow_unused=True)[0]
            if a.arm == "latent_only":
                assert grad is None and net.high[0].in_channels == 96
            else:
                assert grad is not None and grad.abs().sum() > 0
                assert net.project is None
            if a.arm == "vit_only":
                assert all(k.startswith("vit.") for k in net.state_dict())
                unknown = x[:, 11] < 0
                torch.testing.assert_close(
                    out.sigmoid()[unknown], aux.sigmoid().mean(1)[unknown]
                )
            assert net.gate is None
            print("PASS forecast path", a.arm)
        for pre in [True, False] if net.vit else [False]:
            net.zero_grad(set_to_none=True)
            value = step(net, batch, pre)
            value.backward()
            assert torch.isfinite(value) and all(
                v.grad is None or torch.isfinite(v.grad).all() for v in net.parameters()
            )
            if net.vit:
                assert net.vit.patch.weight.grad.abs().sum() > 0
            if not pre:
                if a.arm != "vit_only":
                    assert net.out.weight.grad.abs().sum() > 0
                if net.project is not None:
                    assert net.project.weight.grad.abs().sum() > 0
                if net.gate:
                    assert net.gate[-1].weight.grad.abs().sum() > 0
            print("PASS", "pretrain" if pre else "forecast", float(value.detach()))
        return
    root = a.out / ("smoke" if a.smoke else "train") / f"{a.arm}-{a.seed}"
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    np.save(root / "stats.npy", st)
    val = loader("eval")
    for pre, epochs in [(True, a.pretrain), (False, a.epochs)]:
        if not epochs or (pre and (net.vit is None or a.from_vit)):
            continue
        tag = "pretrain" if pre else "forecast"
        # Reset the sampler so pretraining does not shift forecast minibatches.
        train = loader("train")
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        best = -1
        start = 1
        if a.recover_from:
            from recovery import plan, restore
            import shutil

            old = a.recover_from / root.parent.name / root.name
            action, n = plan(old, a.arm, vars(a), a.from_vit, a.data, a.smoke)
            print("Recovery", action, "saved epochs", n, flush=True)
            if action == "resume":
                start, selected = restore(old, root, net, opt, train, val, device)
                best, threshold = selected["val_ap"], selected["threshold"]
            elif action in ("evaluate", "reuse"):
                for name in ("forecast.pt", "selection.json", "history.jsonl"):
                    shutil.copy2(old / name, root / name)
                threshold = json.loads((root / "selection.json").read_text())[
                    "threshold"
                ]
                start = epochs + 1
        for epoch in range(start, (1 if a.smoke else epochs) + 1):
            net.train()
            total = 0.0
            for i, batch in enumerate(train, 1):
                if i == 1 or i % 250 == 0:
                    print(
                        a.arm,
                        tag,
                        "epoch",
                        epoch,
                        "step",
                        i,
                        "/",
                        len(train),
                        flush=True,
                    )
                opt.zero_grad(set_to_none=True)
                value = step(net, move(batch, device), pre)
                if not torch.isfinite(value):
                    raise ValueError("Nonfinite loss")
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total += value.detach().item()
            y, pred, _ = score(net, val, device, pre)
            ap = float(average_precision_score(y, pred))
            row = dict(stage=tag, epoch=epoch, loss=total / len(train), val_ap=ap)
            print(row, flush=True)
            with (root / "history.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if ap > best:
                best = ap
                torch.save(net.state_dict(), root / (tag + ".pt"))
                if not pre:
                    pr, re, cut = precision_recall_curve(y, pred)
                    threshold = float(
                        cut[np.argmax((2 * pr * re / (pr + re + 1e-12))[:-1])]
                    )
                    (root / "selection.json").write_text(
                        json.dumps(dict(**row, threshold=threshold), indent=2)
                    )
            if a.from_vit:
                from recovery import save_epoch

                save_epoch(root, net, opt, train, val, a.arm, a.seed, device, epoch)
        net.load_state_dict(
            torch.load(root / (tag + ".pt"), map_location=device, weights_only=True)
        )
    if a.smoke:
        print("Smoke validation only. Test skipped.")
    y, pred, prev = score(net, val if a.smoke else loader("test"), device, False)
    results = {}
    for name, ok in [
        ("all", prev >= -1),
        ("new_active", prev == 0),
        ("persistent", prev == 1),
    ]:
        precision, recall, _ = precision_recall_curve(y[ok], pred[ok])
        results[name] = dict(
            pr_auc_trapezoid=float(auc(recall, precision)),
            ap=float(average_precision_score(y[ok], pred[ok])),
            fixed=metrics(y[ok], pred[ok], 0.5),
            validation_cut=metrics(y[ok], pred[ok], threshold),
        )
    (root / ("smoke_val.json" if a.smoke else "test.json")).write_text(
        json.dumps(results, indent=2)
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
