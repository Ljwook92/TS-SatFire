"""Separate TS2 AF and BA ViTs. Prior/current labels are supervision only."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spacetime_vit"))
from run import save
from window_run import Windows
from last_day import target_dates
from night_model import NightViT

# Every condition has the same head and stem. Off channels are zero.
ARMS = {
    "AF_base": ("AF", False, False),
    "AF_raw": ("AF", True, False),
    "AF_aux": ("AF", False, True),
    "AF_raw_aux": ("AF", True, True),
    "BA_aux": ("BA", False, True),
}


class TaskViT(NightViT):
    def __init__(self, ts=2):
        super().__init__(ts=ts, input_channels=18)
        self.output = nn.Sequential(self.heads[0][0], nn.GELU(), nn.Conv2d(16, 2, 1))
        del self.heads

    def forward(self, x):
        b, t, _, h, w = x.shape
        return self.output(self.decoder_features(x)).reshape(b, t, 2, h, w)


def prepare_extra(raw, cache, extra, meta):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    from rasterio.windows import Window
    from prepare import bands

    moments = np.zeros((3, 3), dtype=np.float64)
    audit = []
    for event, group in meta.groupby("event"):
        grid = json.loads((cache / event / "grid.json").read_text())
        georef = Affine(*grid["affine"]), CRS.from_wkt(grid["crs"])
        accum = np.zeros((256, 256), bool)
        all_known = np.ones_like(accum)
        (extra / event).mkdir(parents=True, exist_ok=True)
        for r in group.sort_values("date").itertuples():
            file = raw / event / "VIIRS_Day" / f"{r.date}_VIIRS_Day.tif"
            with rasterio.open(file) as ds:
                w = (
                    Window(ds.width // 2 - 128, ds.height // 2 - 128, 256, 256)
                    if r.role == "test_af"
                    else Window(128, 128, 256, 256)
                )
                a = bands(ds, w, georef)
            spec = a[[1, 2, 5]]

            # Official clean test masks stay in Windows; do not derive auxiliary test targets.
            support = np.zeros_like(accum)
            perim = np.zeros_like(accum)
            background = np.zeros_like(accum)
            if r.role in ("train", "val"):
                with np.load(cache / r.file) as z:
                    labels = np.unpackbits(z["labels"], axis=-1).astype(bool)
                accum |= labels[0]
                all_known &= labels[2]
                p = a[7] if len(a) > 7 else np.full_like(a[0], np.nan)
                perim = np.isfinite(p) & (p > 0)
                # Perimeter rasters may only contain positive polygon IDs and NaN.
                # For positive-only perimeters, use observed background from the existing
                # cumulative training mask. Absence of a daily polygon alone is insufficient.
                support = np.isfinite(p) & (p >= 0)
                if perim.any():
                    background = np.isnan(p) & labels[2] & labels[3] & ~labels[1]
                    support |= background
            if r.role == "train":
                x = spec[:, ::8, ::8].astype("f8")
                x[~np.isfinite(x)] = np.nan
                moments += np.stack(
                    [np.isfinite(x).sum((1, 2)), np.nansum(x, (1, 2)), np.nansum(x * x, (1, 2))]
                )
            masks = [accum, accum | all_known, perim, support]
            np.savez(extra / r.file, raw3=spec.astype("f4"), masks=np.packbits(masks, axis=-1))
            audit.append(
                (
                    event,
                    r.date,
                    r.role,
                    int(accum.sum()),
                    int(perim.sum()),
                    int(support.sum()),
                    int(background.sum()),
                )
            )
    if (moments[0] == 0).any():
        raise ValueError("Unobserved training spectral band")
    mu = moments[1] / moments[0]
    sd = np.sqrt(np.maximum(moments[2] / moments[0] - mu**2, 1e-8))
    counts = pd.DataFrame(
        audit,
        columns=["event", "date", "role", "cum_af", "perimeter", "perimeter_known", "cache_background"],
    )
    counts.to_csv(extra / "audit.csv", index=False)
    for role in ("train", "val"):
        part = counts[counts.role == role]
        if not (0 < part.perimeter.sum() < part.perimeter_known.sum()):
            raise ValueError(f"Missing positive or background BA supervision in {role}")
    np.savez(extra / "norm.npz", mu=mu.astype("f4"), sd=sd.astype("f4"))


class Images(Windows):
    def __init__(self, cache, extra, role, arm, protocol, ts=2):
        super().__init__(cache, [role], protocol, ts=ts)
        self.task, self.raw3, _ = ARMS[arm]
        self.extra, self.role = extra, role
        with np.load(extra / "norm.npz") as z:
            self.raw_mu, self.raw_sd = z["mu"][:, None, None], z["sd"][:, None, None]

    def __getitem__(self, i):
        base, labels, event, _, days = super().__getitem__(i)
        j = int(self.task == "BA")
        source = base[j]
        pixels = torch.zeros(len(source), 18, 256, 256)
        pixels[:, :13] = source[:, :13]
        pixels[:, -2:] = source[:, -2:]
        y = torch.zeros(len(source), 2, 256, 256, dtype=torch.bool)
        known = torch.zeros_like(y)
        y[:, 0], known[:, 0] = labels[j], labels[j + 2]
        for t, row in enumerate(self.windows[i][2]):
            if row is None:
                continue
            with np.load(self.extra / row.file) as z:
                masks = torch.from_numpy(np.unpackbits(z["masks"], axis=-1).astype(bool))
                if self.raw3:
                    scaled = (z["raw3"] - self.raw_mu) / self.raw_sd
                    pixels[t, 13:16] = torch.from_numpy(
                        np.where(np.isfinite(scaled), scaled.clip(-12, 12), 0)
                    )
            if self.role in ("train", "val"):
                y[t, 1], known[t, 1] = masks[:2]
                if j == 1:
                    y[t, 0], known[t, 0] = masks[2:]
        return pixels, y, known, event, days


def dice_loss(logits, y, known, aux):
    # Per sample/output, reduce jointly across the window's dates and pixels.
    channels = 2 if aux else 1
    p = logits[:, :, :channels].float().sigmoid()
    k = known[:, :, :channels]
    target = y[:, :, :channels] & k
    axes = (1, 3, 4)
    use = k.any(dim=1).flatten(2).any(dim=2)
    if not use.any():
        return None
    dice = (2 * (p * target).sum(axes) + 1e-5) / ((p * k).sum(axes) + target.sum(axes) + 1e-5)
    return 1 - dice[use].mean()


def loader(data, batch, shuffle=False, seed=0):
    return DataLoader(
        data, batch_size=batch, shuffle=shuffle, generator=torch.Generator().manual_seed(seed)
    )


def ratio_table(frame):
    tp, fp, fn = (frame[c] for c in ("tp", "fp", "fn"))
    return (tp / (tp + fp + fn)).fillna(1), (2 * tp / (2 * tp + fp + fn)).fillna(1)


@torch.inference_mode()
def evaluate(model, data, device, batch, last=False):
    model.eval()
    rows = []
    for x, y, k, events, days in loader(data, batch):
        logits = model(x.to(device))[:, :, 0]
        if not logits.isfinite().all():
            raise ValueError("Nonfinite primary output")
        pred = logits.cpu() >= 0
        foreground = (y[:, :, 0] & k[:, :, 0]).float()
        touches_foreground = nn.functional.max_pool2d(foreground, 3, stride=1, padding=1).bool()
        for n, event in enumerate(events):
            for t in [1] if last else range(2):
                if not days[t][n]:
                    continue
                a, b, m = pred[n, t], y[n, t, 0], k[n, t, 0]
                rows.append(
                    (
                        event,
                        days[0][n],
                        days[1][n],
                        t,
                        days[t][n],
                        int(m.sum()),
                        int((a & b & m).sum()),
                        int((a & ~b & m).sum()),
                        int((~a & b & m).sum()),
                        int((a & ~b & m & touches_foreground[n, t]).sum()),
                    )
                )
    f = pd.DataFrame(rows, columns="event start end slot date known tp fp fn fp_touching".split())
    f["iou"], f["f1"] = ratio_table(f)
    return f


def fit(model, train, val, folder, aux, args):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ck_path = folder / "last.pt"
    history, best, weights = [], float("inf"), None
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=args.device, weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best, weights = ck["history"], ck["best"], ck["weights"]
    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(9300 + epoch)
        steps = 0
        for x, y, k, *_ in loader(train, args.batch, True, 8300 + epoch):
            if not k[:, :, 0].any() and not (aux and k[:, :, 1].any()):
                continue
            # Spatial transforms are shared by every frame, target and validity mask.
            for axis in (-2, -1):
                if torch.rand((), generator=gen) < 0.5:
                    x, y, k = (v.flip([axis]) for v in (x, y, k))
            turns = int(torch.randint(4, (), generator=gen))
            x, y, k = (v.rot90(turns, (-2, -1)).to(args.device) for v in (x, y, k))
            optimizer.zero_grad(set_to_none=True)
            loss = dice_loss(model(x), y, k, aux)
            if not loss.isfinite():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            steps += 1
        if not steps:
            raise ValueError("No supervised training batches")
        model.eval()
        total, weight = 0.0, 0
        with torch.inference_mode():
            for x, y, k, *_ in loader(val, args.batch):
                # Select on the primary task only for comparable auxiliary ablations.
                loss = dice_loss(model(x.to(args.device)), y.to(args.device), k.to(args.device), False)
                if loss is not None:
                    valid = int(k[:, :, 0].flatten(1).any(1).sum())
                    total += loss.item() * valid
                    weight += valid
        if not weight or not np.isfinite(total):
            raise ValueError("No finite validation loss")
        score = total / weight
        if score < best:
            best = score
            weights = {key: v.detach().cpu().clone() for key, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, primary_val_dice_loss=score))
        save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                weights=weights,
                best=best,
                history=history,
            ),
            ck_path,
        )
        print(folder.name, history[-1], flush=True)
    model.load_state_dict(weights)
    save(
        dict(model=weights, epoch=min(history, key=lambda h: h["primary_val_dice_loss"])["epoch"]),
        folder / "best.pt",
    )
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)


def summary(f):
    tp, fp, fn = f[["tp", "fp", "fn"]].sum()
    events = f.groupby("event")[["iou", "f1"]].mean()
    return dict(
        fp_touching=int(f.fp_touching.sum()),
        events=len(events),
        slots=len(f),
        macro_iou=events.iou.mean(),
        macro_f1=events.f1.mean(),
        pooled_iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        pooled_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "raw", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.0003)
    args = ap.parse_args()
    args.device = "cuda"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    cache = args.clean / "cache"
    meta = pd.read_csv(cache / "manifest.csv", dtype={"event": str})
    split = pd.read_csv(args.clean / "split.csv", dtype=str)
    active = split[split.role != "excluded"].copy()
    active["part"] = active.role.replace({"test_af": "test", "test_ba": "test"})
    if (
        active.groupby("component").part.nunique().max() != 1
        or meta.duplicated(["event", "date"]).any()
    ):
        raise ValueError("Split overlap or duplicate date")
    if (
        set(zip(meta.event, meta.role)) != set(zip(active.event, active.role))
        or not active.event.is_unique
    ):
        raise ValueError("Unexpected clean manifest")
    keys = target_dates(meta)
    if keys.groupby("task").size().to_dict() != {"AF": 85, "BA": 699}:
        raise ValueError("Unexpected last-day targets")
    out = args.out
    out.mkdir(exist_ok=True)
    settings = dict(
        clean=str(args.clean.resolve()),
        raw=str(args.raw.resolve()),
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
    )
    cfg = out / "settings.json"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise ValueError("Run settings differ")
    cfg.write_text(json.dumps(settings, indent=2))
    extra = out / "extra"
    extra.mkdir(exist_ok=True)
    if not (extra / "ready").exists():
        prepare_extra(args.raw, cache, extra, meta)
        (extra / "ready").touch()
    results = []
    af_keys = {}
    for arm, (task, _, aux) in ARMS.items():
        folder = out / arm
        folder.mkdir(exist_ok=True)
        torch.manual_seed(4211)
        model = TaskViT().to(args.device)

        def data(role, protocol):
            return Images(cache, extra, role, arm, protocol)

        fit(model, data("train", "train"), data("val", "paper"), folder, aux, args)
        role = "test_" + task.lower()
        for protocol in ("paper", "last_day"):
            ds = data(role, "paper" if protocol == "paper" else "dense")
            if protocol == "last_day":
                pairs = set(
                    keys.loc[keys.task == task, ["event", "date"]].itertuples(index=False, name=None)
                )
                ds.windows = [w for w in ds.windows if (w[0], w[2][-1].date) in pairs]
            f = evaluate(model, ds, args.device, args.batch, protocol == "last_day")
            if f.event.nunique() != {"AF": 17, "BA": 24}[task]:
                raise ValueError("Incomplete test events")
            if protocol == "last_day" and (len(f) != len(pairs) or set(zip(f.event, f.date)) != pairs):
                raise ValueError("Incomplete last-day targets")
            if task == "AF":
                # Compare at identical dates, slots, pixel masks and foreground counts.
                identity = f[["event", "start", "end", "slot", "date", "known"]].assign(
                    truth=f.tp + f.fn
                )
                if protocol in af_keys:
                    pd.testing.assert_frame_equal(af_keys[protocol], identity)
                else:
                    af_keys[protocol] = identity
            f.to_csv(folder / f"{protocol}_frames.csv", index=False)
            results.append(dict(arm=arm, protocol=protocol, **summary(f)))
        table = pd.DataFrame(results)
        for metric in ("iou", "f1"):
            table[metric.upper() + " macro (pooled)"] = [
                f"{m:.2%} ({p:.2%})"
                for m, p in zip(table["macro_" + metric], table["pooled_" + metric])
            ]
        table.to_csv(out / "summary.tmp", index=False)
        os.replace(out / "summary.tmp", out / "summary.csv")
        print(
            table[
                [
                    "arm",
                    "protocol",
                    "events",
                    "slots",
                    "IOU macro (pooled)",
                    "F1 macro (pooled)",
                    "fp",
                    "fn",
                ]
            ].to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
