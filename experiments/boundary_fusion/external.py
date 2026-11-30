"""Adapt TS-SatFire weights to the native Next Day Wildfire Spread TFRecords."""

import argparse
import json
import hashlib
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "spacetime_vit"))
from model import SpaceTimeBlock
from run import save

ENV = (
    "elevation",
    "th",
    "vs",
    "tmmn",
    "tmmx",
    "sph",
    "pr",
    "pdsi",
    "NDVI",
    "population",
    "erc",
)


def varint(buf, i):
    value = 0
    for shift in range(0, 70, 7):
        n = buf[i]
        i += 1
        value |= (n & 127) << shift
        if n < 128:
            return value, i
    raise ValueError("Invalid protobuf varint")


def parts(buf):
    i = 0
    while i < len(buf):
        key, i = varint(buf, i)
        n, i = varint(buf, i)
        if key % 8 != 2 or i + n > len(buf):
            raise ValueError("Unexpected Example field")
        yield key // 8, buf[i : i + n]
        i += n


def decode(buf):
    arrays = {}
    for _, entry in parts(dict(parts(memoryview(buf)))[1]):
        item = dict(parts(entry))
        key = bytes(item[1]).decode()
        packed = dict(parts(dict(parts(item[2]))[2]))[1]
        arrays[key] = np.frombuffer(packed, "<f4").reshape(64, 64)
    if set(arrays) != set(ENV) | {"PrevFireMask", "FireMask"}:
        raise ValueError("Unexpected NDWS schema")
    return arrays


class Tiles(Dataset):
    def __init__(self, root, split, stats=None):
        self.records = []
        self.stats = stats
        for file in sorted(root.glob(f"next_day_wildfire_spread_{split}_*.tfrecord")):
            end = file.stat().st_size
            with file.open("rb") as f:
                while f.tell() < end:
                    length, _ = struct.unpack("<QI", f.read(12))
                    if not 0 < length <= end - f.tell() - 4:
                        raise ValueError(f"Truncated record: {file}")
                    self.records.append((file, f.tell(), length))
                    f.seek(length + 4, 1)
        if not self.records:
            raise ValueError(f"No records in {root} for {split}")

    def __len__(self):
        return len(self.records)

    def raw(self, i):
        path, offset, n = self.records[i]
        with path.open("rb") as f:
            f.seek(offset)
            return decode(f.read(n))

    def __getitem__(self, i):
        a = self.raw(i)
        env = environment(a)
        mu, sd = self.stats
        env = np.nan_to_num(np.clip((env - mu) / sd, -8, 8)).astype("f4")
        prev, fire = a["PrevFireMask"], a["FireMask"]
        if not np.isin(prev, [-1, 0, 1]).all() or not np.isin(fire, [-1, 0, 1]).all():
            raise ValueError("Invalid fire mask encoding")
        active = prev == 1
        dist = (
            distance_transform_edt(~active)
            if active.any()
            else np.full(active.shape, 90.0)
        )
        h = np.stack([active, prev >= 0, np.log1p(dist) / 4]).astype("f4")
        return env, h, fire == 1, fire >= 0, prev == 0


def environment(a):
    # Encode wind direction circularly.
    angles = np.deg2rad(a["th"])
    return np.stack([a[k] for k in ENV if k != "th"] + [np.sin(angles), np.cos(angles)])


def normalize(train):
    n = s = ss = 0
    for i in range(len(train)):
        x = environment(train.raw(i)).astype("f8")
        ok = np.isfinite(x)
        x = np.where(ok, x, 0)
        n = n + ok.sum((1, 2))
        s = s + x.sum((1, 2))
        ss = ss + (x * x).sum((1, 2))
    if np.any(n == 0):
        raise ValueError("Empty training channel")
    mu = s / n
    return tuple(
        x.astype("f4")[:, None, None]
        for x in (mu, np.sqrt(np.maximum(ss / n - mu**2, 1e-8)))
    )


class Adapted(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        self.patch = nn.Conv2d(15, 32, 4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 1, 16, 16, 32))
        self.blocks = nn.ModuleList(SpaceTimeBlock(32, s) for s in (0, 4))
        self.visual = nn.Conv2d(32, 24, 3, padding=1)
        self.environment = nn.Conv2d(12, 24, 1)
        self.history = nn.Conv2d(3, 24, 3, padding=1)
        self.out = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def transfer(self, vit, head):
        # New modality stems and task-specific final classifier retain fresh initialization.
        self.blocks.load_state_dict(
            {k[7:]: v for k, v in vit.items() if k.startswith("blocks.")}
        )
        self.out[1].load_state_dict(
            {k[6:]: v for k, v in head.items() if k.startswith("out.1.")}
        )

    def forward(self, env, h):
        x = self.patch(torch.cat((env, h), 1)).permute(0, 2, 3, 1)[:, None] + self.pos
        mask = torch.ones(x.shape[:-1], device=x.device, dtype=torch.bool)
        for block in self.blocks:
            x = block(x, mask)
        visual = self.visual(
            F.interpolate(
                x[:, 0].permute(0, 3, 1, 2),
                size=h.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        hist = self.history(h)
        if self.gated:
            visual = visual * (1 + torch.tanh(hist))
        return self.out(visual + hist + self.environment(env))[:, 0]


@torch.no_grad()
def score(model, ds, device):
    counts = np.zeros((2, 3), dtype="int64")
    model.eval()
    for env, h, y, valid, off in DataLoader(ds, batch_size=32):
        pred = model(env.to(device), h.to(device)).cpu() >= 0
        for i, mask in enumerate((valid, valid & off)):
            counts[i] += [
                int((pred & y & mask).sum()),
                int((pred & ~y & mask).sum()),
                int((~pred & y & mask).sum()),
            ]
    return [
        (int(t), int(f), int(n), float(t / max(1, t + f + n))) for t, f, n in counts
    ]


def run(args):
    import csv

    source = json.loads((args.source / "settings.json").read_text())
    if not (args.source / "test_summary.csv").is_file():
        raise ValueError("Complete source experiment before external adaptation")
    train = Tiles(args.archive, "train")
    val = Tiles(args.archive, "eval")
    if (len(train), len(val)) != (14979, 1877):
        raise ValueError("Unexpected NDWS splits")
    settings = dict(
        source=str(args.source.resolve()),
        source_settings=hashlib.sha256(
            (args.source / "settings.json").read_bytes()
        ).hexdigest(),
        epochs=args.epochs,
        archive=str(args.archive.resolve()),
        files={
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(args.archive.glob("*.tfrecord"))
        },
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "settings.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError("Different source, archive, code or epochs in existing output")
    path.write_text(json.dumps(settings, indent=2))
    norm = args.out / "normalization.npz"
    if not norm.exists():
        mu, sd = normalize(train)
        tmp = norm.with_suffix(".tmp.npz")
        np.savez(tmp, mean=mu, std=sd)
        tmp.replace(norm)
    with np.load(norm) as f:
        train.stats = val.stats = (f["mean"], f["std"])
    records = []
    for gate, arm in [(False, "C0"), (True, "D0")]:
        for initialization in ("scratch", "transfer"):
            name = f"{arm}-{initialization}"
            torch.manual_seed(4211)
            net = Adapted(gate).to(args.device)
            if initialization == "transfer":

                def state(path):
                    return torch.load(path, map_location="cpu", weights_only=True)[
                        "model"
                    ]

                net.transfer(
                    state(Path(source["variant"]) / "fold_0/last.pt"),
                    state(args.source / "decoders_0" / (arm + ".pt")),
                )
            opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
            best = -1.0
            last = args.out / (name + "-last.pt")
            start = 1
            if last.exists():
                ck = torch.load(last, map_location=args.device, weights_only=True)
                net.load_state_dict(ck["model"])
                opt.load_state_dict(ck["optimizer"])
                best, start = ck["best"], ck["epoch"] + 1
            for epoch in range(start, args.epochs + 1):
                net.train()
                loader = DataLoader(
                    train,
                    batch_size=16,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(4211 + epoch),
                )
                for env, h, y, valid, _ in loader:
                    valid = valid.to(args.device)
                    if not valid.any():
                        continue
                    logits = net(env.to(args.device), h.to(args.device))[valid]
                    target = y.to(args.device)[valid].float()
                    p = logits.sigmoid()
                    loss = (
                        F.binary_cross_entropy_with_logits(logits, target)
                        + 1
                        - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                metric = score(net, val, args.device)[0][-1]
                print(name, epoch, "validation pooled IoU", metric, flush=True)
                if metric > best:
                    best = metric
                    save(
                        dict(model=net.state_dict(), epoch=epoch),
                        args.out / (name + ".pt"),
                    )
                save(
                    dict(
                        model=net.state_dict(),
                        optimizer=opt.state_dict(),
                        epoch=epoch,
                        best=best,
                    ),
                    last,
                )
            records.append((name, gate))
    test = Tiles(args.archive, "test", train.stats)
    if len(test) != 1689:
        raise ValueError("Unexpected NDWS test cohort")
    with (args.out / "external_test.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "task", "tiles", "epoch", "tp", "fp", "fn", "pooled_iou"])
        for name, gate in records:
            ck = torch.load(
                args.out / (name + ".pt"), map_location=args.device, weights_only=True
            )
            net = Adapted(gate).to(args.device)
            net.load_state_dict(ck["model"])
            for task, metric in zip(
                ("active_fire", "newly_active_given_prev_zero"),
                score(net, test, args.device),
            ):
                w.writerow([name, task, len(test), ck["epoch"], *metric])
    print((args.out / "external_test.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "source", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.epochs < 1:
        p.error("epochs must be positive")
    import fcntl

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
