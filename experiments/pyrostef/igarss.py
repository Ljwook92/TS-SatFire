"""PyroSTEF E1 on the frozen ViBE-Net IGARSS TS6 spread protocol."""

import argparse, ast, fcntl, hashlib, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pyrostef.channels import FP_BAND_IDX, SAT_MEAN, SAT_STD, FORECAST_CHANNELS
from pyrostef.data.augment import apply_geometric_aug
from pyrostef.data.normalize import normalize_firepred
from pyrostef.model import build_model, count_params
from pyrostef.losses import ProgressionLoss
from pyrostef.configs import TrainConfig

BASE = Path(os.getenv("SATFIRE_ROOT", "/home/jlc3q/data/SatFire"))
RUN = BASE / "spacetime_vit_runs"
CACHE = Path(os.getenv("REFERENCE_CACHE", RUN / "reference-inputs-v1"))
CSV = Path(os.getenv("SPREAD_CSV", RUN / "reference-qufIYk/spread_windows.csv"))
OUT = Path(os.getenv("IG_OUT", RUN / "pyrostef-igarss-ts6-v1"))
SEEDS = range(4211, 4216)
EXPECTED = {
    "train": (112, 1519, 217290),
    "val": (13, 200, 22255),
    "test_ba": (24, 710, 43926),
}
MET = ["macro_iou", "macro_f1", "pooled_iou", "pooled_f1", "fire_macro_f1"]


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p, obj):
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False))
    t.replace(p)


def lock(name):
    f = (OUT / name).open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def roster():
    check(
        digest(CSV)
        == "c19fe8634a4fb7abdd6e4097c8a754d442eca8ac1348a3a9d25d18a0c61a1fbb",
        "Expected archived spread_windows.csv",
    )
    d = pd.read_csv(CSV, dtype={"event": str}).query("ts==6").reset_index(drop=True)
    check(
        not d.duplicated(["event", "target_date"]).any() and d.event.nunique() == 149,
        "duplicate or overlapping events",
    )
    for role, expected in EXPECTED.items():
        f = d[d.role == role]
        check((f.event.nunique(), len(f), f.nan_zero_positives.sum()) == expected, role)
        for r in f.itertuples():
            check(
                ast.literal_eval(r.indices)
                == tuple(range(r.target_index - 6, r.target_index)),
                r.event,
            )
    return d


def fingerprint():
    return {str(p): digest(p) for p in [CSV, CACHE / "metadata.json", Path(__file__)]}


def bits(z):
    return np.unpackbits(z).reshape(256, 256).astype(bool)


def fp(a):
    return np.nan_to_num(a[17:36][FP_BAND_IDX], nan=0.0, posinf=0.0, neginf=0.0)


def prepare():
    import rasterio

    d = roster()
    check((CACHE / "complete").exists(), CACHE)
    meta = json.loads((CACHE / "metadata.json").read_text())
    raw = Path(os.getenv("TS_SATFIRE_ROOT", meta["raw"]))
    ready = OUT / "ready.json"
    if ready.exists():
        check(
            json.loads(ready.read_text()) == fingerprint(),
            "Cache configuration changed, set a new IG_OUT",
        )
        print("Prepared", OUT)
        return
    frames = {}
    for e, f in d.groupby("event"):
        dates = meta["dates"][e]
        check(list(f.target_index) == list(range(6, len(dates))), e)
        for r in f.itertuples():
            k = r.target_index
            check(
                (dates[k - 6], dates[k - 1], dates[k])
                == (r.first_input, r.last_input, r.target_date),
                e,
            )
        for i in range(len(dates) - 1):
            frames[e, i] = len(frames)

    def image(e, i):
        a = np.load(CACHE / e / f"{i:03}.npy", mmap_mode="r")
        check(a.shape == (41, 256, 256), e)
        return a

    s = np.zeros(18)
    ss = s.copy()
    n = 0
    train = set(d[d.role == "train"].event)
    for e, i in frames:
        if e in train:
            a = fp(image(e, i)).astype("f8")
            s += a.sum((1, 2))
            ss += (a * a).sum((1, 2))
            n += 256**2
    mu = (s / n).astype("f4")
    sd = np.sqrt(np.maximum(ss / n - (s / n) ** 2, 1e-6)).astype("f4")
    np.savez(OUT / "stats.npz", mu=mu, sd=sd)
    print("Train-only statistics", n // 65536, "frames")
    X = np.lib.format.open_memmap(
        OUT / "frames.npy", "w+", dtype="f2", shape=(len(frames), 27, 256, 256)
    )
    masks = np.zeros((len(d), 2, 8192), dtype="u1")
    d["start"] = -1
    for j, (e, f) in enumerate(d.groupby("event")):
        dates = meta["dates"][e]
        files = sorted((raw / e / "VIIRS_Day").glob("*.tif"))
        check([p.name[:10] for p in files] == dates, (raw, e))
        past = np.zeros((256, 256), bool)
        sel = int(f.label_sel.iloc[0])
        for i, path in enumerate(files):
            with rasterio.open(path) as src:
                grid = (src.transform, src.crs)
                if i == 0:
                    first = grid
                check(grid == first, (e, i, "grid"))
                af, ba = src.read(
                    [7, 8], window=rasterio.windows.Window(128, 128, 256, 256)
                )
            hit = np.isfinite(af) & (af != 0)
            if sel == 0:
                hit |= np.isfinite(ba) & (ba != 0)
            with np.load(CACHE / e / f"{i:03}.npz") as z:
                y = bits(z["new"])
                check(
                    str(z["date"]) == dates[i]
                    and np.array_equal(y, hit & ~past)
                    and np.array_equal(bits(z["past"]), past | hit),
                    (e, i, "reference mismatch"),
                )
                if i >= 6:
                    r = f.iloc[i - 6]
                    check(y.sum() == r.nan_zero_positives, (e, i))
                    masks[r.name] = np.packbits(
                        np.stack([y, ~past]).reshape(2, -1), axis=1
                    )
                    d.at[r.name, "start"] = frames[e, i - 6]
            past |= hit
            if i == len(files) - 1:
                continue
            a = image(e, i)
            b = X[frames[e, i]]
            b[:8] = (a[:8] - np.asarray(SAT_MEAN)[:, None, None]) / np.asarray(SAT_STD)[
                :, None, None
            ]
            b[8:26] = normalize_firepred(fp(a), mu, sd)
            b[26] = np.isfinite(ba)
            check(np.isfinite(b).all(), (e, i, "nonfinite features"))
        if j % 10 == 0:
            print("Verified", j + 1, "/149", e)
    X.flush()
    check((d.start >= 0).all(), "missing window")
    np.save(OUT / "masks.npy", masks)
    d.to_csv(OUT / "windows.csv", index=False)
    put(ready, fingerprint())
    print("PASS pixel-level target and eligibility check", len(d), "windows")


class Data:
    def __init__(self, role):
        self.df = pd.read_csv(OUT / "windows.csv", dtype={"event": str})
        self.df = self.df[self.df.role == role]
        self.x = np.load(OUT / "frames.npy", mmap_mode="r")
        self.y = np.load(OUT / "masks.npy", mmap_mode="r")
        with np.load(OUT / "stats.npz") as z:
            self.mu, self.sd = z["mu"], z["sd"]
        self.aug = role == "train"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        k = self.df.start.iat[i]
        x = self.x[k : k + 6].transpose(1, 0, 2, 3).astype("f4")
        y, ok = map(bits, self.y[self.df.index[i]])
        if self.aug:
            h, v, r = random.random() > 0.5, random.random() > 0.5, random.randint(0, 3)
            x, y, _ = apply_geometric_aug(
                x, y, hflip=h, vflip=v, rot90_k=r, fp_mean=self.mu, fp_std=self.sd
            )
            if h:
                ok = ok[:, ::-1]
            if v:
                ok = ok[::-1, :]
            ok = np.rot90(ok, r).copy()
        x[list(FORECAST_CHANNELS)] = 0
        return x, y[None].astype("f4"), ok[None]


def summarize(d):
    t, p, n = d[["tp", "fp", "fn"]].sum()
    by = d.groupby("event")[["tp", "fp", "fn"]].sum()

    def macro(num, den):
        return (num / den).fillna(1).groupby(d.event).mean().mean()

    u = d.tp + d.fp + d.fn
    return dict(
        macro_iou=100 * macro(d.tp, u),
        macro_f1=100 * macro(2 * d.tp, u + d.tp),
        pooled_iou=100 * t / (t + p + n),
        pooled_f1=200 * t / (2 * t + p + n),
        fire_macro_f1=(200 * by.tp / (2 * by.tp + by.fp + by.fn)).fillna(0).mean(),
        tp=int(t),
        fp=int(p),
        fn=int(n),
    )


@torch.no_grad()
def score(net, dl, device):
    net.eval()
    counts = []
    for x, y, ok in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = net(x.to(device))
        check(torch.isfinite(z).all(), "nonfinite prediction")
        pred = (z.float().cpu().sigmoid() >= 0.5) & ok
        y = y.bool()
        counts.append(
            torch.stack(
                [a.flatten(1).sum(1) for a in (pred & y, pred & ~y, ~pred & y)], 1
            )
        )
    d = dl.dataset.df[["event", "target_date"]].copy()
    d[["tp", "fp", "fn"]] = torch.cat(counts).numpy()
    return d, summarize(d)


def step(net, batch, criterion, dev):
    x, y, ok = (v.to(dev) for v in batch)
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        z = net(x)
        check(z.shape == y.shape == ok.shape, "output dimensions")
        loss = criterion(z[ok], y[ok])
    check(torch.isfinite(loss), "nonfinite loss")
    return loss


def save(obj, p):
    tmp = p.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(p)


def train(seed, b, smoke=False):
    check(
        json.loads((OUT / "ready.json").read_text()) == fingerprint(),
        "run prepare first",
    )
    dev = torch.device("cuda")
    torch.set_num_threads(1)
    cfg = TrainConfig(seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    folder = OUT / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    best, last, done = folder / "best.pt", folder / "last.pt", folder / "result.json"
    if done.exists() and not smoke:
        print("Completed", seed)
        return
    net = build_model("learned", 6).to(dev)
    check(count_params(net) == 24279568, "unexpected model")
    print(seed, torch.cuda.get_device_name(), count_params(net), "microbatch", b)
    criterion = ProgressionLoss(cfg.pos_weight).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    dl = DataLoader(Data("train"), batch_size=b, shuffle=True)
    val = DataLoader(Data("val"), batch_size=b)
    accum = 8 // b
    steps = (len(dl) + accum - 1) // accum
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg.lr,
        epochs=cfg.epochs,
        steps_per_epoch=steps,
        pct_start=cfg.pct_start,
    )
    scaler = torch.amp.GradScaler("cuda")
    hist = []
    top = -1
    chosen = 0
    if last.exists() and not smoke:
        c = torch.load(last, map_location="cpu", weights_only=False)
        check(c["b"] == b, "resume with the original microbatch")
        net.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        hist, top, chosen = c["hist"], c["top"], c["chosen"]
        random.setstate(c["rng"])
        torch.set_rng_state(c["cpu"])
        torch.cuda.set_rng_state(c["gpu"])
        print("Resumed after epoch", len(hist))
        del c
    for ep in range(len(hist) + 1, cfg.epochs + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        total = 0
        for j, batch in enumerate(dl):
            n = len(batch[0])
            loss = step(net, batch, criterion, dev)
            total += float(loss.detach()) * n
            size = min(8, len(dl.dataset) - (j // accum) * 8)
            scaler.scale(loss * (n / size)).backward()
            if (j + 1) % accum == 0 or j + 1 == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                previous = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= previous:
                    sched.step()
                opt.zero_grad(set_to_none=True)
                if smoke:
                    print(
                        "PASS training step",
                        "peak reserved GiB",
                        round(torch.cuda.max_memory_reserved() / 2**30, 2),
                    )
                    return
            if j % 150 == 0:
                print(seed, ep, j + 1, "/", len(dl))
        _, metrics = score(net, val, dev)
        row = dict(epoch=ep, loss=total / len(dl.dataset), **metrics)
        hist.append(row)
        print(seed, row)
        if metrics["macro_iou"] > top:
            top, chosen = metrics["macro_iou"], ep
            save(dict(model=net.state_dict(), epoch=ep, seed=seed), best)
        save(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                hist=hist,
                top=top,
                chosen=chosen,
                b=b,
                rng=random.getstate(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
            last,
        )
        pd.DataFrame(hist).to_csv(folder / "history.csv", index=False)
    c = torch.load(best, map_location="cpu", weights_only=True)
    check(c["epoch"] == chosen and c["seed"] == seed, "best checkpoint mismatch")
    net.load_state_dict(c["model"])
    df, m = score(net, DataLoader(Data("test_ba"), batch_size=b), dev)
    check(
        len(df) == 710 and df.event.nunique() == 24 and m["tp"] + m["fn"] == 43926,
        "test inventory",
    )
    df.to_csv(folder / "test.csv", index=False)
    result = dict(
        seed=seed, epoch=chosen, microbatch=b, threshold=0.5, val_macro_iou=top, **m
    )
    put(done, result)
    print("PASS", result)


def report():
    rows = []
    for s in SEEDS:
        p = OUT / f"seed{s}/result.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
        else:
            print("Pending", s)
    if rows:
        d = pd.DataFrame(rows)
        print(d.round(4).to_string(index=False))
        if len(rows) == 5:
            a = d[MET].agg(["mean", "std"]).T
            print(a.round(4))
            a.to_csv(OUT / "summary_pct.csv")
            d.to_csv(OUT / "seeds.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "train", "report", "smoke"])
    ap.add_argument("--seed", type=int, choices=SEEDS, default=4211)
    ap.add_argument("--batch", type=int, choices=[1, 2, 4, 8], default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.action == "prepare":
        with lock("prepare.lock"):
            prepare()
    elif a.action == "report":
        report()
    else:
        with lock(f"{a.seed}.lock"):
            train(a.seed, a.batch, a.action == "smoke")
