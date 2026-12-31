"""ViBE-Net TS6, raw environmental NaNs filled with zero before standardization."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import random
import subprocess
import sys

import d19_clean as g
from d19_clean import check, np, pd
import torch

SEEDS = tuple(range(4211, 4216))
SPEC = g.GRID["boundary_b3"]
METRICS = ["macro_iou", "macro_f1", "pooled_iou", "pooled_f1"]
COUNTS = ["tp", "fp", "fn"]
MASKED = False


def metrics(f):
    macro = f.groupby("event")[["iou", "f1"]].mean().mean()
    t, p, n = map(int, f[COUNTS].sum())
    return dict(
        macro_iou=100 * macro.iou,
        macro_f1=100 * macro.f1,
        pooled_iou=100 * t / (t + p + n),
        pooled_f1=200 * t / (2 * t + p + n),
        tp=t,
        fp=p,
        fn=n,
    )


HERE = Path(__file__).resolve()
OUT = g.ROOT / "vibe-net-ts6-env-nan0-fullpixel-v1"
ROLES = ("train", "val", "test_ba")
EPOCHS = 20


def fill_env(x):
    check(not np.isinf(x).any(), "Infinite environmental input")
    x[np.isnan(x)] = 0
    return x


def compute_stats(cache, dates, events):
    stats = np.load(cache / "stats.npy")
    check(stats.shape == (2, 50), "Unexpected stats")
    count = 0
    missing = np.zeros(19, dtype="i8")
    sums = np.zeros(19)
    sq = np.zeros(19)
    for i, e in enumerate(events, 1):
        for k in range(len(dates[e])):
            raw = np.load(cache / e / f"{k:03d}.npy", mmap_mode="r")
            check(raw.shape == (41, 256, 256), "Unexpected cache")
            x = raw[17:36, ::8, ::8].astype("f8")
            missing += np.isnan(x).sum((1, 2))
            fill_env(x)
            count += x.shape[1] * x.shape[2]
            sums += x.sum((1, 2))
            sq += (x * x).sum((1, 2))
        if i % 10 == 0:
            print("Training statistics", i, len(events), flush=True)
    check((count > missing).all(), "No training observations")
    mu = sums / count
    sd = np.sqrt(np.maximum(0, sq / count - mu * mu))
    sd[sd < 1e-6] = 1
    audit = pd.DataFrame(
        dict(
            channel=range(1, 20),
            sampled=count,
            nan=missing,
            old_mean=stats[0, 26:45].copy(),
            old_sd=stats[1, 26:45].copy(),
            mean=mu,
            sd=sd,
        )
    )
    stats[:, 26:45] = np.stack([mu, sd])
    return stats, audit


def prepare(ref, cfg):
    OUT.mkdir(exist_ok=True)
    d = g.frame(g.SRC[6] / "detection_windows.csv")
    events = sorted(set(d.loc[d.role.eq("train"), "event"]))
    check(
        len(events) == 124
        and not set(d.loc[d.role.ne("train"), "event"]).intersection(events),
        "Bad train set",
    )
    path = OUT / "stats.npy"
    with (OUT / "stats.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ref.data.freeze(
            OUT / "inputs.json",
            dict(
                base=cfg,
                events=events,
                script=g.sha(HERE),
                detection=g.sha(g.SRC[6] / "detection_windows.csv"),
            ),
        )
        if not path.exists():
            stats, audit = compute_stats(g.CACHE, ref.d.dates, events)
            g.atomic(audit, OUT / "environment.csv")
            temp = OUT / "partial.npy"
            np.save(temp, stats)
            temp.replace(path)
        ref.data.freeze(OUT / "stats.json", dict(sha256=g.sha(path)))


class EnvZero(g.Samples19):
    def normalize(self, x, stats):
        if stats is self.ustats:
            fill_env(x)
        return super().normalize(x, stats)


class FullPixel(EnvZero):
    def __getitem__(self, i):
        x = super().__getitem__(i)
        # Parent checks that the target contains no past positives. Keep the target,
        # auxiliary AF/BA labels, localized boundary loss and B3 input unchanged.
        check(x["new"].shape == x["eligible"].shape == (256, 256), "Bad raster")
        x["eligible"] = np.ones_like(x["new"], dtype=bool)
        return x


def datasets(w):
    stats = np.load(OUT / "stats.npy")
    return tuple(
        (EnvZero if MASKED else FullPixel)(
            w[w.role == role], g.CACHE, stats, SPEC, "no_d", None
        )
        for role in ROLES
    )


def vit_path(cfg, seed):
    old = g.ROOT / "firevibe-ts6-seeds-v1" / str(seed)
    meta = old / "firevibe" / "settings.json"
    info = g.read(meta) if meta.exists() else {}
    if seed == 4211 and info.get("reused", True):
        ck = g.vit_dir() / "best.pt"
        g.check(
            g.sha(ck) == g.read(ck.parent / "selection.json")["sha256"],
            "Pilot ViT mismatch",
        )
        return ck
    p = old / "ts6" / "vit8"
    digest = g.sha(p / "best.pt")
    g.check(digest == info.get("vit_sha", digest), "Different ViT than original")
    s = g.read(p / "settings.json")
    expected = g.pre_config(dict(cfg, seed=seed, launcher=s["launcher"]))
    g.check(
        s == expected
        and g.sha(p / "best.pt") == g.read(p / "selection.json")["sha256"],
        f"ViT mismatch {p}",
    )
    return p / "best.pt"


def source_config(cfg, seed):
    path = vit_path(cfg, seed)
    sel = g.read(path.parent / "selection.json")
    digest = g.sha(OUT / "stats.npy")
    check(digest == g.read(OUT / "stats.json")["sha256"], "Changed statistics")
    return dict(
        seed=seed,
        base=cfg,
        vit_path=str(path),
        vit_epoch=sel["epoch"],
        vit_sha256=sel["sha256"],
        script=g.sha(HERE),
        model_source=g.sha(Path(g.__file__)),
        spread_epochs=EPOCHS,
        threshold=0.5,
        env_stats=digest,
        eligible_mask=MASKED,
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
    )


def build(ref, config):
    seed = config["seed"]
    ref.r.SEED = seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    path = Path(config["vit_path"])
    ck = ref.r.load(path)
    check(
        ck["epoch"] == config["vit_epoch"] and g.sha(path) == config["vit_sha256"],
        "Wrong pretrained ViT",
    )
    model = g.build(ref, SPEC, ck["model"], "no_d")
    check(
        sum(p.numel() for p in model.parameters() if p.requires_grad) == 635715,
        "Model mismatch",
    )
    print("Loaded pretrained ViT", seed, "epoch", ck["epoch"], flush=True)
    return model


def check_mask(ref, sets):
    for role, data in zip(ROLES, sets):
        sample = data[0]
        if MASKED:
            print("Original past-fire mask", role, len(data))
            continue
        check(sample["eligible"].all() and sample["eligible"].size == 65536, role)
        print("PASS", role, len(data), "windows, all 65536 pixels eligible")
    # A known negative with a positive prediction must incur a gradient and FP.
    z = torch.tensor([2.0, -2.0], requires_grad=True)
    ref.r.segmentation_loss(
        z, torch.tensor([False, True]), torch.ones(2, dtype=torch.bool)
    ).backward()
    check(z.grad[0] > 0 and z.grad[1] < 0, "Gradient check")
    check(
        ref.r.counts(
            np.array([0.9, 0.2]), np.array([False, True]), np.ones(2, bool), 0.5
        )["fp"]
        == 1,
        "FP check",
    )


def dest(seed):
    return OUT / str(seed) / "ts6/spread"


def score(folder, test):
    hist = g.frame(folder / "history.csv")
    sel = g.read(folder / "selection.json")
    check(
        hist.epoch.tolist() == list(range(1, EPOCHS + 1))
        and sel["epoch"] == int(hist.loc[hist.macro_iou.idxmax(), "epoch"])
        and sel["threshold"] == 0.5
        and sel["temporal"] == "mean",
        "Wrong selection",
    )
    f = g.validate(g.frame(folder / "test.csv"), test)
    return dict(epoch=sel["epoch"], **metrics(f))


def worker(ref, cfg, w, seed, args, device="cuda"):
    config = source_config(cfg, seed)
    folder = dest(seed)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(folder / "settings.json", config)
        test = w[w.role == "test_ba"]
        if not (folder / "test.csv").exists():
            net = build(ref, config)
            sets = datasets(w)
            with g.parallel_io(ref, sets, device, args.workers, 1):
                best = ref.r.fit(
                    net, sets[0], sets[1], device, "spread", folder, EPOCHS
                )
                check(best["threshold"] == 0.5, "Wrong cut")
                ref.data.freeze(folder / "selection.json", best)
                print(
                    "Evaluating",
                    seed,
                    "best validation epoch",
                    best["epoch"],
                    flush=True,
                )
                result = ref.r.evaluate(net, sets[2], device, "spread", 0.5).rename(
                    columns={"date": "target_date"}
                )
            g.atomic(g.validate(result, test), folder / "test.csv")
        print("Complete", seed, score(folder, test), flush=True)


def report(w):
    rows = []
    for seed in SEEDS:
        folder = dest(seed)
        if not (folder / "test.csv").exists():
            print("Pending", seed)
            continue
        rows.append(dict(seed=seed, **score(folder, w[w.role == "test_ba"])))
    if rows:
        table = pd.DataFrame(rows)
        print(table.round(4).to_string(index=False))
    if len(rows) == len(SEEDS):
        summary = (
            table[METRICS + COUNTS]
            .agg(["mean", "std"])
            .T.rename_axis("metric")
            .reset_index()
        )
        g.atomic(table, OUT / "seeds.csv")
        g.atomic(summary, OUT / "summary.csv")
        print(summary.round(4).to_string(index=False))
        print("Complete 5/5", OUT)


def main():
    global MASKED, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "all", "worker", "report"])
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--jobs", type=int, choices=range(1, 6), default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--masked",
        action="store_true",
        help="Retain original past-fire constraint in all three splits",
    )
    args = ap.parse_args()
    MASKED = args.masked
    if MASKED:
        OUT = g.ROOT / "vibe-net-ts6-env-nan0-masked-v1"
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    test = w[w.role == "test_ba"]
    check(
        test.event.nunique() == 24 and test.nan_zero_positives.sum() == 43926,
        "Wrong targets",
    )
    if args.action == "report":
        return report(w)
    check(args.workers >= 0, "Bad worker count")
    if args.action == "worker":
        check(args.seed is not None and torch.cuda.is_available(), "Need seed and GPU")
        return worker(ref, cfg, w, args.seed, args)
    prepare(ref, cfg)
    for seed in SEEDS:
        build(ref, source_config(cfg, seed))
    check_mask(ref, datasets(w))
    if args.action == "check":
        return
    check(torch.cuda.is_available(), "GPU required")
    OUT.mkdir(exist_ok=True)

    def launch(seed):
        with (OUT / f"{seed}.log").open("a") as log:
            print("Starting", seed, flush=True)
            rc = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(HERE),
                    "worker",
                    "--seed",
                    str(seed),
                    "--workers",
                    str(args.workers),
                    *(["--masked"] if MASKED else []),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            print("Exit", seed, rc, flush=True)
            return rc

    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(args.jobs) as pool:
            codes = list(pool.map(launch, SEEDS))
        report(w)
        check(not any(codes), f"Check individual logs in {OUT}")


if __name__ == "__main__":
    main()
