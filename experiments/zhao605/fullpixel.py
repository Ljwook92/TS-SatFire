"""TS6 spread training from frozen-on-disk Zhao605 ViT initializations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import random
import subprocess
import sys

from evaluate import g, check, np, pd, torch, SEEDS, SPEC, metrics, METRICS, COUNTS

HERE = Path(__file__).resolve()
OUT = g.ROOT / "vibe-net-zhao605-fullpixel-v1"
ROLES = ("train", "val", "test_ba")
EPOCHS = 20


class FullPixel(g.Samples19):
    def __getitem__(self, i):
        x = super().__getitem__(i)
        # Parent checks that the target contains no past positives. Keep the target,
        # auxiliary AF/BA labels, localized boundary loss and B3 input unchanged.
        check(x["new"].shape == x["eligible"].shape == (256, 256), "Bad raster")
        x["eligible"] = np.ones_like(x["new"], dtype=bool)
        return x


def datasets(w):
    stats = np.load(g.CACHE / "stats.npy")
    return tuple(
        FullPixel(w[w.role == role], g.CACHE, stats, SPEC, "no_d", None)
        for role in ROLES
    )


def source_config(cfg, seed):
    g.OUT = g.EXP / str(seed)
    old = g.read(g.OUT / "ts6/spread/settings.json")
    for key, expected in dict(
        **{k: cfg[k] for k in ("cache", "stats", "code")},
        seed=seed,
        ts=6,
        channels=35,
        inputs=g.sha(g.RAW / "inputs.json"),
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
    ).items():
        check(old[key] == expected, f"Seed {seed}: incompatible {key}")
    check(g.pre_ready(old), f"Missing verified ViT for {seed}")
    p = g.vit_dir()
    sel = g.read(p / "selection.json")
    return dict(
        seed=seed,
        source=old,
        vit_epoch=sel["epoch"],
        vit_sha256=sel["sha256"],
        script=g.sha(HERE),
        spread_epochs=EPOCHS,
        threshold=0.5,
        full_pixel_roles=list(ROLES),
    )


def build(ref, config):
    seed = config["seed"]
    ref.r.SEED = seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    path = g.EXP / str(seed) / "ts6/vit8/best.pt"
    ck = ref.r.load(path)
    check(
        ck["epoch"] == config["vit_epoch"] and g.sha(path) == config["vit_sha256"],
        "Wrong pretrained ViT",
    )
    model = g.build(ref, SPEC, ck["model"], "no_d")
    check(
        sum(p.numel() for p in model.parameters() if p.requires_grad) == 649539,
        "Model mismatch",
    )
    print("Loaded pretrained ViT", seed, "epoch", ck["epoch"], flush=True)
    return model


def check_mask(ref, sets):
    for role, data in zip(ROLES, sets):
        sample = data[0]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "all", "worker", "report"])
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--jobs", type=int, choices=range(1, 6), default=2)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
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
