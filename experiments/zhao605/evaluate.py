"""Replay the five Zhao605 TS6 spread checkpoints with two scoring masks."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

source = Path(os.getenv("ZHAO605_CODE", Path.home() / "Zhao605")).resolve()
protocol_hash = "6d5b0bea44a1f5c7f2ad570e1c65dba854cba041aa04ee6405f5c73f3caa0aa9"
if hashlib.sha256((source / "protocol.py").read_bytes()).hexdigest() != protocol_hash:
    raise ValueError("Expected original Zhao605/protocol.py")
sys.path.insert(0, str(source))
import protocol as g
from protocol import check, np, pd
import torch

SEEDS = range(4211, 4216)
METRICS = ["macro_iou", "macro_f1", "pooled_iou", "pooled_f1"]
COUNTS = ["tp", "fp", "fn"]
SPEC = g.GRID["boundary_b3"]


def load_model(ref, seed, test, cfg):
    folder = g.EXP / str(seed) / "ts6" / "spread"
    settings = g.read(folder / "settings.json")
    for k, v in dict(
        seed=seed,
        ts=6,
        channels=35,
        cache=cfg["cache"],
        stats=cfg["stats"],
        inputs=g.sha(g.RAW / "inputs.json"),
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
    ).items():
        check(settings[k] == v, f"{folder}: different {k}")
    ck = ref.r.load(folder / "best.pt")
    check(
        {k: v for k, v in ck.items() if k != "model"}
        == g.read(folder / "selection.json"),
        f"{seed}: selection mismatch",
    )
    check(
        (ck["ts"], ck["stage"], ck["mode"], ck["temporal"], ck["threshold"])
        == (6, "spread", "boundary_only", "mean", 0.5),
        "Unexpected checkpoint",
    )
    archive = g.validate(g.frame(folder / "test.csv"), test)
    ref.r.SEED = seed
    model = g.build(ref, SPEC, g.vit8(6).state_dict(), "no_d")
    model.load_state_dict(ck["model"], strict=True)
    print("Loaded", seed, "epoch", ck["epoch"], flush=True)
    return model.eval(), archive, ck["epoch"]


def pair(counts, p, y, ok):
    check(
        p.shape == y.shape == ok.shape and not (y & ~ok).any(), "Invalid spread target"
    )
    a = counts(p, y, ok, 0.5)
    b = counts(p, y, np.ones_like(ok), 0.5)
    extra = int(((p >= 0.5) & ~ok).sum())
    check(
        a["tp"] == b["tp"] and a["fn"] == b["fn"] and b["fp"] - a["fp"] == extra,
        "Unexpected change outside prior fire",
    )
    return a, b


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


def report(rows, archives, test, out):
    f = pd.DataFrame(rows)
    g.atomic(f, out / "by_window.csv")
    summary, audit = [], []
    for seed, archive in archives.items():
        both = f[f.seed == seed]
        for mode in ["masked", "unmasked"]:
            z = g.validate(both[both["mode"] == mode], test)
            score = metrics(z)
            summary.append(dict(seed=seed, mode=mode, **score))
            if mode == "masked":
                delta = z.set_index(g.KEY)[COUNTS] - archive.set_index(g.KEY)[COUNTS]
                audit.append(
                    dict(
                        seed=seed,
                        changed_windows=int(delta.ne(0).any(axis=1).sum()),
                        **{
                            k + "_delta_pp": score[k] - metrics(archive)[k]
                            for k in METRICS
                        },
                    )
                )
    audit = pd.DataFrame(audit)
    print("Masked replay vs saved test.csv", audit.to_string(index=False), sep="\n")
    if audit.changed_windows.sum():
        print(
            "WARNING: counts differ from archive. Inspect by_window.csv before reporting."
        )
    g.atomic(audit, out / "reproduction.csv")
    stats = pd.DataFrame(summary)
    idx = stats.set_index(["mode", "seed"])
    diff = idx.loc["unmasked"] - idx.loc["masked"]
    check((diff[METRICS] <= 1e-10).all().all(), "Unmasking cannot increase scores")
    all_scores = pd.concat(
        [stats, diff.reset_index().assign(mode="unmasked_minus_masked")]
    )
    g.atomic(all_scores, out / "by_seed.csv")
    result = all_scores.groupby("mode")[METRICS + COUNTS].agg(["mean", "std"])
    result.columns = ["_".join(x) for x in result.columns]
    g.atomic(result.reset_index(), out / "summary.csv")
    print(
        "Scores (%) and differences (pp), counts",
        all_scores.round(4).to_string(index=False),
        result.round(4).to_string(),
        sep="\n",
    )


@torch.inference_mode()
def replay(ref, sets, models, device, workers):
    rows = []
    with g.parallel_io(ref, sets, device, workers, 1):
        for i, x in enumerate(ref.r.loader(sets[2]), 1):
            batch = ref.r.move(x, device)
            y, ok = (x[k][0].numpy() for k in ("new", "eligible"))
            check(y.shape == (256, 256), "Wrong crop")
            for seed, (net, epoch) in models.items():
                p = ref.r.infer(net, batch, "spread")[1][0].sigmoid().cpu().numpy()
                a, b = pair(ref.r.counts, p, y, ok)
                for mode, m in [("masked", a), ("unmasked", b)]:
                    rows.append(
                        dict(
                            seed=seed,
                            epoch=epoch,
                            mode=mode,
                            event=x["event"][0],
                            target_date=x["date"][0],
                            **m,
                        )
                    )
            if i % 50 == 0 or i == len(sets[2]):
                print("Windows", i, "/", len(sets[2]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    g.configure(6)
    ref, cfg = g.preflight()
    check(torch.cuda.is_available(), "Run on a GPU node")
    w = g.load_windows(6, ref.d.dates)
    test = w[w.role == "test_ba"]
    check(
        len(test) == 710
        and test.event.nunique() == 24
        and test.nan_zero_positives.sum() == 43926,
        "Wrong TS6 test population",
    )
    sets = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)
    models, archives = {}, {}
    for seed in SEEDS:
        net, archives[seed], epoch = load_model(ref, seed, test, cfg)
        models[seed] = (net.to("cuda"), epoch)
    out = Path(tempfile.mkdtemp(prefix="vibe-net-zhao605-unmasked-", dir=g.ROOT))
    print("Output", out, flush=True)
    rows = replay(ref, sets, models, "cuda", args.workers)
    report(rows, archives, test, out)
    print("Complete 5 seeds / 24 fires / 710 windows", out)


if __name__ == "__main__":
    main()
