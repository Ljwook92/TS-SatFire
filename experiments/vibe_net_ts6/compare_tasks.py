"""Table II, TS6. Score fixed cohorts without touching training or checkpoints."""

import argparse
from pathlib import Path
import tempfile
import baselines as prior
import train as base
import zhao_three as z
from train import SEEDS, g, check, np, pd

TASKS = ("af", "ba", "pred")
NAMES = {
    "unet3d": "U-Net-3D",
    "attunet3d": "Attention-U-Net-3D",
    "unetr3d": "UNETR-3D",
    "swin": "SwinUNETR-3D",
    "vibe": "ViBE-Net",
}
# Zhao et al. (2025), Table 3, doi:10.1038/s41597-025-06271-3.
# The paper reports F1 first. Store IoU first for the manuscript.
PUBLISHED = [
    ("U-Net-3D", "31.7M", "62.80 / 74.60 / 33.80", "74.80 / 83.40 / 37.50"),
    ("Attention-U-Net-3D", "94.5M", "65.40 / 60.70 / 31.20", "77.00 / 71.20 / 35.40"),
    ("UNETR-3D", "34.8M", "70.60 / 73.60 / 33.60", "81.10 / 82.30 / 37.10"),
    ("SwinUNETR-3D", "33.2M", "68.80 / 76.80 / 33.10", "79.70 / 85.50 / 37.40"),
]
COLUMNS = ["Model", "Parameters", "IoU (AF / BA / Pred)", "F1 (AF / BA / Pred)"]


def reference(archive, cfg, w, seed):
    p = base.dest(seed)
    c = g.read(p / "settings.json")
    check(
        c["seed"] == seed
        and c["base"] == cfg
        and c["eligible_mask"] is False
        and c["threshold"] == 0.5
        and c["spread_epochs"] == base.EPOCHS
        and c["env_stats"] == g.sha(z.protocol.FINAL / "stats.npy")
        and c["windows"] == g.sha(g.SRC[6] / "spread_windows.csv"),
        f"Wrong ViBE-Net {p}",
    )
    epoch = base.score(p, w[w.role.eq("test_ba")])["epoch"]
    meta = g.frame(archive / "by_seed.csv")
    meta = meta[(meta.seed == seed) & (meta.cohort == "last_slot")]
    check(
        sorted(meta.task) == ["AF", "BA"]
        and meta.epoch.eq(epoch).all()
        and meta.sha256.eq(g.sha(p / "best.pt")).all(),
        "AF/BA checkpoint mismatch",
    )
    yield "pred", epoch, g.frame(p / "test.csv")
    for task in ("af", "ba"):
        f = g.frame(archive / f"{seed}-{task.upper()}.csv")
        f = f[f.slot.eq(5) & f.known.gt(0)].rename(columns={"date": "target_date"})
        yield task, epoch, f


def summarize(f, task, w, anchors):
    f = z.validate(f, task, w)
    counts = f[["tp", "fp", "fn"]]
    check(
        counts.ge(0).all().all() and counts.sum(axis=1).le(65536).all(), "Pixel counts"
    )
    ids = f.assign(positive=f.tp + f.fn).set_index(g.KEY).positive.sort_index()
    pd.testing.assert_series_equal(
        anchors.setdefault(task, ids), ids, check_dtype=False
    )
    for name, num in (("iou", f.tp), ("f1", 2 * f.tp)):
        den = num + f.fp + f.fn
        check(
            np.allclose(f[name], (num / den).where(den.ne(0), 1.0), atol=1e-8, rtol=0),
            f"Wrong {name}",
        )
    return f.groupby("event")[["iou", "f1"]].mean() * 100


def baseline(cfg, w, arm, task, seed):
    if arm == "swin":
        p = prior.dest(arm, "raw27", seed)
    else:
        p = z.folder(arm, task, seed)
    if not (p / "test.csv").is_file():
        return None
    c = g.read(p / "settings.json")
    params = c.pop("parameters")
    if arm == "swin":
        check(c == prior.config(cfg, arm, "raw27", seed), f"Wrong Swin settings {p}")
        epoch = prior.score(p, w[w.role.eq("test_ba")])["epoch"]
    else:
        z.verify_settings(p, dict(z.settings(cfg, arm, task, seed), parameters=params))
        if arm == "unetr3d":
            check(params == z.UNETR_COUNTS[task], f"Wrong UNETR width {p}")
        h = g.frame(p / "history.csv")
        sel = g.read(p / "selection.json")
        epoch = sel["epoch"]
        check(
            h.epoch.tolist() == list(range(1, base.EPOCHS + 1))
            and sel["threshold"] == 0.5
            and epoch == int(h.loc[h.iou.idxmax(), "epoch"]),
            f"Wrong selection {p}",
        )
    return params, epoch, g.frame(p / "test.csv")


def table(df):
    rows = []
    for arm, name in NAMES.items():
        fields = []
        for task in TASKS:
            d = df[(df.model == name) & (df.task == task)]
            missing = sorted(set(SEEDS) - set(d.seed))
            if arm == "swin" and task != "pred":
                fields.append(["NA"] * 3)
            elif missing:
                print(name, task, "pending", missing)
                fields.append(["pending"] * 3)
            else:
                check(
                    len(d) == len(SEEDS) and d.parameters.nunique() == 1,
                    "Seed or size mismatch",
                )
                n = d.parameters.iloc[0]
                fields.append(
                    [
                        f"{n/1e6:.1f}M" if n >= 1e6 else f"{n/1e3:.1f}K",
                        f"{d.iou.mean():.2f}",
                        f"{d.f1.mean():.2f}",
                    ]
                )
        params, iou, f1 = zip(*fields)
        rows.append(
            [
                name,
                params[0] if len(set(params)) == 1 else " / ".join(params),
                " / ".join(iou),
                " / ".join(f1),
            ]
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    _, cfg, w = z.protocol.setup(6)
    anchors = {}
    events = []
    for seed in SEEDS:
        for task, epoch, f in reference(args.archive, cfg, w, seed):
            per = summarize(f, task, w, anchors)
            events.append(
                per.reset_index().assign(
                    model=NAMES["vibe"],
                    task=task,
                    seed=seed,
                    epoch=epoch,
                    parameters=635715,
                )
            )
    for arm in (*z.MODELS, "swin"):
        for task in ("pred",) if arm == "swin" else TASKS:
            for seed in SEEDS:
                run = baseline(cfg, w, arm, task, seed)
                if run is None:
                    continue
                params, epoch, f = run
                per = summarize(f, task, w, anchors)
                events.append(
                    per.reset_index().assign(
                        model=NAMES[arm],
                        task=task,
                        seed=seed,
                        epoch=epoch,
                        parameters=params,
                    )
                )
    fires = pd.concat(events, ignore_index=True)
    seeds = fires.groupby(
        ["model", "task", "seed", "epoch", "parameters"], as_index=False
    )[["iou", "f1"]].mean()
    published = pd.DataFrame(PUBLISHED, columns=COLUMNS)
    fitted = table(seeds)
    out = Path(tempfile.mkdtemp(dir=g.ROOT, prefix="ts6-table-ii-"))
    for name, df in [
        ("reported_table3", published),
        ("retrained", fitted),
        ("by_fire", fires),
        ("by_seed", seeds),
    ]:
        g.atomic(df, out / f"{name}.csv")
    print(
        "Zhao et al. (2025), Table 3 | published (%)",
        published.to_string(index=False),
        sep="\n",
    )
    print(
        "Retrained (%) | AF 17/34, BA 20/124, Pred 24/710 | five-seed means",
        fitted.to_string(index=False),
        sep="\n",
    )
    print("New fits", sum(seeds.model.isin([NAMES[m] for m in z.MODELS])), "/ 45")
    print(out)


if __name__ == "__main__":
    main()
