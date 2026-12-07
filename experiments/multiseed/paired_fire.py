"""Paired event-cluster percentile intervals for TS6. No GPU or model imports."""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

RUNS = (
    Path(os.environ.get("SATFIRE_ROOT", "/home/jlc3q/data/SatFire"))
    / "spacetime_vit_runs"
)
MAIN = RUNS / "firevibe-ts6-seeds-v1"
EXTRA = RUNS / "firevibe-ts6-single-v1"
CONTROLS = ("no_boundary", "direct31", "direct27", "convlstm", "patchwise", "swin")
NEW = ("af_only", "ba_only")
KEY = ["event", "target_date"]
METRICS = ["iou", "f1"]
SEEDS = range(4211, 4216)


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def read(p):
    return pd.read_csv(p, dtype={"event": str, "target_date": str})


def reference(p):
    w = read(p)
    w = (
        w[(w.role == "test_ba") & (w.ts == 6)]
        .set_index(KEY, verify_integrity=True)
        .sort_index()
    )
    y = w.nan_zero_positives
    require(
        (
            len(y),
            y.index.get_level_values(0).nunique(),
            int(y.sum()),
            int((y > 0).sum()),
            y[y > 0].index.get_level_values(0).nunique(),
        )
        == (710, 24, 43926, 534, 21),
        "Invalid TS6 reference",
    )
    return y


def scores(p, y):
    z = read(p).set_index(KEY, verify_integrity=True).sort_index()
    require(
        z.index.equals(y.index) and np.array_equal(z.tp + z.fn, y),
        f"Target mismatch {p}",
    )
    counts = z[["tp", "fp", "fn"]].to_numpy()
    require(
        np.isfinite(counts).all()
        and (counts >= 0).all()
        and (counts == np.floor(counts)).all(),
        p,
    )
    for c, k in (("iou", 1), ("f1", 2)):
        den = k * z.tp + z.fp + z.fn
        require(
            np.allclose(z[c], (k * z.tp / den).fillna(1), atol=1e-8, rtol=0),
            f"Invalid {c} in {p}",
        )
    return {
        cohort: z.loc[mask, METRICS].groupby(level="event").mean()
        for cohort, mask in (("all", y >= 0), ("growth", y > 0))
    }


def compute(data, controls, draws=50000, rngseed=4211):
    rng = np.random.default_rng(rngseed)
    results = []
    per_fire = []
    for cohort, nw in (("all", 710), ("growth", 534)):
        base = data["firevibe"][cohort]
        # Reuse each sampled list of events for both arms and all seeds.
        ix = rng.integers(0, len(base), size=(draws, len(base)))
        for a in controls:
            other = data[a][cohort]
            require(base.index.equals(other.index), "Unmatched fires")
            delta = (base - other) * 100
            sims = delta.to_numpy()[ix].mean(axis=1)
            lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
            for j, k in enumerate(METRICS):
                vals = delta[k]
                results.append(
                    dict(
                        cohort=cohort,
                        control=a,
                        metric=k,
                        events=len(vals),
                        windows=nw,
                        ours_pct=base[k].mean() * 100,
                        control_pct=other[k].mean() * 100,
                        delta_pp=vals.mean(),
                        lo95_pp=lo[j],
                        hi95_pp=hi[j],
                        wins=int((vals > 1e-10).sum()),
                        ties=int((vals.abs() <= 1e-10).sum()),
                        losses=int((vals < -1e-10).sum()),
                        loo_min_pp=((vals.sum() - vals) / (len(vals) - 1)).min(),
                        loo_max_pp=((vals.sum() - vals) / (len(vals) - 1)).max(),
                    )
                )
            per_fire.append(
                delta.add_suffix("_delta_pp")
                .reset_index()
                .assign(cohort=cohort, control=a)
            )
    return pd.DataFrame(results), pd.concat(per_fire, ignore_index=True)


def save(df, path):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=50000)
    ap.add_argument("--include-single", action="store_true")
    ap.add_argument("--root", type=Path, default=MAIN)
    ap.add_argument("--single-root", type=Path, default=EXTRA)
    ap.add_argument(
        "--windows", type=Path, default=RUNS / "reference-qufIYk/spread_windows.csv"
    )
    opt = ap.parse_args()
    require(opt.draws >= 1000, "Use at least 1000 draws")
    y = reference(opt.windows)
    controls = CONTROLS + (NEW if opt.include_single else ())
    output = opt.root / (
        "paired_fires_with_single" if opt.include_single else "paired_fires"
    )
    results = []
    events = []
    summary = []
    for tag in ("best", "last"):
        data = {}
        for a in ("firevibe", *controls):
            allseeds = []
            for s in SEEDS:
                folder = (opt.single_root if a in NEW else opt.root) / str(s) / a
                f = scores(folder / (tag + "_test_ba.csv"), y)
                m = read(folder / "metrics.csv")
                for c in f:
                    q = m[
                        (m.seed == s)
                        & (m.arm == a)
                        & (m.checkpoint == tag)
                        & (m.split == "test_ba")
                        & (m.cohort == c)
                        & (m.threshold == 0.5)
                    ]
                    require(
                        len(q) == 1
                        and np.allclose(
                            f[c].mean().to_numpy(),
                            q[["macro_iou", "macro_f1"]].values[0],
                            rtol=0,
                            atol=1e-8,
                        ),
                        f"Run mismatch {folder}",
                    )
                allseeds.append(f)
            for c in ("all", "growth"):
                vals = np.array([z[c].mean().to_numpy() for z in allseeds]) * 100
                summary.append(
                    dict(
                        arm=a,
                        checkpoint=tag,
                        cohort=c,
                        seeds=len(vals),
                        iou_pct=vals[:, 0].mean(),
                        iou_sd_pp=vals[:, 0].std(ddof=1),
                        f1_pct=vals[:, 1].mean(),
                        f1_sd_pp=vals[:, 1].std(ddof=1),
                    )
                )
            data[a] = {
                c: sum(z[c] for z in allseeds) / len(SEEDS) for c in ("all", "growth")
            }
        tab, detail = compute(data, controls, opt.draws)
        results.append(
            tab.assign(checkpoint=tag, seeds=5, draws=opt.draws, bootstrap_seed=4211)
        )
        events.append(detail.assign(checkpoint=tag))
    out = pd.concat(results, ignore_index=True)
    output.mkdir(exist_ok=True, parents=True)
    save(out, output / "intervals.csv")
    save(pd.DataFrame(summary), output / "summary.csv")
    save(pd.concat(events, ignore_index=True), output / "per_fire.csv")
    print(
        out[(out.checkpoint == "best") & (out.metric == "iou")][
            [
                "cohort",
                "control",
                "delta_pp",
                "lo95_pp",
                "hi95_pp",
                "wins",
                "ties",
                "losses",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        "Pointwise paired 95% percentile intervals, FireViBE minus control (pp).",
        output,
    )


if __name__ == "__main__":
    main()
