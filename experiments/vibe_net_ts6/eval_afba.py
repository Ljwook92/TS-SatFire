"""Evaluate the two detection heads of the five final TS6 full-pixel models."""

import argparse
import ast
from pathlib import Path
import tempfile

import train as base
from d19_clean import check, np, pd
import torch

g = base.g
# Raw slots, fires, unknown slots, final valid slots, final fires
EXPECTED = {"AF": (204, 17, 0, 34, 17), "BA": (918, 24, 180, 124, 20)}


def restore(ref, cfg, seed, test, device):
    src = base.dest(seed)
    settings = g.read(src / "settings.json")
    check(
        settings["eligible_mask"] is False
        and settings["seed"] == seed
        and settings["base"] == cfg
        and settings["threshold"] == 0.5
        and settings["spread_epochs"] == 20
        and settings["env_stats"] == g.sha(base.OUT / "stats.npy")
        and settings["windows"] == g.sha(g.SRC[6] / "spread_windows.csv"),
        f"Unexpected full-pixel settings: {src}",
    )
    saved = base.score(src, test)
    path = src / "best.pt"
    ck = ref.r.load(path)
    state = ck.pop("model")
    check(
        ck == g.read(src / "selection.json")
        and (ck["ts"], ck["stage"], ck["mode"], ck["temporal"], ck["threshold"])
        == (6, "spread", "boundary_only", "mean", 0.5),
        f"Wrong checkpoint: {src}",
    )
    ref.r.SEED = seed
    net = g.build(
        ref,
        base.SPEC,
        {k[4:]: v for k, v in state.items() if k.startswith("vit.")},
        "no_d",
    )
    net.load_state_dict(state, strict=True)
    check(
        sum(p.numel() for p in net.parameters()) == 635715, "Unexpected parameter count"
    )
    meta = dict(
        seed=seed, epoch=saved["epoch"], checkpoint=str(path), sha256=g.sha(path)
    )
    print("PASS", seed, "epoch", saved["epoch"], path, flush=True)
    return net.eval().requires_grad_(False).to(device), meta


def cohorts(f, task, aliases):
    valid = f.loc[f.known.gt(0)]
    last = valid.loc[valid.slot.eq(5)]
    actual = (
        len(f),
        f.event.nunique(),
        int(f.known.eq(0).sum()),
        len(last),
        last.event.nunique(),
    )
    check(actual == EXPECTED[task], f"{task} coverage changed: {actual}")
    check(not last.duplicated(["event", "date"]).any(), "Repeated final date")
    check(np.isfinite(valid[["iou", "f1"]]).all().all(), "Nonfinite valid scores")
    groups = {"last_slot": last, "valid_slots": valid}
    if task == "AF":
        for key, data in list(groups.items()):
            clean = data[~data.event.isin(aliases)]
            check(clean.event.nunique() == 14, "Check AF overlap file")
            groups[key + "_excluding_overlap"] = clean
    return groups


def summarize(rows):
    f = pd.DataFrame(rows)
    keys = ["task", "cohort", "fires", "slots", "dates"]
    check(
        not f.duplicated(["task", "cohort", "seed"]).any()
        and len(f) == 30
        and f.groupby(keys).seed.nunique().eq(5).all(),
        "Incomplete seed groups",
    )
    summary = f.groupby(keys)[["iou", "f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(k) for k in summary.columns]
    return summary.reset_index()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="Check five checkpoints and a sample of each task",
    )
    args = ap.parse_args()
    check(torch.cuda.is_available(), "Run inside a GPU allocation")
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    test = w[w.role.eq("test_ba")]
    check(
        len(test) == 710
        and test.event.nunique() == 24
        and test.nan_zero_positives.sum() == 43926,
        "Spread inventory",
    )
    path = g.SRC[6] / "detection_windows.csv"
    check(
        g.sha(path) == g.read(base.OUT / "inputs.json")["detection"],
        "Detection manifest changed",
    )
    stats = np.load(base.OUT / "stats.npy")
    check(
        np.array_equal(stats[:, :26], np.load(g.CACHE / "stats.npy")[:, :26]),
        "VIIRS stats changed",
    )
    det = g.frame(path)
    det = det[det.ts.eq(6) & det.role.isin(["test_af", "test_ba"])].copy()
    det["indices"] = det.indices.map(ast.literal_eval)
    aliases = set(pd.read_csv(g.SRC[6] / "af_overlap.csv", dtype=str).test_event)
    datasets = {}
    for task in EXPECTED:
        f = det[det.role.eq("test_" + task.lower())]
        check(
            len(f) * 6 == EXPECTED[task][0]
            and f.event.nunique() == EXPECTED[task][1]
            and not f.duplicated(["event", "window"]).any(),
            "Wrong " + task + " windows",
        )
        datasets[task] = g.Detection8(f, g.CACHE, stats)
    if not args.check:
        out = Path(tempfile.mkdtemp(prefix="vibe-net-ts6-fullpixel-afba-", dir=g.ROOT))
        print("Output", out, flush=True)
    rows = []
    events = []
    for seed in base.SEEDS:
        model, meta = restore(ref, cfg, seed, test, "cuda")
        for task, ds in datasets.items():
            if args.check:
                sample = g.Detection8(pd.DataFrame(ds.rows[:1]), g.CACHE, stats)
                sample_scores = ref.detection(model.vit, sample, "cuda", [task])
                check(len(sample_scores) == 6, "Bad forward")
                continue
            f = ref.detection(model.vit, ds, "cuda", [task])
            f.loc[f.known.eq(0), ["iou", "f1"]] = np.nan
            groups = cohorts(f, task, aliases)
            g.atomic(f, out / f"{seed}-{task}.csv")
            for name, data in groups.items():
                per = data.groupby("event")[["iou", "f1"]].mean() * 100
                events.append(
                    per.reset_index().assign(seed=seed, task=task, cohort=name)
                )
                rows.append(
                    dict(
                        **meta,
                        task=task,
                        cohort=name,
                        fires=len(per),
                        slots=len(data),
                        dates=len(data.drop_duplicates(["event", "date"])),
                        **per.mean().to_dict(),
                    )
                )
            print(
                seed,
                task,
                "valid slots",
                len(groups["valid_slots"]),
                "last",
                len(groups["last_slot"]),
                flush=True,
            )
        del model
    if args.check:
        print("PASS 5/5 checkpoints and AF/BA sample forwards")
        return
    summary = summarize(rows)
    table = summary[summary.cohort == "last_slot"]
    g.atomic(pd.DataFrame(rows), out / "by_seed.csv")
    g.atomic(pd.concat(events, ignore_index=True), out / "by_fire.csv")
    g.atomic(summary, out / "summary.csv")
    g.atomic(table, out / "table_ii_last_slot.csv")
    print("All cohorts (%)", summary.round(4).to_string(index=False), sep="\n")
    print(
        "Table II | last slot | five-seed mean and sample SD (%)",
        table.round(4).to_string(index=False),
        out,
        sep="\n",
    )


if __name__ == "__main__":
    main()
