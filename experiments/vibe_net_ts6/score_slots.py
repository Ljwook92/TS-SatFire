"""Re-score TS6 AF/BA without retraining or changing checkpoint selection."""

import argparse
from pathlib import Path
import tempfile
import zhao_three as z
from train import SEEDS, g, check, pd, torch

KEY = ["event", "window", "slot"]
COUNTS = ["known", "tp", "fp", "fn"]
SIZES = {"AF": (204, 0, 17, 204, 17, 34), "BA": (918, 180, 21, 738, 20, 124)}


def score(f, task):
    check(
        f.task.eq(task).all() and not f.duplicated(KEY).any(),
        "Wrong task or duplicate slots",
    )
    check(
        f.slot.between(0, 5).all() and f.groupby(KEY[:2]).size().eq(6).all(),
        "Incomplete windows",
    )
    check(
        f[COUNTS].ge(0).all().all()
        and f.known.le(65536).all()
        and (f.tp + f.fp + f.fn <= f.known).all(),
        "Invalid pixel counts",
    )
    f = f.copy()
    # In the reference, fully unknown slots become two empty maps.
    for name, num in (("iou", f.tp), ("f1", 2 * f.tp)):
        den = num + f.fp + f.fn
        f[name] = (num / den).where(den.ne(0), 1.0)
    valid = f[f.known.gt(0)]
    last = valid[valid.slot.eq(5)]
    check(
        (
            len(f),
            len(f) - len(valid),
            valid.event.nunique(),
            len(valid),
            last.event.nunique(),
            len(last),
        )
        == SIZES[task],
        "Coverage mismatch",
    )
    check(f.event.nunique() == (24 if task == "BA" else 17), "Unexpected test fires")
    for cohort, data in [("all_slots", f), ("valid_slots", valid), ("last_slot", last)]:
        per = data.groupby("event")[["iou", "f1"]].mean() * 100
        yield cohort, per.assign(
            slots=data.groupby("event").size(),
            unknown=data.known.eq(0).groupby(data.event).sum(),
        )


@torch.inference_mode()
def replay(ref, cfg, ds, arm, task, seed):
    name = task.lower()
    folder = z.folder(arm, name, seed)
    model = z.build(arm, name)
    z.verify_settings(
        folder,
        dict(
            z.settings(cfg, arm, name, seed),
            parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        ),
    )
    best = ref.r.load(folder / "best.pt")
    check(
        best["row"] == g.read(folder / "selection.json"),
        "Checkpoint selection mismatch",
    )
    model.load_state_dict(best["model"])
    model.cuda().eval()
    rows = []
    for b in ref.r.loader(ds):
        event = b["event"][0]
        logits, y, ok = z.forward(model, ref.r.move(b, "cuda"), name)
        prob = logits[0].sigmoid().cpu().numpy()
        for i, k in enumerate(b["indices"][0].tolist()):
            mask = ok[0, i].cpu().numpy()
            rows.append(
                dict(
                    task=task,
                    event=event,
                    window=int(b["window"][0]),
                    slot=i,
                    date=str(ref.d.dates[event][k]),
                    known=int(mask.sum()),
                    **ref.r.counts(prob[i], y[0, i].cpu().numpy(), mask, 0.5),
                )
            )
    f = pd.DataFrame(rows)
    old = g.frame(folder / "test.csv").set_index(g.KEY).sort_index()
    last = (
        f[f.slot.eq(5) & f.known.gt(0)]
        .rename(columns={"date": "target_date"})
        .set_index(g.KEY)
        .sort_index()
    )
    check(old.index.equals(last.index), "Last-slot dates differ")
    print(
        arm,
        task,
        seed,
        "last-slot count differences",
        int((old[COUNTS[1:]] != last[COUNTS[1:]]).any(axis=1).sum()),
    )
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--baselines", action="store_true")
    a = parser.parse_args()
    out = Path(tempfile.mkdtemp(dir=g.ROOT, prefix="ts6-slot-report-"))
    print(out)
    if a.baselines:
        ref, cfg, w = z.protocol.setup(6)
    rows = []
    for task in SIZES:
        anchor = None
        if a.baselines:
            ds = z.datasets(ref, w, task.lower())[2]
        for arm in ("ViBE-Net", *z.MODELS) if a.baselines else ("ViBE-Net",):
            for seed in SEEDS:
                if arm == "ViBE-Net":
                    f = g.frame(a.archive / f"{seed}-{task}.csv")
                else:
                    if not (z.folder(arm, task.lower(), seed) / "test.csv").exists():
                        print("Pending", arm, task, seed)
                        continue
                    f = replay(ref, cfg, ds, arm, task, seed)
                    g.atomic(f, out / f"{arm}-{seed}-{task}.csv")
                ids = (
                    f.assign(positive=f.tp + f.fn)
                    .set_index(KEY)[["date", "known", "positive"]]
                    .sort_index()
                )
                if anchor is None:
                    anchor = ids
                pd.testing.assert_frame_equal(anchor, ids, check_dtype=False)
                for cohort, per in score(f, task):
                    rows.append(
                        per.reset_index().assign(
                            model=arm, seed=seed, task=task, cohort=cohort
                        )
                    )
    by_fire = pd.concat(rows, ignore_index=True)
    keys = ["model", "task", "cohort"]
    by_seed = by_fire.groupby(keys + ["seed"], as_index=False).agg(
        fires=("event", "size"),
        slots=("slots", "sum"),
        unknown=("unknown", "sum"),
        iou=("iou", "mean"),
        f1=("f1", "mean"),
    )
    summary = by_seed.groupby(keys + ["fires", "slots", "unknown"], as_index=False).agg(
        n=("seed", "size"), iou=("iou", "mean"), f1=("f1", "mean")
    )
    for name, df in [("by_fire", by_fire), ("by_seed", by_seed), ("summary", summary)]:
        g.atomic(df, out / f"{name}.csv")
    print(summary.round(4).to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
