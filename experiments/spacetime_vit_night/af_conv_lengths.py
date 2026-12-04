"""Only fit TS4/6 AF_base_control. Reuse TS2 scores, frozen TS4 BA and spread head."""

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import torch

import af_aspp as af
import af_control_progress as progress
import af_swap_rank as swap

CONTROL = "AF_base_control"
RATES = af.VARIANTS[CONTROL][1]
KEY = ["event", "date"]


def calendar(data, cache, role, ts, requested=None):
    """Preserve issue dates and temporal offsets. Empty slots have no valid keys or labels."""
    meta = pd.read_csv(cache / "manifest.csv", dtype={"event": str})
    lookup = {(r.event, r.date): r for r in meta[meta.role == role].itertuples()}
    ends = requested if requested is not None else [(e, w[-1].date) for e, _, w in data.windows]
    windows = []
    for event, day in ends:
        end = date.fromisoformat(day)
        w = [
            lookup.get((event, (end - timedelta(days=i)).isoformat())) for i in reversed(range(ts))
        ]
        if w[-1] is None:
            raise ValueError(f"Missing issue date {event}/{day}")
        windows.append((event, role, w))
    data.windows = windows
    return data


def spread_data(cache, extra, rows, ts):
    data = af.task.Images(cache, extra, "test_ba", "AF_base", "dense", ts=ts)
    calendar(data, cache, "test_ba", ts, zip(rows.event, rows.last_input))
    swap.input_indices(data, rows, masked_history=True)
    for event, _, w in data.windows:
        for r in w:
            if r is not None and not (cache / r.file).is_file():
                raise FileNotFoundError(cache / r.file)
    return data


def check_spread(frame, test):
    ref = test.set_index(["event", "target_date"]).nan_zero_positives.sort_index()
    ref.index.names = KEY
    if set(frame["mode"]) != {"raw05", "equal_area"}:
        raise ValueError("Expected both decision rules")
    for mode, part in frame.groupby("mode"):
        if set(part.arm) != {"CNN_AFBA", "TS2_Conv", "TS4_Conv", "TS6_Conv"}:
            raise ValueError("Missing model")
        base = part[part.arm == "CNN_AFBA"].set_index(KEY).sort_index()
        if base[["tp", "fp", "fn"]].sum().tolist() != [21438, 37776, 24733]:
            raise ValueError("Unexpected CNN totals")
        for _, g in part.groupby("arm"):
            g = g.set_index(KEY, verify_integrity=True).sort_index()
            if not (g.tp + g.fn).equals(ref):
                raise ValueError("Mismatched spread targets or dates")
            if mode == "equal_area" and not (g.tp + g.fp).equals(base.tp + base.fp):
                raise ValueError("Daily prediction counts differ")


def af_table(frames, out, targets):
    rows = []
    truth = None
    for arm, g in frames.groupby("arm", sort=False):
        t = g.set_index(KEY, verify_integrity=True).sort_index()
        if set(t.index) != targets:
            raise ValueError("Unpaired AF dates")
        actual = t.tp + t.fn
        if truth is not None and not actual.equals(truth):
            raise ValueError("AF labels differ")
        truth = actual
        m = swap.summarize(g)
        tp = m["tp"]
        rows.append(
            dict(arm=arm, **m, precision=tp / max(1, tp + m["fp"]), recall=tp / (tp + m["fn"]))
        )
    s = pd.DataFrame(rows)
    s.to_csv(out / "af_summary.csv", index=False)
    frames.to_csv(out / "af_frames.csv", index=False)
    for metric in ("iou", "f1"):
        s[metric] = [
            f"{a:.2%} ({b:.2%})" for a, b in zip(s["macro_" + metric], s["pooled_" + metric])
        ]
    for col in ("precision", "recall"):
        s[col] = s[col].map("{:.2%}".format)
    print(
        "AF | last day, threshold 0.5",
        s[["arm", "events", "windows", "iou", "f1", "precision", "recall", "fp", "fn"]].to_string(
            index=False
        ),
        sep="\n",
        flush=True,
    )


def run(args):
    ref, previous, saved, archive, out = (
        args.reference,
        args.previous,
        args.saved,
        args.archive,
        args.out,
    )
    clean = Path((ref / "clean_source").read_text().strip())
    cache, extra = clean / "cache", archive / "extra"
    settings, targets, hashes = af.audit(clean, archive)
    cfg = json.loads((previous / "config.json").read_text())
    sources = json.loads((ref / "sources.json").read_text())
    saved_info = json.loads((saved / "sources.json").read_text())
    if (
        settings != cfg["settings"]
        or cfg["variants"][CONTROL] != ["AF_base", list(RATES)]
        or Path(saved_info["reference"]).resolve() != ref.resolve()
        or saved_info["cnn"] != swap.digest(ref / "boundary_afba/best.pt")
        or saved_info["af"][CONTROL] != swap.digest(previous / CONTROL / "best.pt")
        or saved_info["test"] != swap.digest(ref / "test_windows.csv")
        or not saved_info["split"] == sources["split_sha256"] == swap.digest(clean / "split.csv")
    ):
        raise ValueError("The TS2 control or frozen forecast sources differ")
    for p in (cache / "manifest.csv", cache / "norm.npz", archive / "settings.json"):
        if cfg["sources"][str(p.resolve())] != swap.digest(p):
            raise ValueError(f"Changed source {p}")
    test = swap.read_windows(ref, "test_windows.csv", (24, 730))
    growth = test[test.nan_zero_positives > 0]
    if (growth.event.nunique(), len(growth)) != (21, 551):
        raise ValueError("Wrong growth cohort")
    old = pd.read_csv(saved / "test_frames.csv", dtype={"event": str})
    old = old[old.arm.isin(["CNN_AFBA", CONTROL])].replace({"arm": {CONTROL: "TS2_Conv"}})
    old_af = pd.read_csv(previous / "test_frames.csv", dtype={"event": str})
    old_af = old_af[
        (old_af.arm == CONTROL) & (old_af.protocol == "last_day") & (old_af["mode"] == "fixed_05")
    ].assign(arm="TS2_Conv")
    if set(zip(old_af.event, old_af.date)) != targets or len(old_af) != len(targets):
        raise ValueError("Missing archived AF dates")
    if len(old) != 4 * len(test):
        raise ValueError("Missing TS2 or frozen CNN scores")
    sys.path.insert(0, str(ref))
    import spread_afba as original

    if Path(original.__file__).resolve() != (ref / "spread_afba.py").resolve():
        raise ValueError("Wrong spread snapshot")
    args.epochs, args.batch, args.lr = (settings[k] for k in ("epochs", "batch", "lr"))
    run_info = dict(
        seed=cfg["seed"],
        settings=settings,
        source=saved_info,
        previous=str(previous.resolve()),
        saved=str(saved.resolve()),
        prep=sources["prep"],
        new_lengths=[4, 6],
        hashes={
            str(f.resolve()): swap.digest(f)
            for f in [
                saved / "test_frames.csv",
                previous / "test_frames.csv",
                cache / "manifest.csv",
                cache / "norm.npz",
                ref / "spread_afba.py",
            ]
        },
    )
    record = out / "config.json"
    if record.exists() and json.loads(record.read_text()) != run_info:
        raise ValueError("Resume sources differ")
    record.write_text(json.dumps(run_info, indent=2))
    inputs = {ts: spread_data(cache, extra, test, ts) for ts in (4, 6)}
    coverage = (
        test[["event", "target_date", "last_input"]].rename(columns={"target_date": "date"}).copy()
    )
    coverage["six_day_mask"] = [
        "".join("1" if r is not None else "0" for r in w) for _, _, w in inputs[6].windows
    ]
    coverage.to_csv(out / "history.csv", index=False)
    print(
        "History masks (oldest to latest)",
        coverage.six_day_mask.value_counts().to_dict(),
        flush=True,
    )
    print("Reuse archived TS2 scores. Train only TS4 and TS6 Conv.", flush=True)
    forecasts, active = [old], [old_af]
    for ts in (4, 6):
        name = f"TS{ts}_Conv"
        folder = out / name
        folder.mkdir(exist_ok=True)
        torch.manual_seed(cfg["seed"])
        model = af.PyramidAF(RATES, ts=ts).to(args.device)
        if (folder / "best.pt").is_file():
            print("Restore", name, flush=True)
            model = af.restore(model, folder / "best.pt", args.device)
        else:

            def images(role, protocol):
                ds = af.task.Images(cache, extra, role, "AF_base", protocol, ts=ts)
                return calendar(ds, cache, role, ts)

            af.task.fit(
                model, images("train", "train"), images("val", "paper"), folder, False, args
            )
        model.eval()
        data = af.task.Images(cache, extra, "test_af", "AF_base", "dense", ts=ts)
        calendar(data, cache, "test_af", ts, sorted(targets))
        if any(None in w for _, _, w in data.windows):
            raise ValueError("Incomplete AF history on a common date")
        m = af.measure({name: model}, data, args, "last_day", {name: 0.0}, hashes)
        active.append(m[m["mode"] == "fixed_05"])
        active[-1].to_csv(folder / "af_frames.csv", index=False)
        with torch.inference_mode():
            f, p, c = swap.forecast(
                original,
                af.task,
                "AF_base",
                cache,
                archive,
                ref,
                Path(sources["prep"]),
                test,
                args.device,
                net=model,
                raw=True,
                af_data=inputs[ts],
            )
        replay = progress.paired_frames(f, name, True)
        cols = ["mode", "event", "date", "tp", "fp", "fn"]

        def cnn(t):
            return t.loc[t.arm == "CNN_AFBA", cols].sort_values(cols[:3]).reset_index(drop=True)

        pd.testing.assert_frame_equal(cnn(old), cnn(replay))
        forecasts.append(replay[replay.arm == name])
        forecasts[-1].to_csv(folder / "test_frames.csv", index=False)
        swap.report(f[f.arm != "new_AF_raw05"], p, c, folder)
    af_table(pd.concat(active, ignore_index=True), out, targets)
    frames = pd.concat(forecasts, ignore_index=True)
    check_spread(frames, test)
    print("Official Fire Progress | 24 fires, 730 windows", flush=True)
    progress.aggregate(frames, out)
    common = out / "complete_six_days"
    common.mkdir(exist_ok=True)
    matched = frames.merge(
        coverage[coverage.six_day_mask == "111111"][KEY], on=KEY, validate="many_to_one"
    )
    print("Fire Progress | complete six-day histories only", flush=True)
    progress.aggregate(matched, common)
    print("Results:", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "archive", "previous", "saved", "out"):
        parser.add_argument(key, type=Path)
    opts = parser.parse_args()
    opts.device = "cuda"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    run(opts)
