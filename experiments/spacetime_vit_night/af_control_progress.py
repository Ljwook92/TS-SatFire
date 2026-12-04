"""Test AF transfer to frozen TS4 spread. No forecast fitting or test-set selection."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

import af_aspp as af
import af_swap_rank as swap


def aggregate(frames, out):
    rows = []
    for mode, group in frames.groupby("mode", sort=False):
        for cohort, sub in (("all", group), ("growth", group[group.tp + group.fn > 0])):
            for arm, part in sub.groupby("arm", sort=False):
                rows.append(dict(mode=mode, cohort=cohort, arm=arm, **swap.summarize(part)))
    table = pd.DataFrame(rows)
    base = table[table.arm == "CNN_AFBA"].set_index(["mode", "cohort"])
    for key in ("macro_iou", "pooled_iou", "macro_f1", "pooled_f1", "fp", "fn"):
        scale = 1 if key in ("fp", "fn") else 100
        table["delta_" + key + ("_pp" if scale == 100 else "")] = [
            (getattr(r, key) - base.loc[(r.mode, r.cohort), key]) * scale
            for r in table.itertuples()
        ]
    frames.to_csv(out / "test_frames.csv", index=False)
    table.to_csv(out / "test_summary.csv", index=False)
    for key in ("iou", "f1"):
        table[key] = [
            f"{a:.2%} ({b:.2%})" for a, b in zip(table["macro_" + key], table["pooled_" + key])
        ]
    print(
        table[
            [
                "mode",
                "cohort",
                "arm",
                "events",
                "windows",
                "iou",
                "f1",
                "fp",
                "fn",
                "delta_fp",
                "delta_fn",
            ]
        ].to_string(index=False),
        flush=True,
    )


def paired_frames(f, name, include_base):
    def arm(key):
        return f[f.arm == key].set_index(["event", "date"], verify_integrity=True)

    base = arm("old_AF")
    result = []
    for mode, key in (("raw05", "new_AF_raw05"), ("equal_area", "new_AF")):
        proposed = arm(key)
        pd.testing.assert_index_equal(proposed.index, base.index)
        if not (proposed.tp + proposed.fn).equals(base.tp + base.fn):
            raise ValueError("Different verification targets")
        if mode == "equal_area" and not (proposed.tp + proposed.fp).equals(base.tp + base.fp):
            raise ValueError("Predicted pixel counts differ")
        if include_base:
            result.append(base.reset_index().assign(mode=mode, arm="CNN_AFBA"))
        result.append(proposed.reset_index().assign(mode=mode, arm=name))
    return pd.concat(result, ignore_index=True)


@torch.inference_mode()
def run(ref, archive, previous, out, complete, device="cuda"):
    clean = Path((ref / "clean_source").read_text().strip())
    sources = json.loads((ref / "sources.json").read_text())
    cfg = json.loads((previous / "config.json").read_text())
    if (
        Path(cfg["settings"]["clean"]).resolve() != clean.resolve()
        or json.loads((archive / "settings.json").read_text()) != cfg["settings"]
        or swap.digest(clean / "split.csv") != sources["split_sha256"]
        or swap.digest(clean / "best.pt") != sources["vit_sha256"]
    ):
        raise ValueError("AF and CNN sources differ")
    for path, expected in cfg["sources"].items():
        if swap.digest(Path(path)) != expected:
            raise ValueError(f"Changed input: {path}")
    variants = af.COMPLETE if complete else af.VARIANTS
    if cfg["variants"] != json.loads(json.dumps(af.VARIANTS)):
        raise ValueError("Unexpected original ASPP variants")
    checkpoints = {}
    for name, (_, rates) in variants.items():
        folder = out if name == "AF_aux_control" else previous if rates else archive
        checkpoints[name] = folder / name / "best.pt"
    if complete:
        full = json.loads((out / "config.json").read_text())
        if (
            Path(full["previous"]).resolve() != previous.resolve()
            or full["variants"] != json.loads(json.dumps(af.COMPLETE))
            or any(swap.digest(checkpoints[k]) != v for k, v in full["reused"].items())
        ):
            raise ValueError("Wrong completed AF run")
    sys.path.insert(0, str(ref))
    import spread_afba as original

    if Path(original.__file__).resolve() != (ref / "spread_afba.py").resolve():
        raise ValueError("Wrong CNN snapshot")
    train = swap.read_windows(ref, "training_windows.csv", (102, 1408))
    val = swap.read_windows(ref, "val_windows.csv", (13, 226))
    test = swap.read_windows(ref, "test_windows.csv", (24, 730))
    for key in ("component", "event"):
        a, b, c = (set(df[key]) for df in (train, val, test))
        if a & b or b & c or a & c:
            raise ValueError("Overlapping partitions")
    growth = test[test.nan_zero_positives > 0]
    if (growth.event.nunique(), len(growth)) != (21, 551):
        raise ValueError("Unexpected growth cohort")
    dest = out / "fire_progress"
    dest.mkdir(exist_ok=True)
    info = dict(
        reference=str(ref.resolve()),
        cnn=swap.digest(ref / "boundary_afba/best.pt"),
        split=sources["split_sha256"],
        test=swap.digest(ref / "test_windows.csv"),
        af={name: swap.digest(p) for name, p in checkpoints.items()},
    )
    record = dest / "sources.json"
    if record.exists() and json.loads(record.read_text()) != info:
        raise ValueError("Resume sources differ")
    record.write_text(json.dumps(info, indent=2))
    frames = []
    for name, (arm, rates) in variants.items():
        print("Fire Progress |", name, flush=True)
        net = af.PyramidAF(rates) if rates else af.task.TaskViT()
        net = af.restore(net, checkpoints[name], device)
        f, pairs, coverage = swap.forecast(
            original,
            af.task,
            arm,
            clean / "cache",
            archive,
            ref,
            Path(sources["prep"]),
            test,
            device,
            net=net,
            raw=True,
        )
        totals = f[f.arm == "old_AF"][["tp", "fp", "fn"]].sum().tolist()
        if totals != [21438, 37776, 24733]:
            raise ValueError(f"Unexpected frozen CNN totals: {totals}")
        frames.append(paired_frames(f, name, not frames))
        folder = dest / name
        folder.mkdir(exist_ok=True)
        swap.report(f[f.arm != "new_AF_raw05"], pairs, coverage, folder)
    aggregate(pd.concat(frames, ignore_index=True), dest)
    print("Fire Progress results:", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "archive", "previous", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.archive, args.previous, args.out, args.complete)
