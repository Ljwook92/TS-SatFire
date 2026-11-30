"""Fit only the missing TS4 heads and pair them with the original official test predictions."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def read_windows(reference, filename, expected):
    rows = pd.read_csv(reference / filename, dtype={"event": str})
    if (rows.event.nunique(), len(rows)) != expected or rows.duplicated(["event", "target_date"]).any():
        raise ValueError(f"Unexpected event/dates in {filename}")
    if not (pd.to_datetime(rows.target_date) - pd.to_datetime(rows.last_input)).dt.days.eq(1).all():
        raise ValueError(f"Unexpected lead time in {filename}")
    return rows


def summarize(frames):
    result = []
    for cohort, part in [("all", frames), ("growth", frames[frames.tp + frames.fn > 0])]:
        for arm, g in part.groupby("arm", sort=False):
            tp, fp, fn = g[["tp", "fp", "fn"]].sum()
            union = g.tp + g.fp + g.fn
            daily = g.tp.div(union.where(union > 0)).fillna(1)
            result.append(dict(cohort=cohort, arm=arm, events=g.event.nunique(), windows=len(g),
                               macro=daily.groupby(g.event).mean().mean(), pooled=tp/(tp+fp+fn),
                               tp=tp, fp=fp, fn=fn))
    return pd.DataFrame(result)


def pair(frame, keys, truth):
    out = frame.set_index(["event", "date"], verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(out.index, keys)
    np.testing.assert_array_equal((out.tp + out.fn).values, truth)
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref, dest = args.reference, args.output
    dest.mkdir(exist_ok=True)
    config = json.loads((ref / "sources.json").read_text())
    prep = Path(config["prep"])
    clean = Path((ref / "clean_source").read_text().strip())
    snap = Path((clean / "source").read_text().strip()) / "lengths_2_4_6/code"
    sys.path[:0] = list(map(str, (ref, snap, snap / "shared", prep / "code")))
    import spread_afba as original

    if Path(original.__file__).resolve() != (ref / "spread_afba.py").resolve():
        raise ValueError("Expected the original run's training code")
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    train = read_windows(ref, "training_windows.csv", (102, 1408))
    valid = read_windows(ref, "val_windows.csv", (13, 226))
    test = read_windows(ref, "test_windows.csv", (24, 730))
    for field in ("event", "component"):
        groups = [set(x[field].astype(str)) for x in (train, valid, test)]
        if any(groups[i] & groups[j] for i, j in ((0,1), (0,2), (1,2))):
            raise ValueError(f"Split overlap: {field}")
    windows = test.rename(columns={"target_date": "date"}).set_index(["event","date"]).sort_index()
    keys, truth = windows.index, windows.nan_zero_positives.values
    if ((truth > 0).sum(), windows[truth > 0].index.get_level_values("event").nunique()) != (551, 21):
        raise ValueError("Unexpected growth cohort")
    archived = pd.read_csv(ref / "test_frames.csv", dtype={"event": str})
    arms = {}
    for name, label in (("boundary", "none"), ("boundary_afba", "AF+BA")):
        arms[label] = pair(archived[archived.arm == name], keys, truth).assign(arm=label)

    class SingleMap(original.Forecasts):
        def __init__(self, rows, exclude):
            super().__init__(rows, prep / "cache", ref / "inputs", True)
            self.exclude = exclude

        def inputs(self, row):
            x, past, owner = super().inputs(row)
            if x.shape[0] != 86:
                raise ValueError("Unknown CNN input schema")
            x[self.exclude].zero_()
            return x, past, owner

    for name, exclude in (("AF", -1), ("BA", -2)):
        head_path = dest / name
        head_path.mkdir(exist_ok=True)
        if not (head_path / "best.pt").is_file():
            original.fit_head(SingleMap(train, exclude), SingleMap(valid, exclude), head_path, "cuda")
        head = original.SpreadCNN().cuda()
        ck = torch.load(head_path / "best.pt", map_location="cpu", weights_only=True)
        head.load_state_dict(ck["model"])
        f = original.evaluate(head, SingleMap(test, exclude), "cuda")
        arms[name] = pair(f, keys, truth).assign(arm=name)
    frames = pd.concat([arms[k] for k in ("none", "AF", "BA", "AF+BA")], ignore_index=True)
    table = summarize(frames)
    frames.to_csv(dest / "frames.csv", index=False)
    table.to_csv(dest / "summary.csv", index=False)
    table["사건별 평균 IoU (pooled IoU)"] = [f"{m:.2%} ({p:.2%})" for m,p in zip(table.macro, table.pooled)]
    print(table[["cohort","arm","events","windows","사건별 평균 IoU (pooled IoU)","fp","fn"]].to_string(index=False))
    print("Results:", dest)


if __name__ == "__main__":
    main()
