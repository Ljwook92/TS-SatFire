"""Paired, date-as-of observed versus ViT state maps for the existing TS4 spread CNN."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window

CROP = Window(128, 128, 256, 256)
COMBINATIONS = {"AF": (True, False), "BA": (False, True), "AF+BA": (True, True)}


def collect_event(folder, dates, grid):
    cumulative = np.zeros((256, 256), bool)
    result, audit = {}, []
    for path in sorted(folder.glob("[0-9]*.tif")):
        day = path.name[:10]
        if day > max(dates):
            break
        with rasterio.open(path) as ds:
            if ds.descriptions[6:8] != ("af", "first"):
                raise ValueError(f"Unexpected observation bands in {path}")
            if ds.crs != CRS.from_wkt(grid["crs"]) or not np.allclose(
                tuple(ds.window_transform(CROP))[:6], grid["affine"], rtol=0, atol=1e-10
            ):
                raise ValueError(f"Crop/grid mismatch in {path}")
            a = ds.read([7, 8], window=CROP, masked=True).astype("float32").filled(np.nan)
        if a.shape != (2, 256, 256):
            raise ValueError(f"Short crop in {path}")
        valid = np.isfinite(a)
        af, perimeter = valid & (a > 0)
        cumulative |= af | perimeter
        if day in dates:
            if day in result:
                raise ValueError(f"Duplicate observation on {day}: {folder}")
            result[day] = np.packbits(np.stack([af, cumulative]), axis=-1)
            audit.append(dict(last_input=day, af_finite=int(valid[0].sum()),
                              perimeter_finite=int(valid[1].sum()), af=int(af.sum()),
                              perimeter=int(perimeter.sum()), cumulative_ba=int(cumulative.sum())))
    if result.keys() != dates:
        raise ValueError(f"Missing {folder} input dates: {dates-result.keys()}")
    return result, audit


def load_observations(rows, raw, cache):
    observations, audit = {}, []
    for event, group in rows.groupby("event"):
        grid = json.loads((cache / event / "grid.json").read_text())
        maps, records = collect_event(raw / event / "VIIRS_Day", set(group.last_input), grid)
        observations.update({(event, day): arr for day, arr in maps.items()})
        audit.extend(dict(event=event, **r) for r in records)
    return observations, pd.DataFrame(audit)


def compare(frames, dest):
    from official_af_ba_arms import summarize

    frames.to_csv(dest / "test_frames.csv", index=False)
    table = summarize(frames)
    for baseline in ("none", "matched_vit"):
        cols = ["macro", "pooled", "fp", "fn"]
        lookup = table.set_index(["cohort", "arm"])[cols]
        other = [arm.replace("obs_", "vit_") if baseline == "matched_vit" else "none"
                 for arm in table.arm]
        refs = lookup.loc[list(zip(table.cohort, other))].reset_index(drop=True)
        for col in cols:
            rate = col in {"macro", "pooled"}
            table[f"delta_{col}{'_pp' if rate else ''}_vs_{baseline}"] = (
                table[col] - refs[col]) * (100 if rate else 1)
    table.to_csv(dest / "summary.csv", index=False)
    table["사건별 평균 IoU (pooled IoU)"] = [f"{m:.2%} ({p:.2%})" for m,p in zip(table.macro, table.pooled)]
    print(table[["cohort","arm","events","windows","사건별 평균 IoU (pooled IoU)","fp","fn",
                 "delta_macro_pp_vs_matched_vit","delta_pooled_pp_vs_matched_vit",
                 "delta_fp_vs_matched_vit","delta_fn_vs_matched_vit"]].round(4).to_string(index=False))


def main():
    import torch
    from official_af_ba_arms import pair, read_windows

    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "vit_comparison", "output"):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    ref, vit, out = args.reference, args.vit_comparison, args.output
    if vit.resolve().parent != ref.resolve():
        raise ValueError("ViT comparator must come from the same forecast run")
    out.mkdir(exist_ok=True)
    config = json.loads((ref / "sources.json").read_text())
    clean = Path((ref / "clean_source").read_text().strip())
    snap = Path((clean / "source").read_text().strip()) / "lengths_2_4_6/code"
    prep, raw = Path(config["prep"]), Path(config["raw"])
    sys.path[:0] = list(map(str, (ref, snap, snap / "shared", prep / "code")))
    import spread_afba as original
    if Path(original.__file__).resolve() != (ref / "spread_afba.py").resolve():
        raise ValueError("Expected archived training implementation")
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    train = read_windows(ref, "training_windows.csv", (102, 1408))
    val = read_windows(ref, "val_windows.csv", (13, 226))
    test = read_windows(ref, "test_windows.csv", (24, 730))
    for col in ("event", "component"):
        a, b, c = [set(f[col].astype(str)) for f in (train, val, test)]
        if a & b or a & c or b & c:
            raise ValueError(f"Partition overlap: {col}")
    index = test.rename(columns={"target_date":"date"}).set_index(["event","date"]).sort_index()
    truth = index.nan_zero_positives.values
    if (np.count_nonzero(truth), index[truth>0].index.get_level_values("event").nunique()) != (551,21):
        raise ValueError("Unexpected growth cohort")
    frames = []
    stored = pd.read_csv(vit / "frames.csv", dtype={"event":str})
    for name in ("none", *COMBINATIONS):
        label = "none" if name == "none" else f"vit_{name}"
        frames.append(pair(stored[stored.arm == name], index.index, truth).assign(arm=label))

    class Observed(original.Forecasts):
        def __init__(self, rows, maps, name):
            super().__init__(rows, prep / "cache", None, False)
            self.observations = maps
            self.use = COMBINATIONS[name]

        def inputs(self, row):
            x, past, owner = super().inputs(row)
            if x.shape != (86,256,256):
                raise ValueError("Unexpected CNN schema")
            records = np.unpackbits(self.observations[row.event, row.last_input], axis=-1)
            for j, enabled in enumerate(self.use):
                if enabled:
                    x[84+j].copy_(torch.from_numpy(records[j]))
            return x, past, owner

    maps, audit = load_observations(pd.concat([train, val]), raw, clean / "cache")
    audit.to_csv(out / "development_input_audit.csv", index=False)
    for name in COMBINATIONS:
        folder = out / f"obs_{name}"
        original.fit_head(Observed(train, maps, name), Observed(val, maps, name), folder, "cuda")
    maps, audit = load_observations(test, raw, clean / "cache")
    audit.to_csv(out / "test_input_audit.csv", index=False)
    for name in COMBINATIONS:
        head = original.SpreadCNN().cuda()
        ck = torch.load(out / f"obs_{name}" / "best.pt", map_location="cpu", weights_only=True)
        head.load_state_dict(ck["model"])
        scores = original.evaluate(head, Observed(test, maps, name), "cuda")
        frames.append(pair(scores, index.index, truth).assign(arm=f"obs_{name}"))
    compare(pd.concat(frames, ignore_index=True), out)
    print("Results:", out)


if __name__ == "__main__":
    main()
