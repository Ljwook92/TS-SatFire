"""Published TS-SatFire event split and file-index sampling for the joint model."""

from datetime import date
from pathlib import Path
import fcntl, hashlib, json, shutil
import numpy as np
import pandas as pd
import torch
import inputs as d

LENGTHS = (2, 4, 6)
THERMAL = [3, 4, 6, 7]
VAL = set(
    "20568194 20701026 20562846 20700973 24462610 24462788 24462753 24103571 21998313 21751303 22141596 21999381 22712904".split()
)
FILES = [
    "spacetime_vit/assets/split.csv",
    "spacetime_vit/assets/af_thresholds.json",
    "spacetime_vit_night/official_af_hashes.csv",
    "boundary_gpu/assets/windows.csv.gz",
    "boundary_gpu/assets/firms.csv.gz",
    "spacetime_vit/assets/overlap.csv",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(p, obj):
    if p.exists():
        if json.loads(p.read_text()) != obj:
            raise ValueError(f"Configuration changed. Use a new directory: {p}")
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
        tmp.replace(p)


def setup(raw, assets):
    d.grid.cache_clear()
    d.coordinates.cache_clear()
    d.image.cache_clear()
    f = [assets / x for x in FILES]
    roles = pd.read_csv(f[0], dtype={"event": str}).set_index(
        "event", verify_integrity=True
    )
    if (
        roles.role.value_counts().to_dict()
        != dict(train=125, val=13, test_af=17, test_ba=24)
        or set(roles.query("role=='val'").index) != VAL
    ):
        raise ValueError("Expected the original event IDs")
    roles.loc[roles.role.isin(["train", "val"]), "label_sel"] = 1
    roles.label_sel = roles.label_sel.astype(int)
    d.roles = roles
    d.thresholds = json.loads(f[1].read_text())
    d.checks = (
        pd.read_csv(f[2], dtype=str)
        .set_index(["event", "date"], verify_integrity=True)
        .sha256
    )
    w = pd.read_csv(f[3], dtype={"event": str})
    d.expected_pixels = {
        (q.event, q.target_index): q.nan_zero_positives
        for q in w[w.ts == 2].itertuples()
    }
    d.points = pd.read_csv(f[4], dtype={"event": str})
    d.points["acq_date"] = pd.to_datetime(d.points.acq_date).dt.date
    d.points = d.points.set_index("acq_date").sort_index()
    d.paths = {}
    d.dates = {}
    for e in roles.index:
        files = sorted((raw / e / "VIIRS_Day").glob("*.tif"))
        d.paths[e] = {date.fromisoformat(p.name[:10]): p for p in files}
        d.dates[e] = sorted(d.paths[e])
        if len(files) != len(d.paths[e]) or (not files and e != "24332700"):
            raise ValueError(f"Missing or duplicate daily scenes for {e}")
    if set(roles[roles.role != "test_af"].index) - {"24332700"} - set(d.points.event):
        raise ValueError("FIRMS coverage changed")
    return w


def detection_indices(n, t, test):
    # The upstream loop reassigns start=n-t at each tail, even for n<t.
    # Python negative indices are valid for the one 3-scene fire at T=4/6.
    if n == 0:
        return
    if n * 2 < t:
        raise ValueError("Too few images even for source negative indexing")
    for start in range(0, n, t if test else 1):
        s = min(start, n - t)
        yield tuple(i % n for i in range(s, s + t))


def manifests(w):
    slots = []
    spreads = []
    for t in LENGTHS:
        for e, role in d.roles.role.items():
            dates = d.dates[e]
            for window, idx in enumerate(
                detection_indices(len(dates), t, role.startswith("test"))
            ):
                slots.append(
                    dict(
                        event=e,
                        role=role,
                        ts=t,
                        window=window,
                        indices=idx,
                        first_input=str(dates[idx[0]]),
                        last_input=str(dates[idx[-1]]),
                        consecutive=all(
                            (dates[b] - dates[a]).days == 1
                            for a, b in zip(idx, idx[1:])
                        ),
                    )
                )
            if role == "test_af":
                continue
            for end in range(t, len(dates)):
                spreads.append(
                    dict(
                        event=e,
                        role=role,
                        ts=t,
                        target_index=end,
                        indices=tuple(range(end - t, end)),
                        first_input=str(dates[end - t]),
                        last_input=str(dates[end - 1]),
                        target_date=str(dates[end]),
                        lead_days=(dates[end] - dates[end - 1]).days,
                        calendar_consecutive=(dates[end] - dates[end - t]).days == t,
                        label_sel=d.roles.at[e, "label_sel"],
                    )
                )
    det = pd.DataFrame(slots)
    sp = pd.DataFrame(spreads)
    keys = [
        "event",
        "ts",
        "target_index",
        "first_input",
        "last_input",
        "target_date",
        "calendar_consecutive",
        "label_sel",
    ]
    sp = sp.merge(
        w[keys + ["nan_zero_positives"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (sp._merge != "both").any():
        raise ValueError("Spread window inventory differs from archive")
    sp = sp.drop(columns="_merge").sort_values(["event", "target_index"])
    for t, expected in zip(
        LENGTHS,
        [
            (2006, 252, 806, 792, 170, 864),
            (1759, 226, 758, 730, 204, 892),
            (1519, 200, 710, 668, 204, 918),
        ],
    ):
        a = sp[sp.ts == t]
        b = det[det.ts == t]
        counts = tuple(
            (a.role == role).sum() for role in ("train", "val", "test_ba")
        ) + (
            (a.role.eq("test_ba") & a.calendar_consecutive).sum(),
            *(len(b[b.role == role]) * t for role in ("test_af", "test_ba")),
        )
        if (
            counts != expected
            or len(b[b.role == "train"]) != 2254
            or len(b[b.role == "val"]) != 278
        ):
            raise ValueError(f"TS{t} inventory changed: {counts}")
    return det, sp


def inventory(dest, assets, det, sp):
    roles = d.roles.copy()
    roles["scenes"] = [len(d.dates[e]) for e in roles.index]
    roles.to_csv(dest / "events.csv")
    shutil.copyfile(assets / FILES[-1], dest / "af_overlap.csv")
    det.to_csv(dest / "detection_windows.csv", index=False)
    sp.to_csv(dest / "spread_windows.csv", index=False)
    rows = []
    for t in LENGTHS:
        for name, f in [("detection", det), ("spread", sp)]:
            for role, q in f[f.ts == t].groupby("role"):
                rows.append(
                    dict(
                        ts=t,
                        task=name,
                        role=role,
                        events=q.event.nunique(),
                        windows=len(q),
                        slots=len(q) * (t if name == "detection" else 1),
                        consecutive_windows=int(
                            q[
                                (
                                    "consecutive"
                                    if name == "detection"
                                    else "calendar_consecutive"
                                )
                            ].sum()
                        ),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(dest / "counts.csv", index=False)
    print(table.to_string(index=False), flush=True)


def build(e, cache, limit=None):
    dest = cache / e
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "done").exists():
        return
    is_af = d.roles.at[e, "role"] == "test_af"
    past = np.zeros((256, 256), bool)
    literal = past.copy()
    peak = np.zeros((4, 256, 256), "f4")
    acc = past.copy()
    rows = []
    for k, dt in enumerate(d.dates[e][:limit]):
        a = d.day(e, k)
        raw = d.raw(e, k, a)
        if k == 0:
            ref = d.spectrum(a)
        daily = np.concatenate([np.nan_to_num(raw[:8]), ref - d.spectrum(a)])
        peak = np.maximum(peak, daily[THERMAL])
        v = np.concatenate([daily, peak])
        if is_af:
            y, known = d.detection_labels(e, k, a, raw, acc, acc)
        else:
            af = a[6] > 0
            acc = acc | af
            # AF/BA source supervision uses channel 2 and channel 0 respectively.
            use_acc = (
                d.roles.at[e, "role"] == "test_ba" and d.roles.at[e, "label_sel"] == 1
            )
            ba = acc if use_acc else a[7] > 0
            mask = np.ones_like(ba) if use_acc else np.isfinite(a[7]) & (a[7] != -1)
            # Perimeter rasters contain positive polygon IDs on a NaN canvas.
            # For development only, rasterize the mapped extent on days with a polygon.
            # A wholly absent perimeter gives no BA loss. Keep the published test mask.
            if d.roles.at[e, "role"] in ("train", "val"):
                mask = np.full_like(ba, mask.any())
            y = np.stack([af, ba])
            known = np.stack([np.ones_like(af), mask])
        meta = dict(
            labels=np.packbits(np.concatenate([y, known]), axis=-1), date=str(dt)
        )
        if not is_af:
            past, new, b, owner = d.boundary(e, k, past)
            z = a[6:7] if d.roles.at[e, "label_sel"] == 1 else a[6:8]
            hit = z.astype(bool).any(0)
            rows.append(
                [
                    e,
                    k,
                    str(dt),
                    int((hit & ~literal).sum()),
                    int(new.sum()),
                    int(known[1].sum()),
                    bool(np.isfinite(a[6:8]).any()),
                ]
            )
            literal = literal | hit
            meta.update(past=np.packbits(past), new=np.packbits(new), owner=owner)
            v = np.concatenate([v, raw[8:], d.hotspots(e, dt), b])
        np.save(dest / f"{k:03d}.npy", v.astype("f4"))
        np.savez(dest / f"{k:03d}.npz", **meta)
    pd.DataFrame(
        rows,
        columns=[
            "event",
            "target_index",
            "date",
            "literal_new",
            "finite_new",
            "ba_known",
            "any_finite",
        ],
    ).to_csv(dest / "labels.csv", index=False)
    if limit is None:
        (dest / "done").touch()


def split_v(x):
    ba = x[:, :13].copy()
    ba[:, THERMAL] = x[:, 13:17]
    return np.stack([x[:, :13], ba])


def stats_for(events, cache):
    moments = np.zeros((3, 50), "f8")
    for e in events:
        if d.roles.at[e, "role"] != "train":
            raise ValueError("Test or validation in normalization")
        for k in range(len(d.dates[e])):
            x = d.image(cache / e / f"{k:03d}.npy")[None, :, ::8, ::8]
            a = np.concatenate([split_v(x).reshape(26, 32, 32), x[0, 17:]]).astype("f8")
            a[~np.isfinite(a)] = np.nan
            moments[0] += np.isfinite(a).sum((1, 2))
            moments[1] += np.nansum(a, (1, 2))
            moments[2] += np.nansum(a * a, (1, 2))
    n, s, q = moments
    if not (n > 0).all():
        raise ValueError("Training channel missing")
    mu = s / n
    sd = np.sqrt(np.maximum(q / n - mu * mu, 0))
    sd[sd < 1e-6] = 1
    return np.stack([mu, sd]).astype("f4")


def prepare(cache, raw, assets):
    cache.mkdir(exist_ok=True, parents=True)
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        freeze(
            cache / "metadata.json",
            dict(
                raw=str(raw.resolve()),
                assets={k: sha(assets / k) for k in FILES},
                code=[sha(Path(p)) for p in (__file__, d.__file__)],
                dates={e: list(map(str, ds)) for e, ds in d.dates.items()},
            ),
        )
        if (cache / "complete").exists():
            return
        n = sum(
            len(ds) for e, ds in d.dates.items() if not (cache / e / "done").exists()
        )
        if shutil.disk_usage(cache).free < n * 11 * 1024**2:
            raise OSError(f"Allow {n*11/1024:.1f} GiB for the remaining shared cache")
        for i, e in enumerate(d.roles.index):
            build(e, cache)
            if i % 10 == 0:
                print("Cached", i + 1, "of", len(d.roles), flush=True)
        np.save(
            cache / "stats.npy", stats_for(d.roles.query("role=='train'").index, cache)
        )
        audit = pd.concat(
            [
                pd.read_csv(cache / e / "labels.csv", dtype={"event": str})
                for e in d.roles.index
                if d.roles.at[e, "role"] != "test_af" and d.dates[e]
            ]
        )
        audit.to_csv(cache / "label_audit.csv", index=False)
        if audit.finite_new[audit.target_index >= 4].sum() == 0:
            raise ValueError("Degenerate spread labels")
        (cache / "complete").touch()


class Samples(torch.utils.data.Dataset):
    def __init__(self, frame, cache, stats, spread=False):
        self.rows = frame.to_dict("records")
        self.ts = int(frame.ts.iloc[0])
        self.cache, self.stats, self.spread = cache, stats, spread
        if not frame.ts.eq(self.ts).all():
            raise ValueError("Mixed lengths")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        q = self.rows[index]
        e = q["event"]
        p = self.cache / e
        x = []
        labels = []
        for k in q["indices"]:
            x.append(d.image(p / f"{k:03d}.npy")[: 41 if self.spread else 17])
            with np.load(p / f"{k:03d}.npz") as m:
                if str(m["date"]) != str(d.dates[e][k]):
                    raise ValueError("Cached date mismatch")
                labels.append(np.unpackbits(m["labels"], axis=-1).astype(bool))
                if self.spread and k == q["target_index"] - 1:
                    owner = m["owner"]
                    eligible = ~d.unpack(m["past"])
        x = np.stack(x)
        v = split_v(x)
        mu, sd = self.stats
        valid = (v[:, :, [3, 6, 7]] > 0).any(2)
        v = (v - mu[:26].reshape(2, 1, 13, 1, 1)) / sd[:26].reshape(2, 1, 13, 1, 1)
        lab = np.stack(labels, axis=1)
        sample = dict(
            v=np.nan_to_num(v).clip(-8, 8),
            valid=valid,
            event=e,
            date=q["last_input"],
            y=lab[:2],
            known=lab[2:],
        )
        if self.spread:
            k = q["target_index"]
            assert q["indices"] == tuple(range(k - self.ts, k))
            with np.load(p / f"{k:03d}.npz") as m:
                new = d.unpack(m["new"])
                if (
                    str(m["date"]) != q["target_date"]
                    or new.sum() != q["nan_zero_positives"]
                    or (new & ~eligible).any()
                ):
                    raise ValueError("Spread reference mismatch")
            u = (x[:, 17:] - mu[None, 26:, None, None]) / sd[None, 26:, None, None]
            sample.update(
                u=np.nan_to_num(u).clip(-8, 8),
                y=lab[:2, -1],
                known=lab[2:, -1],
                owner=owner,
                eligible=eligible,
                new=new,
                date=q["target_date"],
            )
        else:
            sample.update(window=q["window"], indices=np.array(q["indices"]))
        return sample
