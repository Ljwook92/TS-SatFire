"""Read TS-SatFire on the project grid. Store only predictor rasters, masks and loss metadata."""

from datetime import date, timedelta
from functools import lru_cache
import json
import hashlib
from scipy.ndimage import distance_transform_edt
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from pyproj import Transformer, CRS
from scipy.spatial import cKDTree
import torch

RAW = [
    "Day I1",
    "Day I2",
    "Day I3",
    "Day I4",
    "Day I5",
    "Day M11",
    "Night I4",
    "Night I5",
    "NDVI",
    "EVI2",
    "Precipitation",
    "Wind speed",
    "Wind direction",
    "Min temperature",
    "Max temperature",
    "ERC",
    "Specific humidity",
    "Slope",
    "Aspect",
    "Elevation",
    "PDSI",
    "Land cover (IGBP)",
    "Forecast rain",
    "Forecast wind speed",
    "Forecast wind direction",
    "Forecast temperature",
    "Forecast humidity",
]
D_NAMES = [
    "D1  ΔNDVI",
    "D2  ΔNBR1",
    "D3  ΔNIR",
    "D4  ΔNBR2",
    "D5  ΔMIRBI",
    "D6  Hotspot distance",
    "D7  Hotspot density",
]
B_NAMES = ["B1  distance_km", "B2  recent_distance_km", "B3  new_record"]
N = 256


@lru_cache(None)
def grid(e):
    with rio.open(paths[e][dates[e][0]]) as ds:
        x, y = (
            (ds.width // 2 - 128, ds.height // 2 - 128)
            if roles.at[e, "role"] == "test_af"
            else (128, 128)
        )
        w = Window(x, y, N, N)
        return w, ds.window_transform(w), ds.crs


def layer_path(e, i, kind):
    p = paths[e][dates[e][i]]
    return p.parent.parent / kind / p.name.replace("VIIRS_Day", kind)


def aligned(e, i, kind, indices, nearest=()):
    w, aff, crs = grid(e)
    path = layer_path(e, i, kind)
    out = np.full((len(indices), N, N), np.nan, "f4")
    if not path.is_file():
        if kind == "VIIRS_Night":
            return out
        raise FileNotFoundError(path)
    with rio.open(path) as src:
        if kind == "VIIRS_Night":
            if src.count not in (2, 5):
                raise ValueError("Unexpected night bands")
            indices = [src.count - 1, src.count]
        if (src.window_transform(w), src.crs) == (aff, crs):
            return src.read(
                list(indices), window=w, masked=True, out_dtype="float32"
            ).filled(np.nan)
        for dest, b in zip(out, indices):
            reproject(
                rio.band(src, b),
                dest,
                dst_transform=aff,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.nearest if b in nearest else Resampling.bilinear,
            )
    return out


def day(e, i):
    return aligned(e, i, "VIIRS_Day", range(1, 9), (7, 8))


def raw(e, i, a):
    night = aligned(e, i, "VIIRS_Night", [1, 2])
    if roles.at[e, "role"] == "test_af":
        return np.concatenate([a[:6], night])
    weather = aligned(e, i, "FirePred", range(1, 20), (5, 11, 14, 17))
    return np.concatenate([a[:6], night, weather])


def spectrum(a):
    red, nir, swir, _, _, m11 = a[:6]

    def ratio(x, y):
        ok = (x >= 0) & (y >= 0) & (x + y > 0)
        return np.divide(x - y, x + y, out=np.full_like(x, np.nan), where=ok)

    return np.stack(
        [
            ratio(nir, red),
            ratio(nir, m11),
            np.where(nir >= 0, nir, np.nan),
            ratio(swir, m11),
            np.where((swir >= 0) & (m11 >= 0), 10 * m11 - 9.8 * swir, np.nan),
        ]
    )


@lru_cache(4)
def coordinates(event):
    _, aff, crs = grid(event)
    row, col = np.indices((N, N))
    x, y = aff * (col + 0.5, row + 0.5)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    local = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat.mean()} +lon_0={lon.mean()} +datum=WGS84 +units=m"
    )
    project = Transformer.from_crs(4326, local, always_xy=True)
    xy = np.stack(project.transform(lon, lat), -1) / 1000
    spacing = tuple(
        np.median(np.linalg.norm(np.diff(xy, axis=k), axis=-1)) for k in (0, 1)
    )
    return xy, project, spacing


def hotspots(event, d):
    if points is None:
        return np.full((2, N, N), np.nan, "f4")
    prev = d - timedelta(days=1)
    p = points.loc[prev:prev]
    if "event" in p:
        p = p[p.event == event]
    if p.empty:
        return np.stack([np.full((N, N), 50, "f4"), np.zeros((N, N), "f4")])
    xy, project, _ = coordinates(event)
    xy_points = (
        np.column_stack(
            project.transform(p.longitude.to_numpy(), p.latitude.to_numpy())
        )
        / 1000
    )
    tree = cKDTree(xy_points)
    dist = np.minimum(50, tree.query(xy)[0])
    density = tree.query_ball_point(xy, 2, return_length=True) / (4 * np.pi)
    return np.stack([dist, density]).astype("f4")


def detection_labels(event, k, a, r, acc_af, acc_ba):
    role = roles.at[event, "role"]
    af = a[6] > 0
    per = a[7]
    has_view = np.isfinite(r[[3, 6, 7]]).any(0)
    ba = acc_ba
    valid_af = has_view
    valid_ba = has_view | ba
    if role == "test_af":
        td, tn = [part[k] for part in thresholds[event]]
        af = (r[3] > td[0]) | (r[4] > td[1]) | (r[6] > tn[0]) | (r[7] > tn[1])
        digest = hashlib.sha256(np.packbits(af).tobytes()).hexdigest()
        if digest != checks.loc[event, str(dates[event][k])]:
            raise ValueError("AF reference mismatch")
        valid_af = np.ones_like(af)
        valid_ba = np.zeros_like(af)
    elif role == "test_ba":
        valid_af = np.zeros_like(af)
        if roles.at[event, "label_sel"] == 1:
            ba, valid_ba = acc_af, np.ones_like(af)
        else:
            ba, valid_ba = per > 0, np.isfinite(per) & (per != -1)
    return np.stack([af, ba]), np.stack([valid_af, valid_ba])


def setup(raw, clean, assets):
    global roles, paths, dates, thresholds, checks, points, expected_pixels
    roles = (
        pd.read_csv(clean / "split.csv", dtype=str)
        .query("role!='excluded'")
        .set_index("event", verify_integrity=True)
    )
    if roles.groupby(
        "component"
    ).role.nunique().max() != 1 or roles.role.value_counts().to_dict() != dict(
        train=104, val=13, test_af=17, test_ba=24
    ):
        raise ValueError("Expected the clean, component-disjoint event split")
    windows = pd.read_csv(
        assets / "boundary_gpu/assets/windows.csv.gz", dtype={"event": str}
    )
    expected_pixels = {
        (r.event, r.target_index): int(r.nan_zero_positives)
        for r in windows[windows.ts == 2].itertuples()
    }
    roles["label_sel"] = windows.groupby("event").label_sel.first()
    roles["label_sel"] = roles.label_sel.fillna(-1).astype(int)
    paths = {}
    dates = {}
    for e in roles.index:
        files = sorted((raw / e / "VIIRS_Day").glob("[0-9]*.tif"))
        paths[e] = {date.fromisoformat(f.name[:10]): f for f in files}
        dates[e] = sorted(paths[e])
        if not files or len(paths[e]) != len(files):
            raise ValueError(f"Missing event or duplicate date: {raw/e}")
    thresholds = json.loads(
        (assets / "spacetime_vit/assets/af_thresholds.json").read_text()
    )
    checks = (
        pd.read_csv(assets / "spacetime_vit_night/official_af_hashes.csv", dtype=str)
        .set_index(["event", "date"])
        .sha256
    )
    points = pd.read_csv(
        assets / "boundary_gpu/assets/firms.csv.gz", dtype={"event": str}
    )
    points["acq_date"] = pd.to_datetime(points.acq_date).dt.date
    points = points.set_index("acq_date").sort_index()
    required = set(roles.query("role!='test_af'").index)
    if required - set(points.event):
        raise ValueError("Incomplete FIRMS event coverage")
    w = windows[windows.calendar_consecutive & windows.ts.isin([2, 4, 6])].merge(
        roles[["role", "component"]],
        left_on="event",
        right_index=True,
        validate="many_to_one",
    )
    if w.duplicated(["event", "target_date", "ts"]).any():
        raise ValueError("Duplicate target")
    for r in w.itertuples():
        d = dates[r.event]
        k = r.target_index
        if (
            r.split != ("test" if r.role == "test_ba" else r.role)
            or k < r.ts
            or r.input_end_index != k - 1
            or [str(x) for x in (d[k - r.ts], d[k - 1], d[k])]
            != [r.first_input, r.last_input, r.target_date]
            or (d[k] - d[k - r.ts]).days != r.ts
        ):
            raise ValueError(f"Unaligned {r.event} {r.target_date}")
    expected = {2: (1615, 252, 792), 4: (1408, 226, 730), 6: (1208, 200, 668)}
    for ts, counts in expected.items():
        if (
            tuple(
                (w.ts.eq(ts) & w.role.eq(role)).sum()
                for role in ("train", "val", "test_ba")
            )
            != counts
        ):
            raise ValueError(f"Unexpected cohort TS{ts}")
    return w.sort_values(["event", "target_index"])


def detection_rows(role, ts):
    return pd.DataFrame(
        [
            dict(
                event=e,
                role=role,
                ts=ts,
                target_index=i + 1,
                last_input=str(ds[i]),
                first_input=str(ds[i - ts + 1]),
            )
            for e, ds in dates.items()
            if roles.at[e, "role"] == role
            for i in range(5, len(ds))
            if (ds[i] - ds[i - 5]).days == 5
        ]
    )


def unpack(a):
    return np.unpackbits(a).reshape(N, N).astype(bool)


def boundary(event, k, past):
    # Reproduce the released project target using the event-specific label selector.
    selector = roles.at[event, "label_sel"]
    if selector not in (0, 1):
        raise ValueError("Unknown boundary reference")
    w, aff, crs = grid(event)
    with rio.open(paths[event][dates[event][k]]) as src:
        if (src.window_transform(w), src.crs) != (aff, crs):
            raise ValueError("Boundary grid mismatch")
        labels = src.read([7] if selector == 1 else [7, 8], window=w)
    new = (np.isfinite(labels) & (labels != 0)).any(0) & ~past
    if k >= 2 and new.sum() != expected_pixels[event, k]:
        raise ValueError(f"Spread reference mismatch {event} {k}")
    past = past | new
    xy = coordinates(event)[0].astype("f4")
    spacing = (np.linalg.norm(xy[1, 0] - xy[0, 0]), np.linalg.norm(xy[0, 1] - xy[0, 0]))
    empty = np.full((N, N), 30.0, dtype="f4")
    owner = np.full((N, N), -1, dtype=np.int32)
    distance = empty
    if past.any():
        distance, (row, col) = distance_transform_edt(
            ~past, sampling=spacing, return_indices=True
        )
        ring = np.digitize(distance, [0.5, 1, 2])
        owner = np.where(
            ~past & (distance <= 4), (row * N + col) * 4 + ring, -1
        ).astype("i4")
    recent = distance_transform_edt(~new, sampling=spacing) if new.any() else empty
    return past, new, np.stack([distance, recent, new]).astype("f4"), owner


def build_event(e, cache, limit=None):
    folder = cache / e
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "done").is_file():
        return
    past = np.zeros((N, N), bool)
    af = ba = np.zeros((N, N), bool)
    is_af = roles.at[e, "role"] == "test_af"
    for k, d in enumerate(dates[e][:limit]):
        scene = day(e, k)
        r = raw(e, k, scene)
        af = af | (scene[6] > 0)
        ba = ba | af | (scene[7] > 0)
        y, known = detection_labels(e, k, scene, r, af, ba)
        # Store the daily spectrum. Differences are rebased at the first day of each window.
        v = np.concatenate((r[:8], spectrum(scene)))
        meta = {
            "labels": np.packbits(np.concatenate((y, known)), axis=-1),
            "date": str(d),
        }
        if not is_af:
            past, new, b, owner = boundary(e, k, past)
            meta.update(past=np.packbits(past), new=np.packbits(new), owner=owner)
            u = np.concatenate((r[8:], hotspots(e, d), b))
            if u.shape != (24, N, N):
                raise ValueError(
                    "Expected 19 environmental + 2 hotspot + 3 boundary values"
                )
            v = np.concatenate((v, u))
        # An interrupted event is rebuilt. Targets are read separately from inputs.
        np.save(folder / f"{k:03d}.npy", v.astype("f4"))
        np.savez(folder / f"{k:03d}.npz", **meta)
    if limit is None:
        (folder / "done").write_text(str(len(dates[e])))


def sequence(x):
    x = x.copy()
    x[:, 8:13] = x[0:1, 8:13] - x[:, 8:13]
    peak = np.fmax.accumulate(x[:, :13], axis=0)
    return np.stack([x[:, :13], peak]), x[:, 13:]


# Zero-based IDs in the scalar 24-channel local tensor.
VECTOR_NAMES = [
    "wind_east",
    "wind_north",
    "aspect_sin",
    "aspect_cos",
    "forecast_neg_speed_sin",
    "forecast_neg_speed_cos",
]
SCALAR_NAMES = RAW[8:] + D_NAMES[5:] + B_NAMES
VECTOR_ORDER = [
    0,
    1,
    2,
    24,
    25,
    5,
    6,
    7,
    8,
    9,
    26,
    27,
    11,
    12,
    13,
    14,
    28,
    29,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
]
VECTOR_INPUTS = [(SCALAR_NAMES + VECTOR_NAMES)[j] for j in VECTOR_ORDER]


def direction_components(degrees):
    valid = np.isfinite(degrees) & (degrees >= 0) & (degrees <= 360)
    theta = np.deg2rad(np.where(valid, np.where(degrees == 360, 0, degrees), np.nan))
    return np.stack([np.sin(theta), np.cos(theta)])


def wind_components(speed, degrees):
    speed = np.where(np.isfinite(speed) & (speed >= 0), speed, np.nan)
    return np.where(speed == 0, 0, -speed * direction_components(degrees))


def forecast_components(speed, degrees):
    # FirePred band 17 contains signed angles. Preserve both signs. Its quadrant
    # convention is unverified, so these are encoded features, not verified u/v.
    ok = np.isfinite(degrees) & (degrees >= -180) & (degrees <= 360)
    wrapped = np.where(ok, np.where(degrees < 0, degrees + 360, degrees), np.nan)
    return wind_components(speed, wrapped)


def vector_layers(e, k):
    # Derive continuous components on the native FirePred grid before warping.
    w, affine, crs = grid(e)
    with rio.open(layer_path(e, k, "FirePred")) as src:
        same = (src.window_transform(w), src.crs) == (affine, crs)
        speed, az, aspect, fspeed, faz = src.read(
            [4, 5, 11, 16, 17],
            window=w if same else None,
            masked=True,
            out_dtype="float32",
        ).filled(np.nan)
        fields = np.concatenate(
            [
                wind_components(speed, az),
                direction_components(aspect),
                forecast_components(fspeed, faz),
            ]
        ).astype("f4")
        if same:
            return fields
        dest = np.full((6, N, N), np.nan, "f4")
        for a, b in zip(fields, dest):
            reproject(
                a,
                b,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=affine,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        return dest


def build_vectors(e, root, limit=None):
    folder = root / e
    if roles.at[e, "role"] == "test_af" or (folder / "done").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(len(dates[e][:limit])):
        np.save(folder / f"{k:03d}.npy", vector_layers(e, k))
    if limit is None:
        (folder / "done").write_text(str(len(dates[e])))


def read_frame(cache, vectors, event, k, step=1):
    rel = f"{event}/{k:03d}.npy"
    base = image(cache / rel)[:, ::step, ::step]
    if vectors is None:
        return base
    extra = image(vectors / rel)[:, ::step, ::step]
    return np.concatenate(
        [
            base[:16],
            extra[:2],
            base[18:23],
            extra[2:4],
            base[24:28],
            extra[4:],
            base[30:],
        ]
    )


def normalization(train, cache, vectors=None):
    if set(train.role) != {"train"}:
        raise ValueError("Normalization requires training data only")
    moments = np.zeros((3, 50 + int(vectors is not None)), dtype="f8")
    for r in train.itertuples():
        x = np.stack(
            [
                read_frame(cache, vectors, r.event, i, 8)
                for i in range(r.target_index - r.ts, r.target_index)
            ]
        )
        v, u = sequence(x)
        a = np.concatenate(
            (v.transpose(1, 0, 2, 3, 4).reshape(r.ts, 26, 32, 32), u), 1
        ).astype("f8")
        a[~np.isfinite(a)] = np.nan
        moments[0] += np.isfinite(a).sum((0, 2, 3))
        moments[1] += np.nansum(a, (0, 2, 3))
        moments[2] += np.nansum(a * a, (0, 2, 3))
    n, s, q = moments
    if not (n > 0).all():
        raise ValueError(f"Missing predictors {np.where(n==0)}")
    mu = s / n
    sd = np.sqrt(np.maximum(q / n - mu**2, 0))
    sd[sd < 1e-6] = 1
    return np.stack([mu, sd]).astype("f4")


@lru_cache(10)
def image(path):
    return np.load(path, mmap_mode="r")


class Samples(torch.utils.data.Dataset):
    def __init__(self, frame, cache, stats, ts, spread=True, vectors=None):
        self.vectors = vectors if spread else None
        if ts not in (2, 4, 6) or not frame.ts.eq(ts).all():
            raise ValueError("Mixed time lengths")
        self.rows = frame.to_dict("records")
        self.cache, self.stats, self.ts, self.spread = cache, stats, ts, spread

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        end = r["target_index"]
        folder = self.cache / r["event"]
        indices = range(end - self.ts, end)
        if indices.start < 0:
            raise ValueError("Incomplete history")
        frames = []
        for i in indices:
            with np.load(folder / f"{i:03d}.npz") as m:
                if str(m["date"]) != str(
                    date.fromisoformat(r["first_input"])
                    + timedelta(days=i - indices.start)
                ):
                    raise ValueError("Nonconsecutive history")
            frames.append(read_frame(self.cache, self.vectors, r["event"], i))
        v, u = sequence(np.stack(frames))
        valid = np.isfinite(v[:, :, [3, 6, 7]]).any(2)
        mu, sd = self.stats
        v = (v - mu[:26].reshape(2, 1, 13, 1, 1)) / sd[:26].reshape(2, 1, 13, 1, 1)
        with np.load(folder / f"{end-1:03d}.npz") as m:
            if str(m["date"]) != r["last_input"]:
                raise ValueError("Wrong issue date")
            labels = np.unpackbits(m["labels"], axis=-1).astype(bool)
            out = dict(
                v=np.nan_to_num(v).clip(-8, 8),
                valid=valid,
                y=labels[:2],
                known=labels[2:],
                event=r["event"],
                date=r["last_input"],
            )
            if self.spread:
                out.update(owner=m["owner"], eligible=~unpack(m["past"]))
        if self.spread:
            if u.shape != (self.ts, 24 + int(self.vectors is not None), N, N):
                raise ValueError("Wrong U-Net schema")
            out["u"] = np.nan_to_num(
                (u - mu[None, 26:, None, None]) / sd[None, 26:, None, None]
            ).clip(-8, 8)
            with np.load(folder / f"{end:03d}.npz") as target:
                y = unpack(target["new"])
                if (
                    str(target["date"]) != r["target_date"]
                    or date.fromisoformat(r["target_date"])
                    - date.fromisoformat(r["last_input"])
                    != timedelta(days=1)
                    or int(y.sum()) != r["nan_zero_positives"]
                    or (y & ~out["eligible"]).any()
                ):
                    raise ValueError("Spread truth mismatch")
                out.update(new=y, date=r["target_date"])
        return out
