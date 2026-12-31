"""TS-specific 8-band AF/BA pretraining from scratch and paired spread ablation.
--check runs CPU probes. --jobs 3 --workers 2 schedules pretraining then joint fits.
d15 keeps the reference 13-input ViT. no_d uses a native 8-input ViT throughout.
Both omit D6-D7. Reuse only verified d15 outputs and historical 21-channel controls.
"""

from functools import partial
from contextlib import contextmanager, ExitStack
import time
import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = (
    Path(os.getenv("SATFIRE_ROOT", "/home/jlc3q/data/SatFire")) / "spacetime_vit_runs"
)
CACHE = Path(os.getenv("REFERENCE_CACHE", ROOT / "reference-inputs-v1"))
HISTORY = ("boundary_only", "full")
COUNTS = {2: (2006, 252, 806), 4: (1759, 226, 758)}
EXPECTED = {2: (24, 612, 792), 4: (25, 573, 730)}

COUNTS[6] = (1519, 200, 710)
EXPECTED[6] = (24, 534, 668)

OUT = ROOT / "reference-d19-native8-fixed05-v1"
MODES = ("d15", "no_d")
BASE = "original21"
GRID = {
    "full_b3": (19, "full", 3),
    "boundary_b6": (19, "boundary_only", 6),
    "no_gates": (19, "no_gates", 0),
    "boundary_b3": (19, "boundary_only", 3),
    "spatial_only": (19, "spatial_only", 0),
    "full_b6": (19, "full", 6),
}


def configure(t):
    global TS, SRC, MOTION
    TS = t
    MOTION = ROOT / f"reference-motion21-ts{t}-fixed05-v1"
    SRC = {t: ROOT / ("reference-qufIYk" if t == 6 else "reference-yGqdtH")}


CODE = {
    "run.py": "ed2237a9cf7fdbb9c11d8096468a7c9800be511e301b738b1c4d2dded662330b",
    "inputs.py": "a5cf5bfd6400ab53c589ddb241b00455e6d66bd1f3ee36e9d05e65eb1713ab25",
    "network.py": "45a8331306d5a13bd3be6e32e6fbb3bbc49465adcae905b4bed03e3729ce0752",
    "ref_data.py": "6e697b2f41f7b6f6f4b31bf703fc2e28162e0b283ed92b550fe6083bc28aadab",
    "reference.py": "81509e9acec93078b10a5e5f1987810af05dc4fdc273ba5270725d95b21b97d6",
}
KEY = ["event", "target_date"]
CUT = 0.5
EPOCHS = 20


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def frame(p):
    return pd.read_csv(p, dtype={"event": str})


def atomic(df, p):
    tmp = p.with_suffix(f".{os.getpid()}.partial")
    df.to_csv(tmp, index=False)
    tmp.replace(p)


def source_files(t):
    root = SRC[t]
    folder = root / f"ts{t}"
    return (
        folder / "vit/best.pt",
        folder / "full/selection.json",
        folder / "full/spread_frames.csv",
    )


def preflight():
    check((CACHE / "complete").is_file(), f"Missing reference cache: {CACHE}")
    common = dict(
        seed=4211,
        cache=sha(CACHE / "metadata.json"),
        stats=sha(CACHE / "stats.npy"),
        code=CODE,
    )
    for src in set(SRC.values()):
        cfg = read(src / "settings.json")
        check(
            all(cfg[k] == v for k, v in common.items()),
            f"Code, cache, stats or seed differs in {src}",
        )
        check(
            "full" in cfg["arms"] and all(t in cfg["ts"] for t in SRC if SRC[t] == src),
            f"Wrong Full run {src}",
        )
        for name, h in CODE.items():
            check(sha(src / "code" / name) == h, f"Snapshot changed: {src}/{name}")
    sys.path.insert(0, str(SRC[TS] / "code"))
    import reference as ref

    r = ref.r
    r.torch.set_num_threads(2)
    r.torch.backends.mha.set_fastpath_enabled(False)
    # A single candidate fixes the validation threshold for every epoch.
    r.CUTS = np.array([CUT], dtype=np.float32)
    ref.d.dates = read(CACHE / "metadata.json")["dates"]
    return ref, common


def load_windows(t, dates):
    w = frame(SRC[t] / "spread_windows.csv")
    w = w[w.ts.eq(t)].copy()
    w["indices"] = w.indices.map(ast.literal_eval)
    check(not w.duplicated(KEY).any(), "Duplicate event/date")
    check(
        tuple(w.role.eq(k).sum() for k in ("train", "val", "test_ba")) == COUNTS[t]
        and w.groupby("event").role.nunique().max() == 1
        and len(w) == sum(COUNTS[t]),
        "Wrong split",
    )
    for q in w.itertuples():
        k = q.target_index
        ds = dates[q.event]
        check(
            k >= t
            and q.indices == tuple(range(k - t, k))
            and (ds[k - t], ds[k - 1], ds[k])
            == (q.first_input, q.last_input, q.target_date)
            and q.last_input < q.target_date,
            "Invalid reference window",
        )
    return w


def validate(f, test):
    actual = f.set_index(KEY, verify_integrity=True).sort_index()
    expected = test.set_index(KEY, verify_integrity=True).sort_index()
    check(
        actual.index.equals(expected.index)
        and np.array_equal(actual.tp + actual.fn, expected.nan_zero_positives),
        "Dates or spread targets differ from reference windows",
    )
    for name, den, num in [
        ("iou", actual.tp + actual.fp + actual.fn, actual.tp),
        ("f1", 2 * actual.tp + actual.fp + actual.fn, 2 * actual.tp),
    ]:
        check(
            np.allclose(actual[name], (num / den).fillna(1.0), rtol=0, atol=1e-8),
            f"Unexpected {name}",
        )
    return test[KEY + ["calendar_consecutive", "lead_days"]].merge(
        f[KEY + ["tp", "fp", "fn", "iou", "f1"]], on=KEY, validate="one_to_one"
    )


def setup():
    ref, cfg = preflight()
    vit, sel, _ = source_files(TS)
    ck = ref.r.load(vit)
    check(
        {k: v for k, v in ck.items() if k != "model"} == read(sel)["vit"],
        "ViT checkpoint mismatch",
    )
    check(ck["epoch"] == EXPECTED[TS][0], f"Wrong TS{TS} ViT checkpoint")
    w = load_windows(TS, ref.d.dates)
    check(w[w.role == "test_ba"].event.nunique() == 24, "Expected 24 test fires")
    check(
        [s.split()[-1] for s in ref.d.B_NAMES]
        == ["distance_km", "recent_distance_km", "new_record"],
        "B1-B3 order changed",
    )
    test = w[w.role == "test_ba"]
    check(
        (test.nan_zero_positives > 0).sum() == EXPECTED[TS][1]
        and test.calendar_consecutive.sum() == EXPECTED[TS][2],
        "Wrong growth or calendar cohort",
    )
    cfg.update(
        launcher=sha(Path(__file__)),
        ts=TS,
        threshold=CUT,
        epochs=EPOCHS,
        files={str(p): sha(p) for p in (vit, sel, SRC[TS] / "spread_windows.csv")},
        vit_epoch=ck["epoch"],
    )
    return ref, cfg, w, ck["model"]


def read_motion():
    path = MOTION / "motion.npz"
    check(sha(path) == read(MOTION / "motion.json")["sha256"], "Motion cache mismatch")
    with np.load(path, allow_pickle=False) as z:
        off, idx, vec = z["offsets"], z["idx"], z["vectors"]
        return {
            (str(e), int(k)): (idx[a:b], vec[a:b])
            for e, k, a, b in zip(z["events"], z["days"], off, off[1:])
        }


def motion_window(q, pairs):
    seq = q["indices"]
    length = int(q["ts"])
    check(
        seq == tuple(range(q["target_index"] - length, q["target_index"])),
        "Motion window mismatch",
    )
    delta = np.zeros((length, 3, 256, 256), dtype="f4")
    for j, k in enumerate(seq[1:], 1):
        record = pairs.get((q["event"], k))
        if record is not None:
            idx, vec = record
            delta[j].reshape(3, -1)[:, idx] = vec.T
    return delta


PRE_EPOCHS = 30
LEGACY_HASH = "9c0f21c458301c9dacb35842f0277a7f3f73aa077b739be03c704532bf285c19"


def detection_rows(ref, w):
    p = SRC[TS] / "detection_windows.csv"
    d = frame(p)
    det = d[d.ts.eq(TS) & d.role.isin(["train", "val"])].copy()
    det["indices"] = det.indices.map(ast.literal_eval)
    check(not det.duplicated(["event", "window"]).any(), "Duplicate detection window")
    check(det.groupby("event").role.nunique().max() == 1, "Detection split overlap")
    ids = det.set_index("event").role.to_dict()
    check(
        all(
            ids.get(e) == role if role != "test_ba" else e not in ids
            for e, role in w[["event", "role"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ),
        "Spread vs detection split",
    )
    for role, events, n in [("train", 124, 2254), ("val", 13, 278)]:
        f = det[det.role == role]
        check(f.event.nunique() == events and len(f) == n, "Detection inventory")
    for e, f in det.groupby("event"):
        ds = ref.d.dates[e]
        check(
            list(f.window) == list(range(len(ds)))
            and list(f.indices) == list(ref.data.detection_indices(len(ds), TS, False)),
            f"Detection indexing {e}",
        )
        check(
            all(
                (row.first_input, row.last_input)
                == (ds[row.indices[0]], ds[row.indices[-1]])
                for row in f.itertuples()
            ),
            "Detection date mismatch",
        )
    return det


class Detection8:
    """Read eight VIIRS bands plus the reference BA view of the same bands."""

    def __init__(self, rows, cache, stats):
        self.rows = rows.to_dict("records")
        self.ts = int(rows.ts.iloc[0])
        self.cache = cache
        self.stats = stats[:, :26].reshape(2, 2, 1, 13, 1, 1)[:, :, :, :8].copy()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import inputs as d

        q = self.rows[i]
        e = q["event"]
        v = np.empty((2, self.ts, 8, 256, 256), dtype="f4")
        labels = []
        for j, k in enumerate(q["indices"]):
            p = self.cache / e / f"{k:03d}"
            a = d.image(p.with_suffix(".npy"))
            v[0, j] = a[:8]
            v[1, j] = v[0, j]
            v[1, j, [3, 4, 6, 7]] = a[13:17]
            with np.load(p.with_suffix(".npz")) as z:
                check(str(z["date"]) == str(d.dates[e][k]), "Cached detection date")
                labels.append(np.unpackbits(z["labels"], axis=-1).astype(bool))
        lab = np.stack(labels, axis=1)
        return dict(
            v=Samples19.normalize(v, self.stats),
            valid=(v[:, :, [3, 6, 7]] > 0).any(2),
            event=e,
            date=q["last_input"],
            y=lab[:2],
            known=lab[2:],
            window=q["window"],
            indices=np.array(q["indices"]),
        )


def vit_dir():
    return OUT / f"ts{TS}" / "vit8"


def pre_config(cfg):
    return dict(
        ts=TS,
        seed=cfg["seed"],
        code=cfg["code"],
        launcher=cfg["launcher"],
        cache=cfg["cache"],
        stats=cfg["stats"],
        detection=sha(SRC[TS] / "detection_windows.csv"),
        inputs=8,
        epochs=PRE_EPOCHS,
        initialization="random",
        selection="AF_BA_validation_macro_iou",
    )


def pre_ready(cfg):
    p = vit_dir()
    if (p / "settings.json").exists():
        check(
            read(p / "settings.json") == pre_config(cfg),
            f"Changed ViT8 configuration {p}",
        )
    else:
        check(
            not any((p / f).exists() for f in ["best.pt", "last.pt", "selection.json"]),
            "Orphan ViT8 checkpoint",
        )
    if not (p / "selection.json").is_file():
        return False
    best = read(p / "selection.json")
    hist = frame(p / "history.csv")
    check(
        best["sha256"] == sha(p / "best.pt")
        and hist.epoch.tolist() == list(range(1, PRE_EPOCHS + 1))
        and best["epoch"] == int(hist.loc[hist.macro_iou.idxmax(), "epoch"])
        and np.isclose(best["macro_iou"], hist.macro_iou.max()),
        f"Invalid ViT8 selection: {p}",
    )
    return True


def pretrain8(ref, cfg, det, device, workers):
    p = vit_dir()
    p.mkdir(parents=True, exist_ok=True)
    with (p / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pre_ready(cfg):
            return
        ref.data.freeze(p / "settings.json", pre_config(cfg))
        stats = np.load(CACHE / "stats.npy")
        sets = tuple(
            Detection8(det[det.role == role], CACHE, stats) for role in ("train", "val")
        )
        ref.r.torch.manual_seed(ref.r.SEED)
        model = vit8(TS)
        print(
            f"TS{TS} native ViT8 | train {len(sets[0])} val {len(sets[1])}",
            flush=True,
        )
        with parallel_io(ref, sets, device, workers, 1):
            best = ref.fit_vit(model, *sets, p, device, epochs=PRE_EPOCHS)
        atomic(pd.DataFrame(ref.r.load(p / "last.pt")["history"]), p / "history.csv")
        ref.data.freeze(p / "selection.json", dict(**best, sha256=sha(p / "best.pt")))
        check(pre_ready(cfg), "Incomplete ViT8")
        print("Selected ViT8", TS, best, flush=True)


def pre_probe(ref, det):
    torch = ref.r.torch
    stats = np.load(CACHE / "stats.npy")
    f = det[det.role == "val"].head(1)
    ds = Detection8(f, CACHE, stats)
    a, b = ds[0], ref.data.Samples(f, CACHE, stats)[0]
    for k in a:
        np.testing.assert_array_equal(a[k], b[k][:, :, :8] if k == "v" else b[k])
    torch.manual_seed(ref.r.SEED)
    model = vit8(TS)
    x = next(iter(ref.r.loader(ds)))
    y = model(x["v"], x["valid"], all_slots=True)[0]
    loss = ref.r.detection_loss(y, x)
    check(
        y.shape == (1, 2, TS, 256, 256) and torch.isfinite(loss),
        "Invalid AF/BA pretraining",
    )
    loss.backward()
    check(
        all(
            layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
            for layer in (model.patch, model.heads[0][0], model.heads[1][0])
        ),
        "ViT8 gradients",
    )
    print(f"PASS TS{TS} ViT8 pretraining and AF/BA gradients", flush=True)
    return model.state_dict()


def vit8(t):
    """Native eight-band version of the archived FireViT. No pretrained tensors."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from network import SpaceTimeBlock, ConvRefinement

    class FireViT8(nn.Module):
        def __init__(self, length):
            super().__init__()
            self.length = length
            self.patch = nn.Conv2d(8, 32, 4, stride=4)
            self.position = nn.Parameter(torch.empty(1, 1, 64, 64, 32))
            self.day = nn.Parameter(torch.empty(1, length, 1, 1, 32))
            nn.init.trunc_normal_(self.position, std=0.02)
            nn.init.trunc_normal_(self.day, std=0.02)
            self.blocks = nn.ModuleList([SpaceTimeBlock(32, shift) for shift in (0, 4)])
            self.refine = ConvRefinement()
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(40, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1)
                    )
                    for _ in range(2)
                ]
            )

        def forward(self, v, valid, all_slots=False):
            b, s, t, c, h, w = v.shape
            assert (s, t, c, h, w) == (2, self.length, 8, 256, 256)
            mask = (
                F.max_pool2d(valid.float().reshape(-1, 1, h, w), 4).reshape(
                    b * s, t, 64, 64
                )
                > 0
            )
            z = (
                self.patch(v.reshape(-1, c, h, w))
                .permute(0, 2, 3, 1)
                .reshape(b * s, t, 64, 64, 32)
            )
            z = (z + self.position + self.day) * mask.unsqueeze(-1)
            for block in self.blocks:
                z = block(z, mask)
            z = z.reshape(b, 2, t, 64, 64, 32)
            # AF refinement only. BA keeps its original branch.
            days = slice(None) if all_slots else slice(-1, None)
            af = self.refine(z[:, 0, days], mask.reshape(b, 2, t, 64, 64)[:, 0, days])
            features = torch.stack([af, z[:, 1, days]], dim=1)
            n = features.shape[2]
            low = features.permute(0, 1, 2, 5, 3, 4).reshape(b * 2 * n, 32, 64, 64)
            hi = F.interpolate(
                low, size=(h, w), mode="bilinear", align_corners=False
            ).reshape(b, 2, n, 32, h, w)
            joined = torch.cat([hi, v[:, :, days]], 3)
            logits = torch.stack(
                [
                    head(joined[:, j].reshape(b * n, 40, h, w)).reshape(b, n, h, w)
                    for j, head in enumerate(self.heads)
                ],
                1,
            )
            last = features[:, :, -1].permute(0, 1, 4, 2, 3).reshape(b, 64, 64, 64)
            return (logits if all_slots else logits[:, :, -1]), last

    return FireViT8(t)


class Samples19:
    """Select predictors before normalization, skipping FIRMS and optionally D1-D5.
    Cache layout (zero-based): 0:8 VIIRS, 8:13 changes, 13:17 thermal peaks,
    17:36 FirePred, 36:38 FIRMS (never used), 38:41 history.
    """

    def __init__(self, rows, cache, stats, spec, mode, pairs):
        self.rows = rows.to_dict("records")
        self.ts = int(rows.ts.iloc[0])
        self.cache = cache
        self.hist = spec[2]
        self.pairs = pairs
        self.n = 13 if mode == "d15" else 8
        check(mode in MODES and rows.ts.eq(self.ts).all(), "Bad input mode or TS")
        check((self.hist == 6) == (pairs is not None), "Unexpected motion source")
        check(stats.shape == (2, 50), "Unexpected statistics")
        self.vstats = stats[:, :26].reshape(2, 2, 1, 13, 1, 1)[:, :, :, : self.n].copy()
        self.ustats = stats[:, 26:45, None, None].copy()
        self.bstats = stats[:, 47:50, None, None].copy() if self.hist else None

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def normalize(x, stats):
        mu, sd = stats
        return np.nan_to_num((x - mu) / sd).clip(-8, 8)

    def __getitem__(self, i):
        import inputs as d

        q = self.rows[i]
        e = q["event"]
        p = self.cache / e
        end = q["target_index"]
        check(q["indices"] == tuple(range(end - self.ts, end)), "Noncausal index")
        v = np.empty((2, self.ts, self.n, 256, 256), np.float32)
        u = np.empty((self.ts, 19, 256, 256), np.float32)
        if self.hist:
            b = np.empty((self.ts, 3, 256, 256), np.float32)
        for j, k in enumerate(q["indices"]):
            a = d.image(p / f"{k:03d}.npy")
            check(a.shape == (41, 256, 256), "Wrong reference raster layout")
            v[0, j] = a[: self.n]
            v[1, j] = v[0, j]
            v[1, j, [3, 4, 6, 7]] = a[13:17]
            u[j] = a[17:36]
            if self.hist:
                b[j] = a[38:41]
        with np.load(p / f"{end-1:03d}.npz") as z:
            check(str(z["date"]) == q["last_input"], "Wrong last input")
            lab = np.unpackbits(z["labels"], axis=-1).astype(bool)
            owner = z["owner"]
            eligible = ~d.unpack(z["past"])
        with np.load(p / f"{end:03d}.npz") as z:
            new = d.unpack(z["new"])
            check(
                str(z["date"]) == q["target_date"]
                and new.sum() == q["nan_zero_positives"]
                and not (new & ~eligible).any(),
                "Wrong prediction target",
            )
        sample = dict(
            event=e,
            date=q["target_date"],
            v=self.normalize(v, self.vstats),
            valid=(v[:, :, [3, 6, 7]] > 0).any(2),
            u=self.normalize(u, self.ustats),
            y=lab[:2],
            known=lab[2:],
            owner=owner,
            eligible=eligible,
            new=new,
        )
        if self.hist:
            b = self.normalize(b, self.bstats)
            if self.hist == 6:
                b = np.concatenate([b, motion_window(q, self.pairs)], 1)
            sample["boundary"] = b
        return sample


def datasets(ref, w, cache, spec, mode, pairs):
    stats = np.load(cache / "stats.npy")
    return tuple(
        Samples19(w[w.role == role], cache, stats, spec, mode, pairs)
        for role in ("train", "val", "test_ba")
    )


def build(ref, spec, state, mode):
    _, arm, hist = spec
    check(spec in GRID.values() and mode in MODES, "Unknown comparison")
    r = ref.r
    torch = r.torch
    F = torch.nn.functional
    boundary = arm in HISTORY
    spatial = arm in ("spatial_only", "full")

    class Encoder19(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.full, self.mid, self.deep = original.full, original.mid, original.deep
            if boundary:
                self.history = original.history
            if hist == 6:
                h = self.history[0][0]
                check(h.in_channels == 3, "Expected B1-B3")
                # Zero the new weights, retaining exactly the old three-channel start.
                h.weight = torch.nn.Parameter(
                    F.pad(h.weight.detach(), (0, 0, 0, 0, 0, 0, 0, 3))
                )
                h.in_channels = 6
            # Preserve the same first 19 filters as the 21-channel control.
            conv = self.full[0]
            check(conv.in_channels == 24 and conv.groups == 1, "Unexpected encoder")
            conv.weight = torch.nn.Parameter(conv.weight[:, :19].detach().clone())
            conv.in_channels = 19

        def forward(self, u, b=None):
            check(u.shape[1:3] == (TS, 19), "Main encoder accepts only 19 predictors")
            check((b is not None) == boundary, "Wrong history route")
            full = self.full(u.transpose(1, 2))
            mid = self.mid(F.avg_pool3d(full, (1, 2, 2)))
            deep = self.deep(F.avg_pool3d(mid, (1, 2, 2)))
            skip = full[:, :, -1]
            if boundary:
                check(
                    b.shape == (u.size(0), TS, hist, *u.shape[-2:]), "Misaligned B1-B6"
                )
                h = self.history(b.transpose(1, 2)).squeeze(2)
                skip = skip * (1 + h.tanh())
            return deep, mid[:, :, -1], skip

    class Model19(r.SpreadUNet):
        def forward(self, v, valid, u, b=None):
            check(u.size(0) == v.size(0) and v.size(2) == TS, "Misaligned ViT inputs")
            check(v.size(3) == (8 if mode == "no_d" else 13), "Wrong ViT predictors")
            aux, features = self.vit(v, valid)
            deep, mid, skip = self.encoder(u, b)
            merged = self.fuse(self.aggregate_time(deep), self.projection(features))

            def up(x):
                return F.interpolate(
                    x, scale_factor=2, mode="bilinear", align_corners=False
                )

            half = self.up128(torch.cat((up(merged), mid), 1))
            high = self.up256(torch.cat((up(half), skip, aux.sigmoid()), 1))
            return aux, self.output(high)[:, 0]

    vit = vit8(TS) if mode == "no_d" else r.FireViT(TS)
    vit.load_state_dict(state)
    torch.manual_seed(r.SEED)
    net = Model19(
        vit, temporal_mode="mean", fusion="spatial_gate" if spatial else "sum"
    )
    net.encoder = Encoder19(net.encoder)
    net.experiment_arm = arm
    check(
        (hasattr(net.encoder, "history") == boundary)
        and hasattr(net, "fusion_gate") == spatial
        and net.encoder.full[0].weight.size(1) == 19
        and net.up256[0].in_channels == 98,
        "Model wiring mismatch",
    )

    return net


class SplitDataset:
    """One persistent worker pool per arm, shared across non-overlapping phases."""

    def __init__(self, sets):
        self.sets = sets

    def __len__(self):
        return sum(map(len, self.sets))

    def __getitem__(self, key):
        split, i = key
        return self.sets[split][i]


def init_worker(dates, worker_id):
    # Spawned CPU workers import ref_data afresh and need its date index.
    import inputs
    import torch

    inputs.dates = dates
    torch.set_num_threads(1)


@contextmanager
def parallel_io(ref, sets, device, workers, prefetch):
    """Use the frozen reference sampler for each epoch. Restore hooks on exit."""
    r = ref.r
    torch = r.torch
    original_loader, original_infer, original_move = r.loader, r.infer, r.move
    schedule = []
    options = {}
    if workers:
        options.update(
            multiprocessing_context="spawn",
            persistent_workers=True,
            worker_init_fn=partial(init_worker, ref.d.dates),
            prefetch_factor=prefetch,
        )
    pool = torch.utils.data.DataLoader(
        SplitDataset(sets),
        batch_size=1,
        sampler=schedule,
        num_workers=workers,
        pin_memory=device == "cuda",
        **options,
    )

    def loader(data, epoch=0):
        split = sets.index(data)
        check((split == 0) == bool(epoch), "Invalid split schedule")
        # The old sampler is a list. No iteration of the old loader takes place.
        order = list(original_loader(data, epoch).sampler)
        check(sorted(order) == list(range(len(data))), "Incomplete epoch")
        schedule[:] = [(split, i) for i in order]
        return pool

    def move(batch, target):
        return {
            k: v.to(target, non_blocking=target == "cuda") if torch.is_tensor(v) else v
            for k, v in batch.items()
        }

    def infer(model, x, stage):
        check(stage == "spread", "Unexpected stage")
        return model(x["v"], x["valid"], x["u"], x.get("boundary"))

    r.loader, r.infer, r.move = loader, infer, move
    try:
        yield
    finally:
        r.loader, r.infer, r.move = original_loader, original_infer, original_move


def original(spec):
    _, arm, h = spec
    if h == 6:
        root = MOTION
    elif arm == "no_gates":
        root = ROOT / "reference-nogates21-fixed05-v1"
        arm = "no_gates21"
    else:
        root = ROOT / f"reference-gates21-ts{TS}-fixed05-v1"
    return root / f"ts{TS}" / arm


def scored(folder, test, label, mode):
    sel = read(folder / "selection.json")
    hist = frame(folder / "history.csv")
    check(
        hist.epoch.tolist() == list(range(1, EPOCHS + 1))
        and hist.threshold.eq(CUT).all()
        and sel["epoch"] == int(hist.loc[hist.macro_iou.idxmax(), "epoch"])
        and sel["ts"] == TS
        and sel["threshold"] == CUT
        and sel["mode"] == label
        and sel["temporal"] == mode,
        f"Selection mismatch {folder}",
    )
    f = frame(folder / "test.csv")
    check(
        f.ts.eq(TS).all()
        and f.arm.eq(label).all()
        and f.epoch.eq(sel["epoch"]).all()
        and f.threshold.eq(CUT).all(),
        f"Test mismatch {folder}",
    )
    return validate(f, test), sel


def control(cfg, w, spec):
    path = original(spec)
    prior = read(path.parents[1] / "settings.json")
    check(
        all(
            prior[k] == cfg[k]
            for k in ("seed", "code", "threshold", "epochs", "cache", "stats")
        )
        and all(prior["files"].get(k) == v for k, v in cfg["files"].items())
        and prior.get("channels") == 21
        and prior.get("eligible_mask")
        and prior.get("boundary_loss"),
        f"Unmatched mean run {path}",
    )
    if spec[2] == 6:
        check(
            prior["motion_route"] == "history_only"
            and len(prior["boundary_values"]) == 6,
            "Wrong history route",
        )
        check(
            sha(MOTION / "motion.npz") == read(MOTION / "motion.json")["sha256"],
            "Wrong motion data",
        )
    return scored(path, w[w.role == "test_ba"], path.name, "mean")


def legacy(t, name):
    return ROOT / "reference-d19-fixed05-v1" / f"ts{t}" / name / "d15"


def folder(t, name, mode):
    # Do not adopt the old masked no_d arm, even if a test file exists.
    dest = OUT / f"ts{t}" / name / mode
    if mode == "d15" and not dest.exists() and (legacy(t, name) / "test.csv").is_file():
        return legacy(t, name)
    return OUT / f"ts{t}" / name / mode


def signature(cfg, name, mode):
    spec = GRID[name]
    p = original(spec)
    cfg = cfg.copy()
    if mode == "no_d":
        check(pre_ready(cfg), "Train ViT8 before joint training")
        info = read(vit_dir() / "selection.json")
        cfg.update(
            vit_epoch=info["epoch"],
            vit8_sha256=info["sha256"],
            vit8_pretraining=pre_config(cfg),
        )
    elif folder(TS, name, mode) == legacy(TS, name):
        cfg["launcher"] = LEGACY_HASH
    return dict(
        **cfg,
        architecture=name,
        arm=spec[1],
        history=spec[2],
        channels=19,
        vit_predictors=13 if mode == "d15" else 8,
        temporal="mean",
        variant=mode,
        pretrained_vit_inputs=8 if mode == "no_d" else 13,
        joint_finetune=True,
        boundary_loss=True,
        eligible_mask=True,
        baseline=str(p),
        saved={f: sha(p / f) for f in ("test.csv", "history.csv", "selection.json")},
        motion=read(MOTION / "motion.json")["sha256"] if spec[2] == 6 else None,
    )


def fit(ref, w, state, spec, mode, path, device, args, pairs, epochs=EPOCHS):
    r = ref.r
    net = build(ref, spec, state, mode)
    sets = datasets(ref, w, CACHE, spec, mode, pairs)
    train, val, test = sets
    with parallel_io(ref, sets, device, args.workers, 1):
        start = time.monotonic()
        best = r.fit(net, train, val, device, "spread", path, epochs)
        check(
            best["temporal"] == "mean" and best["threshold"] == CUT,
            "Model selection changed",
        )
        ref.data.freeze(path / "selection.json", best)
        pred = r.evaluate(net, test, device, "spread", CUT).rename(
            columns={"date": "target_date"}
        )
    result = validate(pred, w[w.role == "test_ba"])
    atomic(
        result.assign(
            ts=TS,
            arm=spec[1],
            threshold=CUT,
            epoch=best["epoch"],
            temporal="mean",
            variant=mode,
            unet_channels=19,
            vit_inputs=13 if mode == "d15" else 8,
        ),
        path / "test.csv",
    )
    print(
        "Completed",
        TS,
        spec[1],
        f"B{spec[2]}",
        mode,
        best["epoch"],
        round(time.monotonic() - start, 1),
        r.summarize(result),
        flush=True,
    )


def completed(cfg, w, name, mode):
    path = folder(TS, name, mode)
    check(
        read(path / "settings.json") == signature(cfg, name, mode), f"Wrong run {path}"
    )
    f = frame(path / "test.csv")
    check(
        f.variant.eq(mode).all()
        and f.unet_channels.eq(19).all()
        and f.vit_inputs.eq(13 if mode == "d15" else 8).all()
        and f.temporal.eq("mean").all(),
        f"Input mismatch {path}",
    )
    return scored(path, w[w.role == "test_ba"], GRID[name][1], "mean")


def probe(ref, w, state, spec, pairs, native):
    """CPU check using one validation window. Never select by test predictions."""
    torch = ref.r.torch
    val = w[w.role == "val"].head(1)
    stats = np.load(CACHE / "stats.npy")
    original_sample = ref.data.Samples(val, CACHE, stats, True)[0]
    shared = None
    with torch.inference_mode():
        for mode in MODES:
            ds = Samples19(val, CACHE, stats, spec, mode, pairs)
            item = ds[0]
            for key in (
                "valid",
                "owner",
                "eligible",
                "new",
                "y",
                "known",
                "date",
                "event",
            ):
                np.testing.assert_array_equal(item[key], original_sample[key])
            np.testing.assert_array_equal(item["v"], original_sample["v"][:, :, : ds.n])
            np.testing.assert_array_equal(item["u"], original_sample["u"][:, :19])
            if spec[2]:
                np.testing.assert_array_equal(
                    item["boundary"][:, :3], original_sample["u"][:, 21:24]
                )
                check(item["boundary"].shape[1] == spec[2], "Wrong history width")
            else:
                check("boundary" not in item, "History disabled")
            init = native if mode == "no_d" else state
            net = build(ref, spec, init, mode).eval()
            check(
                all(torch.equal(x, init[k]) for k, x in net.vit.state_dict().items()),
                "ViT initialization changed",
            )
            if shared is None:
                shared = net.state_dict()
            else:
                check(
                    shared.keys() == net.state_dict().keys()
                    and all(
                        torch.equal(x, shared[k])
                        for k, x in net.state_dict().items()
                        if not k.startswith("vit.")
                    ),
                    "Initial weights differ",
                )
            batch = next(iter(ref.r.loader(ds)))
            seen = []

            def capture(module, inputs):
                seen.append(inputs[0])

            handle = net.vit.register_forward_pre_hook(capture)
            aux, spread = net(
                batch["v"], batch["valid"], batch["u"], batch.get("boundary")
            )
            handle.remove()
            check(
                len(seen) == 1
                and seen[0].size(3) == ds.n
                and torch.equal(seen[0][:, :, :, : ds.n], batch["v"]),
                "ViT route",
            )
            check(
                net.vit.patch.in_channels == ds.n
                and all(head[0].in_channels == 32 + ds.n for head in net.vit.heads),
                "Wrong native channels",
            )
            check(
                aux.shape == (1, 2, 256, 256)
                and spread.shape == (1, 256, 256)
                and torch.isfinite(aux).all()
                and torch.isfinite(spread).all(),
                "Invalid probe",
            )
    print(
        f"PASS TS{TS} {spec[1]} B{spec[2]}: 19 inputs, native ViT13 vs ViT8",
        flush=True,
    )


def worker(args):
    t, name, mode = args.worker
    configure(int(t))
    if name == "pretrain8":
        ref, cfg = preflight()
        cfg["launcher"] = sha(Path(__file__))
        check(ref.r.torch.cuda.is_available(), "GPU required")
        det = detection_rows(ref, load_windows(TS, ref.d.dates))
        return pretrain8(ref, cfg, det, "cuda", args.workers)
    check(name in GRID and mode in MODES, "Invalid worker")
    ref, cfg, w, state = setup()
    spec = GRID[name]
    control(cfg, w, spec)
    path = folder(TS, name, mode)
    if path == legacy(TS, name):
        completed(cfg, w, name, mode)
        return
    if mode == "no_d":
        check(pre_ready(cfg), "Missing ViT8")
        state = ref.r.load(vit_dir() / "best.pt")["model"]
    path.mkdir(parents=True, exist_ok=True)
    with (path / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(path / "settings.json", signature(cfg, name, mode))
        if (path / "test.csv").exists():
            completed(cfg, w, name, mode)
            return
        check(ref.r.torch.cuda.is_available(), "GPU allocation required")
        print(
            "Started",
            TS,
            name,
            mode,
            "ViT",
            signature(cfg, name, mode)["vit_epoch"],
            "workers",
            args.workers,
            flush=True,
        )
        fit(
            ref,
            w,
            state,
            spec,
            mode,
            path,
            "cuda",
            args,
            read_motion() if spec[2] == 6 else None,
        )
        completed(cfg, w, name, mode)


def compare(ref, t, name, results):
    """All contrasts are first model minus comparator, bootstrap paired fires."""
    _, arm, h = GRID[name]
    baseline = results[BASE][0]
    rows, contrasts, events = [], [], []
    for cohort, mask in [
        ("source_order", baseline.tp >= 0),
        ("source_order_growth", baseline.tp + baseline.fn > 0),
    ]:
        meta = dict(ts=t, arm=arm, history=h, cohort=cohort, threshold=CUT)
        groups = {}
        for mode, (df, sel) in results.items():
            check(df[KEY].equals(baseline[KEY]), "Mismatched dates")
            subset = df.loc[mask]
            ev = subset.groupby("event")[["iou", "f1"]].mean()
            groups[mode] = ev
            info = dict(
                **meta,
                variant=mode,
                unet_inputs=21 if mode == BASE else 19,
                vit_inputs=8 if mode == "no_d" else 13,
                epoch=sel["epoch"],
                val_iou=sel["macro_iou"],
            )
            rows.append(dict(**info, **ref.r.summarize(subset)))
            events.append(ev.reset_index().assign(**info))
        for a, b in [("d15", BASE), ("no_d", "d15"), ("no_d", BASE)]:
            if a not in groups or b not in groups:
                continue
            delta = (groups[a] - groups[b]) * 100
            check(np.isfinite(delta.to_numpy()).all(), "Unpaired fire")
            idx = np.random.default_rng(4211).integers(
                len(delta), size=(10000, len(delta))
            )
            lo, hi = np.quantile(delta.iou.to_numpy()[idx].mean(1), [0.025, 0.975])
            contrasts.append(
                dict(
                    **meta,
                    variant=a,
                    reference=b,
                    events=len(delta),
                    windows=int(mask.sum()),
                    delta_iou_pp=delta.iou.mean(),
                    delta_f1_pp=delta.f1.mean(),
                    lo95_pp=lo,
                    hi95_pp=hi,
                    improved=int((delta.iou > 0).sum()),
                    worse=int((delta.iou < 0).sum()),
                    delta_fp=int(
                        results[a][0].loc[mask, "fp"].sum()
                        - results[b][0].loc[mask, "fp"].sum()
                    ),
                    delta_fn=int(
                        results[a][0].loc[mask, "fn"].sum()
                        - results[b][0].loc[mask, "fn"].sum()
                    ),
                )
            )
    return rows, contrasts, events


def report(ts, names):
    rows, contrasts, events = [], [], []
    count = 0
    tag = "ts" + "".join(map(str, ts))
    if list(names) != list(GRID):
        tag += "_" + "_".join(names)
    for t in ts:
        configure(t)
        ref, cfg, w, _ = setup()
        for name in names:
            results = {BASE: control(cfg, w, GRID[name])}
            for mode in MODES:
                if (folder(t, name, mode) / "test.csv").is_file():
                    results[mode] = completed(cfg, w, name, mode)
                    count += 1
            a, b, c = compare(ref, t, name, results)
            rows.extend(a)
            contrasts.extend(b)
            events.extend(c)
    total = len(ts) * len(names) * 2
    print(f"Completed {count}/{total} new fits")
    if not count:
        return
    if count < total:
        tag += "_partial"
    out = OUT / tag
    out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(rows)
    diff = pd.DataFrame(contrasts)
    atomic(df, out / "comparison.csv")
    atomic(diff, out / "contrasts.csv")
    atomic(pd.concat(events, ignore_index=True), out / "per_fire.csv")
    print(
        (
            df.assign(iou_pct=df.macro_iou * 100)
            .pivot(
                index=["ts", "cohort", "arm", "history"],
                columns="variant",
                values="iou_pct",
            )
            .reindex(columns=[BASE, *MODES])
        )
        .round(3)
        .to_string()
    )
    print(
        "Macro IoU (%) | original21 = D1-D7, d15 = D1-D5, no_d = native ViT8, no D1-D7"
    )
    print("Differences in pp = variant minus reference. Results", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ts", type=int, nargs="+", choices=(2, 4, 6), default=[2, 4, 6])
    p.add_argument("--models", nargs="+", choices=list(GRID), default=list(GRID))
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    p.add_argument("--workers", type=int, choices=range(0, 9), default=2)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--summary-only", action="store_true")
    g.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args)
    ts = sorted(set(args.ts))
    names = [name for name in GRID if name in args.models]
    if args.summary_only:
        return report(ts, names)
    pre_jobs = []
    ready = set()
    for t in ts:
        configure(t)
        ref, cfg, w, state = setup()
        det = detection_rows(ref, w)
        trained = pre_ready(cfg)
        if not trained:
            pre_jobs.append((t, "pretrain8", "no_d"))
        if args.check:
            native = pre_probe(ref, det)
            if trained:
                native = ref.r.load(vit_dir() / "best.pt")["model"]
        print(
            "ViT8",
            t,
            "complete" if trained else "needs 30 epochs or resume",
            flush=True,
        )
        print(
            f"TS{t} train/val/test {COUNTS[t]}, ViT13 epoch {cfg['vit_epoch']}",
            flush=True,
        )
        pairs = (
            read_motion()
            if args.check and any(GRID[n][2] == 6 for n in names)
            else None
        )
        for name in names:
            spec = GRID[name]
            baseline, _ = control(cfg, w, spec)
            print(
                f"TS{t} {name} 21ch {ref.r.summarize(baseline)['macro_iou']:.3%}",
                flush=True,
            )
            for mode in MODES:
                path = folder(t, name, mode)
                if (path / "settings.json").exists():
                    check(
                        read(path / "settings.json") == signature(cfg, name, mode),
                        f"Incompatible run {path}",
                    )
                if (path / "test.csv").exists():
                    completed(cfg, w, name, mode)
                    ready.add((t, name, mode))
            if args.check:
                probe(ref, w, state, spec, pairs if spec[2] == 6 else None, native)
        del pairs
    # Schedule lengths side by side, then the paired ablation for the same architecture.
    pending = [
        (t, n, m) for n in names for m in MODES for t in ts if (t, n, m) not in ready
    ]
    print(
        "Pending ViT8",
        len(pre_jobs),
        "joint",
        len(pending),
        "already complete",
        len(ready),
        "global jobs",
        args.jobs,
        "workers per job",
        args.workers,
        flush=True,
    )
    if args.check:
        print("Read-only checks passed")
        return
    if pending or pre_jobs:
        check(ref.r.torch.cuda.is_available(), "GPU allocation required")
        print("GPU", ref.r.torch.cuda.get_device_name(0), "output", OUT, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)

    def launch(item):
        t, name, mode = item
        log = OUT / f"ts{t}-{name}-{mode}.log"
        print("Starting", log, flush=True)
        with log.open("a") as f:
            rc = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(t),
                    name,
                    mode,
                    "--workers",
                    str(args.workers),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        print("Failed" if rc else "Finished", item, flush=True)
        return str(log) if rc else None

    with ExitStack() as locks:
        for t in ts:
            lock = locks.enter_context((OUT / f"ts{t}.queue.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            errors = [v for v in pool.map(launch, pre_jobs) if v]
            check(
                not errors,
                "ViT8 pretraining failed. Inspect logs and rerun: " + str(errors),
            )
            errors = [v for v in pool.map(launch, pending) if v]
        report(ts, names)
        check(not errors, "Failed jobs, inspect logs and rerun: " + str(errors))


if __name__ == "__main__":
    main()
