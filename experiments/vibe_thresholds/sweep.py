"""ViBE-Net TS6 inference only. Reuse the original archived network and input checks."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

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
                raise ValueError("TS6 B3 only")
            sample["boundary"] = b
        return sample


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


import torch

SPEC = GRID["boundary_b3"]
CK_HASH = "38de64a07063501f25f257f4b334f45408711c408554150bdcb364ddd67f6f9c"

SEEDS = range(4211, 4216)


def verify(seed, cfg):
    if seed == 4211:
        src = OUT / "ts6/boundary_b3/no_d"
    else:
        src = ROOT / "firevibe-ts6-seeds-v1" / str(seed) / "firevibe"
    meta = read(src / "settings.json")
    exp = dict(cfg, seed=seed, ts=6, history=3, boundary_loss=True, threshold=0.5)
    win = sha(SRC[6] / "spread_windows.csv")
    if seed == 4211:
        exp.update(
            architecture="boundary_b3",
            variant="no_d",
            temporal="mean",
            eligible_mask=True,
            channels=19,
            vit_predictors=8,
        )
        check(
            win in meta["files"].values() and sha(src / "best.pt") == CK_HASH,
            "Pilot mismatch",
        )
    else:
        exp.update(model="firevibe", windows=win, eligible=True, reused=False)
    for k, v in exp.items():
        check(meta.get(k) == v, f"{src} mismatch: {k}")
    return src


def load(ref, src, device):
    sel = read(src / "selection.json")
    ck = ref.r.load(src / "best.pt")
    check(
        {k: v for k, v in ck.items() if k != "model"} == sel
        and (sel["ts"], sel["stage"], sel["temporal"], sel["mode"], sel["threshold"])
        == (6, "spread", "mean", "boundary_only", 0.5),
        f"Selection mismatch: {src}",
    )
    state = {k[4:]: v for k, v in ck["model"].items() if k.startswith("vit.")}
    net = build(ref, SPEC, state, "no_d")
    net.load_state_dict(ck["model"], strict=True)
    return net.eval().requires_grad_(False).to(device), sel


CUTS = [k / 100 for k in range(50, 81, 5)]
METRICS = [
    "macro_iou",
    "macro_f1",
    "pooled_iou",
    "pooled_f1",
    "precision",
    "recall",
    "tp",
    "fp",
    "fn",
    "false_alarm_windows",
]


def metrics(x):
    t, p, n = map(int, x[["tp", "fp", "fn"]].sum())
    m = x.groupby("event")[["iou", "f1"]].mean().mean()
    return dict(
        macro_iou=100 * m.iou,
        macro_f1=100 * m.f1,
        pooled_iou=100 * t / max(1, t + p + n),
        pooled_f1=200 * t / max(1, 2 * t + p + n),
        precision=100 * t / max(1, t + p),
        recall=100 * t / max(1, t + n),
        tp=t,
        fp=p,
        fn=n,
        false_alarm_windows=int(((x.tp + x.fn == 0) & (x.fp > 0)).sum()),
    )


def select(per):
    means = per.groupby("threshold").macro_iou.mean().sort_index()
    return float(means.idxmax())


def freeze(path, obj):
    data = json.dumps(obj, sort_keys=True, indent=2)
    if path.exists():
        check(path.read_text() == data, f"{path} changed. Use a fresh --out.")
    else:
        tmp = path.with_suffix(".partial")
        tmp.write_text(data)
        tmp.replace(path)


@torch.inference_mode()
def infer(ref, models, stats, q, cuts, device="cuda"):
    ds = Samples19(q, CACHE, stats, SPEC, "no_d", None)
    rows = []
    for x in ref.r.loader(ds):
        y = x["new"][0].numpy()
        ok = x["eligible"][0].numpy()
        check(not (y & ~ok).any(), "Target outside eligible mask")
        inputs = [x[k].to(device) for k in ("v", "valid", "u", "boundary")]
        for seed, model in models.items():
            p = model(*inputs)[1][0].sigmoid().cpu().numpy()
            for cut in cuts:
                rows.append(
                    dict(
                        event=x["event"][0],
                        target_date=x["date"][0],
                        seed=seed,
                        threshold=cut,
                        **ref.r.counts(p, y, ok, cut),
                    )
                )
    return pd.DataFrame(rows)


def report(x, cuts, q, out, split):
    check(len(x) == len(q) * len(SEEDS) * len(cuts), "Incomplete results")
    rows = []
    for seed in SEEDS:
        last = None
        for c in cuts:
            a = validate(x[(x.seed == seed) & (x.threshold == c)], q)
            if last is not None:
                check(
                    (a.tp <= last.tp).all() and (a.fp <= last.fp).all(),
                    "Threshold order error",
                )
            rows.append(dict(seed=seed, threshold=c, **metrics(a)))
            last = a
    per = pd.DataFrame(rows)
    summary = per.groupby("threshold")[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(k) for k in summary.columns]
    summary = summary.reset_index()
    for name, table in [("windows", x), ("per_seed", per), ("summary", summary)]:
        atomic(table, out / f"{split}_{name}.csv")
    print(split, "mean across seeds (% and counts)")
    print(
        summary[["threshold"] + [m + "_mean" for m in METRICS]]
        .round(4)
        .to_string(index=False)
    )
    return per


def run(ref, models, stats, q, cuts, out, split):
    parts = []
    for i, (event, w) in enumerate(q.groupby("event"), 1):
        p = out / f"{split}_{event}.csv"
        if p.exists():
            x = frame(p)
        else:
            x = infer(ref, models, stats, w, cuts)
            atomic(x, p)
        parts.append(x)
        print(split, i, "/", q.event.nunique(), event, len(w), "windows", flush=True)
    x = pd.concat(parts, ignore_index=True)
    return x, report(x, cuts, q, out, split)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check", action="store_true", help="One validation window, no writes"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "vibe-net-ts6-thresholds-v1")
    args = ap.parse_args()
    check(torch.cuda.is_available(), "GPU allocation required")
    configure(6)
    ref, cfg = preflight()
    w = load_windows(6, ref.d.dates)
    val = w[w.role == "val"].copy()
    test = w[w.role == "test_ba"].copy()
    for q, n, k in [(val, 13, 22255), (test, 24, 43926)]:
        check(
            q.event.nunique() == n and q.nan_zero_positives.sum() == k,
            "Unexpected split",
        )
    stats = np.load(CACHE / "stats.npy")
    models, sources, hashes = {}, {}, {}
    for s in SEEDS:
        src = verify(s, cfg)
        models[s], sel = load(ref, src, "cuda")
        sources[s] = src
        hashes[s] = sha(src / "best.pt")
        print("Loaded", s, "epoch", sel["epoch"], flush=True)
    if args.check:
        probe = infer(ref, models, stats, val.head(1), CUTS)
        check(len(probe) == 35, "Smoke check failed")
        print("PASS 5 checkpoints x 7 thresholds on one validation window")
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = out / "manifest.json"
    if not manifest.exists():
        check(set(out.iterdir()) == {out / "run.lock"}, "Use an empty --out folder")
    freeze(
        manifest,
        dict(
            checkpoints=hashes,
            config=cfg,
            script=sha(Path(__file__)),
            windows=sha(SRC[6] / "spread_windows.csv"),
            grid=CUTS,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
        ),
    )
    _, v = run(ref, models, stats, val, CUTS, out, "val")
    chosen = select(v)
    freeze(
        out / "selection.json",
        dict(
            threshold=chosen,
            objective="max mean validation macro IoU, lowest threshold on ties",
            validation=sha(out / "val_per_seed.csv"),
        ),
    )
    print("Frozen validation threshold", chosen, flush=True)
    x, per = run(ref, models, stats, test, sorted({CUT, chosen}), out, "test")
    diffs = []
    for s in SEEDS:
        a = validate(frame(sources[s] / "test.csv"), test)
        b = validate(x[(x.seed == s) & (x.threshold == CUT)], test)
        diffs.append(
            dict(
                seed=s,
                different_windows=int(
                    (a[["tp", "fp", "fn"]] != b[["tp", "fp", "fn"]]).any(axis=1).sum()
                ),
                macro_iou_delta_pp=metrics(b)["macro_iou"] - metrics(a)["macro_iou"],
            )
        )
    repro = pd.DataFrame(diffs)
    atomic(repro, out / "reproduction.csv")
    if repro.different_windows.sum():
        print(
            "WARNING: baseline differs from archive. Use paired reruns.",
            repro.to_string(index=False),
        )

    def at(c):
        return per[per.threshold == c].set_index("seed")[METRICS]

    delta = at(chosen) - at(CUT)
    atomic(delta.reset_index(), out / "paired_delta.csv")
    summary = delta.agg(["mean", "std"]).T.rename_axis("metric").reset_index()
    atomic(summary, out / "paired_summary.csv")
    print("Selected minus 0.50 (percentage points and counts)")
    print(summary.round(4).to_string(index=False))
    print("PASS TS6 5 seeds | 200 validation / 710 test windows", out)


if __name__ == "__main__":
    main()
