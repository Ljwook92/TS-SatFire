"""Original ViBE-Net network on the frozen PyroSTEF TS6 events and BA targets."""

import sys, os, json, random, argparse, hashlib, fcntl
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import rasterio
from scipy.ndimage import distance_transform_edt
from pyrostef.data.manifest import load_manifest
from pyrostef.data.windows import build_label
from pyrostef import metrics

BASE = Path(os.getenv("SATFIRE_ROOT", "/home/jlc3q/data/SatFire"))
RUNS = BASE / "spacetime_vit_runs"
PYRO = Path(os.getenv("PYRO_OUT", RUNS / "pyrostef-reconstructed-v1"))
OUT = Path(os.getenv("VIBE_OUT", RUNS / "vibe-on-pyrostef-ts6-v1"))
CACHE = OUT / "frames"
REF = RUNS / "reference-qufIYk"
CODE = Path(os.getenv("VIBE_CODE", REF / "code"))
D19 = Path(os.getenv("VIBE_D19", BASE / "TS-SatFire-Ablation13/experiments/multiseed"))
MAN = PYRO / "manifest"
SEEDS = (7, 17, 29, 42, 101)
SIZES = {"train": (936, 82, 503093), "val": (128, 8, 64712), "test": (561, 21, 180744)}


def require(condition, msg):
    if not condition:
        raise ValueError(str(msg))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def read(p):
    return json.loads(p.read_text())


def setup():
    global g, ref, r, d, m, roster
    require(
        sha(D19 / "d19_clean.py")
        == "83216777f6d2bcebb235f0c82cc613b3d97500a7a9dad63a0ff45627c97a0813",
        "Unexpected d19_clean.py version",
    )
    sys.path[:0] = [str(CODE), str(D19)]
    import d19_clean as g

    for f, h in g.CODE.items():
        require(sha(CODE / f) == h, f)
    import reference as ref

    d = ref.d
    r = ref.r
    g.configure(6)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    data = Path((MAN / "root.txt").read_text().strip())
    m = load_manifest(MAN / "windows.json", data)
    roster = (
        pd.read_csv(
            os.getenv("SPREAD_CSV", REF / "spread_windows.csv"), dtype={"event": str}
        )
        .query("ts==6")
        .set_index(["event", "target_index"], verify_integrity=True)
    )
    d.roles = roster.reset_index().groupby("event").first()
    d.paths = {}
    d.dates = {}
    d.grid = center_grid
    audit = (
        pd.read_csv(MAN / "audit.csv", dtype={"fire_id": str})
        .query("keep==True")
        .set_index("target_key", verify_integrity=True)
    )
    keys = set()
    for s, rows in m.rows.items():
        pixels = 0
        for q in rows:
            e, i, k = q["fire_id"], q["label_idx"], q["target_key"]
            require(k == f"{s}|{e}|{i}" and k not in keys and i >= 6, k)
            keys.add(k)
            if e not in d.paths:
                files = list(map(Path, m.fires[e]["day_files"]))
                dates = [p.name[:10] for p in files]
                require(dates == sorted(set(dates)), e)
                d.paths[e] = dict(zip(dates, files))
                d.dates[e] = dates
            a = audit.loc[k]
            o = roster.loc[(e, i)]
            require(
                a.split == s
                and o.role == ("test_ba" if s == "test" else s)
                and a.target_date == o.target_date == d.dates[e][i]
                and o.first_input == d.dates[e][i - 6]
                and o.last_input == d.dates[e][i - 1],
                k,
            )
            q["pixels"] = int(a.pixels)
            pixels += q["pixels"]
        require((len(rows), len({q["fire_id"] for q in rows}), pixels) == SIZES[s], s)
    require(keys == set(audit.index), "Manifest differs from audit")
    OUT.mkdir(parents=True, exist_ok=True)
    ref.data.freeze(
        OUT / "config.json",
        dict(
            manifest=sha(MAN / "windows.json"),
            source=sha(Path(__file__)),
            root=str(data),
            roster=sha(Path(os.getenv("SPREAD_CSV", REF / "spread_windows.csv"))),
            seeds=list(SEEDS),
        ),
    )
    print("PASS split, event, TS6 dates and target keys", SIZES)


@lru_cache(None)
def center_grid(e):
    with rasterio.open(next(iter(d.paths[e].values()))) as ds:
        win = rasterio.windows.Window(
            (ds.width - 256) // 2, (ds.height - 256) // 2, 256, 256
        )
        return win, ds.window_transform(win), ds.crs


def path(e, i):
    return CACHE / e / f"{i:04d}.npz"


def make_event(e, rows):
    folder = CACHE / e
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / "complete.json"
    used = {j for q in rows for j in range(q["label_idx"] - 6, q["label_idx"])}
    if (
        done.exists()
        and all(path(e, j).exists() for j in used)
        and (folder / "targets.npy").exists()
    ):
        return
    win, aff, crs = center_grid(e)
    xy = d.coordinates(e)[0].astype("f4")
    spacing = (np.linalg.norm(xy[1, 0] - xy[0, 0]), np.linalg.norm(xy[0, 1] - xy[0, 0]))
    past = np.zeros((256, 256), bool)
    peak = np.zeros((4, 256, 256), "f4")
    selector = int(d.roles.at[e, "label_sel"])
    require(selector in (0, 1), e)
    targets = {}
    prev = None
    by_index = {q["label_idx"]: q for q in rows}
    for j in range(max(by_index) + 1):
        with rasterio.open(d.paths[e][d.dates[e][j]]) as ds:
            require(
                ds.crs == crs
                and ds.window_transform(win) == aff
                and (ds.width - 256) // 2 == win.col_off
                and (ds.height - 256) // 2 == win.row_off,
                (e, j, "grid"),
            )
            a = ds.read(range(1, 9), window=win, out_dtype="float32")
        ba = np.isfinite(a[7])
        if j in by_index:
            q = by_index[j]
            y = build_label(m.fires[e], q)
            require(np.array_equal(y, ba & ~prev) and y.sum() == q["pixels"], q)
            targets[j] = np.packbits(y.astype(bool), axis=-1)
        prev = ba
        if j > max(used):
            break
        detected = a[6:7] if selector == 1 else a[6:8]
        new = (np.isfinite(detected) & (detected != 0)).any(0) & ~past
        past |= new
        thermal = np.nan_to_num(
            np.concatenate([a[3:5], d.aligned(e, j, "VIIRS_Night", [1, 2])])
        )
        peak = np.maximum(peak, thermal)
        if j not in used:
            continue
        raw = d.raw(e, j, a)
        raw[:8] = np.nan_to_num(raw[:8])
        empty = np.full((256, 256), 30.0, "f4")
        owner = np.full((256, 256), -1, np.int32)
        dist = empty
        if past.any():
            dist, (rr, cc) = distance_transform_edt(
                ~past, sampling=spacing, return_indices=True
            )
            owner = np.where(
                ~past & (dist <= 4),
                (rr * 256 + cc) * 4 + np.digitize(dist, [0.5, 1, 2]),
                -1,
            ).astype("i4")
        recent = distance_transform_edt(~new, sampling=spacing) if new.any() else empty
        x = np.concatenate([raw, peak, np.stack([dist, recent, new])]).astype("f4")
        known = np.full_like(ba, (ba & (a[7] != -1)).any())
        labs = np.stack([a[6] > 0, a[7] > 0, np.ones_like(ba), known])
        np.savez(path(e, j), x=x, owner=owner, labs=np.packbits(labs, axis=-1))
    np.save(folder / "targets.npy", np.stack([targets[q["label_idx"]] for q in rows]))
    dump(done, dict(indices=sorted(used), keys=[q["target_key"] for q in rows]))


def prepare():
    sums = np.zeros((3, 34), np.float64)
    for split, rows in m.rows.items():
        groups = defaultdict(list)
        for q in rows:
            groups[q["fire_id"]].append(q)
        for n, (e, group) in enumerate(groups.items(), 1):
            make_event(e, group)
            meta = read(CACHE / e / "complete.json")
            require(meta["keys"] == [q["target_key"] for q in group], e)
            if split == "train":
                for j in meta["indices"]:
                    with np.load(path(e, j)) as z:
                        x = z["x"].reshape(34, -1)
                    valid = np.isfinite(x)
                    x[~valid] = 0
                    sums[0] += valid.sum(1)
                    sums[1] += x.sum(1, dtype="f8")
                    sums[2] += np.square(x, dtype="f8").sum(1)
            print("Prepared", split, n, "/", len(groups), e)
    count, total, square = sums
    mu = total / np.maximum(count, 1)
    sd = np.sqrt(np.maximum(square / np.maximum(count, 1) - mu**2, 0))
    sd[sd < 1e-6] = 1
    stats = np.stack([mu, sd]).astype("f4")
    require(np.isfinite(stats).all(), "statistics")
    np.save(OUT / "stats.npy", stats)
    dump(
        OUT / "ready.json",
        dict(stats=sha(OUT / "stats.npy"), config=sha(OUT / "config.json")),
    )
    print(
        "PASS original build_label checked pixelwise against center BA difference for all windows"
    )


class Samples:
    ts = 6

    def __init__(self, split, pre=False):
        self.pre = pre
        self.rows = []
        self.stats = np.load(OUT / "stats.npy")[:, :, None, None]
        groups = defaultdict(list)
        for q in m.rows[split]:
            groups[q["fire_id"]].append(q)
        for e, group in groups.items():
            require(
                read(CACHE / e / "complete.json")["keys"]
                == [q["target_key"] for q in group],
                e,
            )
            targets = np.load(CACHE / e / "targets.npy")
            for q, t in zip(group, targets, strict=True):
                y = np.unpackbits(t, axis=-1).astype(bool)
                require(y.shape == (256, 256) and y.sum() == q["pixels"], q)
                self.rows.append(
                    dict(event=e, i=q["label_idx"], new=y, key=q["target_key"])
                )

    def __len__(self):
        return len(self.rows)

    @lru_cache(8)
    def frame(self, e, j):
        with np.load(path(e, j)) as z:
            x = z["x"]
            labs = np.unpackbits(z["labs"], axis=-1).astype(bool)
            owner = z["owner"]
        valid = np.stack([(x[[3, 6, 7]] > 0).any(0), (x[[27, 29, 30]] > 0).any(0)])
        x = g.Samples19.normalize(x, self.stats)
        v = np.stack([x[:8], x[:8]])
        v[1, [3, 4, 6, 7]] = x[27:31]
        return v, valid, x[8:27], x[31:], labs, owner

    def __getitem__(self, idx):
        q = self.rows[idx]
        e = q["event"]
        i = q["i"]
        ids = np.arange(i - 6, i)
        v, valid, u, b, labs, owners = zip(*(self.frame(e, int(j)) for j in ids))
        x = dict(
            v=np.stack(v, axis=1),
            valid=np.stack(valid, axis=1),
            event=e,
            window=idx,
            indices=ids,
        )
        lab = np.stack(labs, axis=1) if self.pre else labs[-1]
        x.update(y=lab[:2], known=lab[2:])
        if not self.pre:
            x.update(
                u=np.stack(u),
                boundary=np.stack(b),
                owner=owners[-1],
                new=q["new"],
                eligible=np.ones_like(q["new"]),
            )
        return x


@torch.no_grad()
def predict(net, ds, device):
    net.eval()
    logits = []
    labels = []
    ids = []
    for batch in r.loader(ds):
        x = r.move(batch, device)
        z = net(x["v"], x["valid"], x["u"], x["boundary"])[1]
        require(
            torch.isfinite(z).all() and z.shape == x["new"].shape, "Invalid predictions"
        )
        logits.append(z.cpu().float())
        labels.append(batch["new"].float())
        ids.extend(batch["event"])
    require(ids == [a["event"] for a in ds.rows], "Evaluation order")
    return torch.cat(logits), torch.cat(labels), ids


def score(output, thr):
    z, y, ids = output
    # Score raw logits with the upstream evaluator. The CPU identity avoids re-running inference.
    result = metrics.evaluate(
        torch.nn.Identity(),
        list(zip(z[:, None], y[:, None], ids)),
        torch.device("cpu"),
        thr,
        False,
    )
    require(
        result["tp"] + result["fn"] == int(y.double().sum()), "Target counts differ"
    )
    return result


def make_net(vit):
    net = g.build(ref, g.GRID["boundary_b3"], vit.state_dict(), "no_d")
    require(sum(p.numel() for p in net.parameters()) == 635715, "Architecture mismatch")
    return net


def train(seed, device, smoke=False):
    r.SEED = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    p = OUT / ("smoke" if smoke else f"seed{seed}")
    p.mkdir(exist_ok=True)
    if (p / "result.json").exists():
        print("Complete", p)
        return
    trainset = Samples("train", True)
    val = Samples("val", True)
    if smoke:
        trainset.rows = trainset.rows[:1]
        val.rows = val.rows[:1]
    vit = g.vit8(6)
    ref.fit_vit(vit, trainset, val, p / "vit", device, 1 if smoke else 30)
    trainset.frame.cache_clear()
    trainset.pre = val.pre = False
    net = make_net(vit).to(device)
    del vit
    opt = torch.optim.AdamW(
        [
            dict(params=net.vit.parameters(), lr=1e-5),
            dict(
                params=[
                    v for k, v in net.named_parameters() if not k.startswith("vit.")
                ],
                lr=1e-4,
            ),
        ],
        weight_decay=0.01,
    )
    hist = []
    last = p / "last.pt"
    if last.exists():
        ck = r.load(last)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        hist = ck["history"]
        r.save(ck["best"], p / "best.pt")
        del ck
    best = r.load(p / "best.pt") if hist else None
    for epoch in range(len(hist) + 1, 2 if smoke else 21):
        net.train()
        losses = []
        for b in r.loader(trainset, epoch):
            x = r.move(b, device)
            opt.zero_grad(set_to_none=True)
            aux, z = net(x["v"], x["valid"], x["u"], x["boundary"])
            loss = r.segmentation_loss(z, x["new"], x["eligible"]) + r.boundary_loss(
                z, x["owner"], x["new"]
            )
            loss = loss + 0.25 * r.detection_loss(aux, x) * sum(
                int(x["known"][:, j].any()) for j in (0, 1)
            )
            require(torch.isfinite(loss), "Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
        val_score = score(predict(net, val, device), 0.5)
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            f1=val_score["f1"],
            iou=val_score["iou"],
        )
        if best is None or row["f1"] > best["f1"]:
            r.save(dict(model=net.state_dict(), **row), p / "best.pt")
            best = r.load(p / "best.pt")
        hist.append(row)
        r.save(
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                history=hist,
                best=best,
            ),
            last,
        )
        g.atomic(pd.DataFrame(hist), p / "history.csv")
        print("ViBE-Net", seed, row, "best epoch", best["epoch"])
    net.load_state_dict(best["model"])
    z, y, _ = predict(net, val, device)
    sweep = metrics.threshold_sweep(z, y)
    require(
        abs(
            best["f1"]
            - next(t["f1"] for t in sweep["rows"] if abs(t["thr"] - 0.5) < 1e-7)
        )
        < 1e-6,
        "Best validation score mismatch",
    )
    dump(p / "selection.json", dict(epoch=best["epoch"], **sweep))
    out = dict(
        seed=seed,
        epoch=best["epoch"],
        threshold=sweep["best_thr"],
        config=sha(OUT / "config.json"),
    )
    if not smoke:
        test = Samples("test")
        result = score(predict(net, test, device), sweep["best_thr"])
        require(
            (result["n_windows"], result["n_fires"], result["tp"] + result["fn"])
            == SIZES["test"],
            "Test set mismatch",
        )
        out["test"] = result
        print(seed, "test", result["f1"], result["iou"], result["macro_f1"])
    else:
        print("PASS smoke pretrain, joint, validation, sweep. No test inference.")
    dump(p / "result.json", out)


def report():
    rows = []
    for seed in SEEDS:
        a = OUT / f"seed{seed}/result.json"
        b = PYRO / f"seed{seed}/run_summary.json"
        pair = {}
        for name, path in [("ViBE-Net", a), ("PyroSTEF", b)]:
            if not path.exists():
                print(seed, name, "pending")
                continue
            obj = read(path)
            if name == "ViBE-Net":
                require(
                    obj["seed"] == seed and obj["config"] == sha(OUT / "config.json"),
                    path,
                )
                t = obj["test"]
            else:
                require(
                    obj["train_config"]["seed"] == seed
                    and obj["train_config"]["epochs"] == 60,
                    path,
                )
                t = read(path.parent / "evaluations/test.json")
                require(
                    all(t[k] == v for k, v in obj["evaluations"]["test"].items()), path
                )
            require(
                (t["n_windows"], t["n_fires"], t["tp"] + t["fn"]) == SIZES["test"], path
            )
            pair[name] = t
            rows.append(
                dict(
                    seed=seed,
                    model=name,
                    epoch=obj["epoch"] if name == "ViBE-Net" else obj["best_epoch"],
                    threshold=(
                        obj["threshold"]
                        if name == "ViBE-Net"
                        else obj["selected_threshold"]
                    ),
                    **{
                        k: 100 * t[k]
                        for k in ("f1", "iou", "macro_f1", "precision", "recall")
                    },
                )
            )
        if len(pair) == 2:

            def inventory(t):
                return {
                    e: (v["n"], v["tp"] + v["fn"]) for e, v in t["per_fire"].items()
                }

            require(
                inventory(pair["ViBE-Net"]) == inventory(pair["PyroSTEF"]),
                "per-fire mismatch",
            )
    if rows:
        df = pd.DataFrame(rows)
        print(df.round(3).to_string(index=False))
        g.atomic(df, OUT / "scores_pct.csv")
        if len(df) == 10:
            stats = df.groupby("model")[
                ["f1", "iou", "macro_f1", "precision", "recall"]
            ].agg(["mean", "std"])
            print(stats.round(3).to_string())
            stats.to_csv(OUT / "summary_pct.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "smoke", "all", "report", "seed"])
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    opt = parser.parse_args()
    setup()
    if opt.action == "report":
        return report()
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opt.action == "prepare":
            if not (OUT / "ready.json").exists():
                prepare()
        require(
            read(OUT / "ready.json")
            == dict(stats=sha(OUT / "stats.npy"), config=sha(OUT / "config.json")),
            "Recheck cache",
        )
        if opt.action == "prepare":
            return
        require(torch.cuda.is_available(), "CUDA allocation required")
        print(torch.cuda.get_device_name())
        if opt.action == "smoke":
            return train(7, "cuda", True)
        if opt.action == "seed":
            require(opt.seed in SEEDS, "Supply seed number")
        for seed in SEEDS if opt.action == "all" else [opt.seed]:
            train(seed, "cuda")
        report()


if __name__ == "__main__":
    main()
