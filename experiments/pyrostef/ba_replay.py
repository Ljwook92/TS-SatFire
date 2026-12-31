"""Frozen test replay. No model fitting or threshold selection."""

import argparse, fcntl, os, sys, json, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch

BASE = (
    Path(os.environ.get("SATFIRE_ROOT", "/home/jlc3q/data/SatFire"))
    / "spacetime_vit_runs"
)
P = Path(os.environ.get("PYRO_OUT", BASE / "pyrostef-reconstructed-v1"))
DEST = Path(os.environ.get("REPLAY_OUT", BASE / "vibe-pyrostef-ba-replay-v1"))
SRC = P / "PyroSTEF"
sys.path.insert(0, str(SRC / "src"))
import vibe as v
from vibe import require, read, sha, dump
from pyrostef.data import WindowDataset, load_fp_stats
from pyrostef.data.raster import load_ba_mask, center_crop
from pyrostef.data.windows import build_input, build_label
from pyrostef.model import build_model

MET = ["pooled_f1", "pooled_iou", "precision", "recall", "macro_f1"]
COUNT = ["tp", "fp", "fn"]
MODELS = ["ViBE-Net", "PyroSTEF"]


def history(manifest):
    rows = manifest.rows["test"]
    indices = defaultdict(dict)
    for n, q in enumerate(rows):
        indices[q["fire_id"]][q["label_idx"]] = n
    target = np.empty((len(rows), 256, 256), bool)
    seen = np.empty_like(target)
    recent = np.empty_like(target)
    rule = np.empty_like(target)
    for e, mapping in indices.items():
        fire = manifest.fires[e]
        past = np.zeros((256, 256), bool)
        last = []
        for j, day in enumerate(fire["day_files"][: max(mapping) + 1]):
            mask = load_ba_mask(day)
            require(mask is not None, day)
            current = center_crop(mask, 256, *mask.shape).astype(bool)
            if j in mapping:
                n = mapping[j]
                y = build_label(fire, rows[n]).astype(bool)
                require(
                    len(last) == 6
                    and np.array_equal(y, current & ~last[-1])
                    and int(y.sum()) == rows[n]["pixels"],
                    rows[n],
                )
                target[n] = y
                seen[n] = past
                recent[n] = last[-1]
                rule[n] = np.any(last, axis=0) & ~last[-1]
            past |= current
            last = (last + [current])[-6:]
        print("BA history", e, len(mapping), flush=True)
    return target, seen, recent, rule


def save_arrays(file, **arrays):
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **{k: np.packbits(a, axis=-1) for k, a in arrays.items()})
    tmp.replace(file)


def unpack(file):
    with np.load(file, allow_pickle=False) as a:
        return {k: np.unpackbits(a[k], axis=-1).astype(bool) for k in a.files}


def masks():
    file = DEST / "history.npz"
    if not file.exists():
        y, h, b, r = history(v.m)
        save_arrays(file, y=y, h=h, b=b, r=r)
    a = unpack(file)
    y, h, b, r = [a[k] for k in ("y", "h", "b", "r")]
    sizes = [int(x.sum()) for x in (y, y & ~h, y & h, r & y)]
    require(
        sizes == [180744, 33267, 147477, 137864]
        and not (b & y).any()
        and not (b & ~h).any(),
        sizes,
    )
    print("PASS all / first / repeat / six-frame rule TP", sizes)
    return y, h, b, r


def counts(pred, y, domain):
    def n(a):
        return np.count_nonzero(a, axis=(1, 2))

    p = pred & domain
    t = y & domain
    hits = n(p & t)
    return np.stack([hits, n(p) - hits, n(t) - hits], axis=1)


def split_counts(pred, y, h, b):
    require(pred.shape == y.shape and pred.dtype == bool, "Mask mismatch")
    # 'repeat' includes false positives still BA on the last input. 'gap' excludes those.
    parts = {
        "all": counts(pred, y, True),
        "first": counts(pred, y, ~h),
        "repeat": counts(pred, y, h),
        "gap": counts(pred, y, h & ~b),
        "last_BA": counts(pred, y, b),
    }
    require(
        np.array_equal(parts["first"] + parts["repeat"], parts["all"])
        and np.array_equal(parts["gap"] + parts["last_BA"], parts["repeat"]),
        "Nonadditive counts",
    )
    return parts


def table(rows, parts, seed, model, threshold):
    result = []
    for group, c in parts.items():
        f = pd.DataFrame(c, columns=COUNT)
        f["fire"] = [q["fire_id"] for q in rows]
        f["key"] = [q["target_key"] for q in rows]
        f["group"] = group
        f["seed"] = seed
        f["model"] = model
        f["threshold"] = threshold
        result.append(f)
    return pd.concat(result, ignore_index=True)


def scores(f):
    t, p, n = f[COUNT].sum().astype(int)

    def div(a, b):
        return 100 * a / b if b else 0.0

    a = f.groupby("fire")[COUNT].sum()
    den = 2 * a.tp + a.fp + a.fn
    return dict(
        tp=t,
        fp=p,
        fn=n,
        positives=t + n,
        pooled_f1=div(2 * t, 2 * t + p + n),
        pooled_iou=div(t, t + p + n),
        precision=div(t, t + p),
        recall=div(t, t + n),
        macro_f1=100 * (2 * a.tp / den.clip(lower=1)).mean(),
    )


def model_info(seed, name):
    if name == "ViBE-Net":
        folder = v.OUT / f"seed{seed}"
        if not (folder / "result.json").exists():
            return None
        obj = read(folder / "result.json")
        sel = read(folder / "selection.json")
        require(
            obj["seed"] == seed
            and obj["config"] == sha(v.OUT / "config.json")
            and obj["threshold"] == sel["best_thr"]
            and obj["epoch"] == sel["epoch"],
            folder,
        )
        return folder / "best.pt", obj["threshold"], obj["epoch"], obj["test"]
    folder = P / f"seed{seed}"
    if not (folder / "run_summary.json").exists():
        return None
    obj = read(folder / "run_summary.json")
    cfg = obj["train_config"]
    require(
        cfg["seed"] == seed
        and cfg["epochs"] == 60
        and cfg["batch_size"] == 8
        and cfg["amp"]
        and obj["masked_channels"] == [22, 23, 24, 25]
        and obj["experiment"] == "pyrostef",
        folder,
    )
    require(
        read(folder / "selected_threshold.json")["selected_threshold"]
        == obj["selected_threshold"],
        folder,
    )
    return (
        folder / "checkpoints/best.pth",
        obj["selected_threshold"],
        obj["best_epoch"],
        read(folder / "evaluations/test.json"),
    )


def load_net(name, seed, info, device):
    ck = torch.load(info[0], map_location="cpu", weights_only=True)
    require(ck["epoch"] == info[2], info[0])
    if name == "ViBE-Net":
        v.r.SEED = seed
        net = v.make_net(v.g.vit8(6))
        net.load_state_dict(ck["model"])
    else:
        require(
            ck["seed"] == seed
            and ck["ts"] == 6
            and ck["fusion"] == "learned"
            and ck["mask_channels"] == [22, 23, 24, 25],
            info[0],
        )
        net = build_model("learned", 6)
        net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval()


def data_batches(name, rows, ds, y, stats):
    if name == "ViBE-Net":
        for j, batch in enumerate(v.r.loader(ds)):
            require(
                batch["event"][0] == rows[j]["fire_id"]
                and np.array_equal(batch["new"][0].numpy(), y[j]),
                "ViBE label",
            )
            yield j, tuple(batch[k] for k in ("v", "valid", "u", "boundary"))
    else:
        for start in range(0, len(rows), 8):
            windows = []
            for j, q in enumerate(rows[start : start + 8], start):
                e = q["fire_id"]
                x = build_input(v.m.fires[e], q, 6, *stats).astype(np.float16)
                windows.append(dict(x=x, y=y[j], fire_id=e, target_key=q["target_key"]))
            batch = WindowDataset(windows, mask_channels=[22, 23, 24, 25])
            yield start, (torch.stack([batch[k][0] for k in range(len(batch))]),)


@torch.no_grad()
def infer(name, infos, device, rows, ds, y, stats):
    nets = {s: load_net(name, s, info, device) for s, info in infos.items()}
    pred = {s: np.empty_like(y) for s in nets}
    done = 0
    for j, args in data_batches(name, rows, ds, y, stats):
        require(j == done, "Out of order")
        args = tuple(x.to(device) for x in args)
        done += len(args[0])
        for s, net in nets.items():
            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda" and name == "PyroSTEF",
            ):
                logits = net(*args)
            z = logits[1] if name == "ViBE-Net" else logits[:, 0]
            require(
                torch.isfinite(z).all() and tuple(z.shape) == y[j:done].shape,
                "Invalid logits",
            )
            prob = z.float().cpu().sigmoid() if name == "ViBE-Net" else z.sigmoid()
            pred[s][j:done] = (prob > infos[s][1]).cpu().numpy()
        if j % 40 == 0 or done == len(rows):
            print(name, done, "/", len(rows), flush=True)
    require(done == len(rows), "Incomplete inference")
    return pred


def replay_check(f, original):
    agg = f[f.group == "all"].groupby("fire")[COUNT].sum()
    require(set(agg.index) == set(original["per_fire"]), "Event mismatch")
    diffs = []
    for e, row in agg.iterrows():
        ref = original["per_fire"][e]
        require(
            ref["tp"] + ref["fn"] == row.tp + row.fn
            and ref["n"] == len(f[(f.group == "all") & (f.fire == e)]),
            e,
        )
        diffs.append([row[k] - ref[k] for k in COUNT])
    diff = np.asarray(diffs)
    delta = scores(f[f.group == "all"])["pooled_f1"] - 100 * original["f1"]
    return dict(
        exact_counts=bool(not diff.any()),
        changed_fires=int(np.any(diff != 0, axis=1).sum()),
        delta_f1_pp=delta,
        **dict(zip(["delta_tp", "delta_fp", "delta_fn"], diff.sum(0))),
    )


def summarize(frames, checks):
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(DEST / "by_window.csv", index=False)
    df.groupby(["seed", "model", "group", "fire"])[COUNT].sum().to_csv(
        DEST / "by_fire.csv"
    )
    result = pd.DataFrame(
        [
            dict(seed=s, model=n, group=g, **scores(f))
            for (s, n, g), f in df.groupby(["seed", "model", "group"])
        ]
    )
    result.to_csv(DEST / "by_seed.csv", index=False)
    check = pd.DataFrame(checks)
    check.to_csv(DEST / "reproduction.csv", index=False)
    print(check.to_string(index=False))
    if not check.exact_counts.all():
        print(
            "WARNING: counts differ. Review reproduction.csv before interpreting results."
        )
    paired = set(result[result.model == MODELS[0]].seed) & set(
        result[result.model == MODELS[1]].seed
    )
    cols = MET + COUNT
    if paired:
        both = result[result.seed.isin(paired)]
        means = both.groupby(["model", "group"])[cols].agg(["mean", "std"])
        means.columns = ["_".join(c) for c in means.columns]
        means["n"] = len(paired)
        means.to_csv(DEST / "paired_summary.csv")
        print("Paired seeds", sorted(paired), "percent, counts", flush=True)
        print(means[[k + "_mean" for k in cols]].round(3).to_string())
        tables = [
            both[both.model == name].set_index(["seed", "group"])[MET]
            for name in MODELS
        ]
        (tables[0] - tables[1]).to_csv(DEST / "vibe_minus_pyro_pp.csv")
    else:
        print("No paired seeds yet")
    print("Results", DEST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    require(
        subprocess.check_output(
            ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
        ).strip()
        == "c9b7219c51f5b18b0a010e093a833776787a02d0",
        "Upstream version",
    )
    subprocess.run(
        ["git", "-C", str(SRC), "diff", "--quiet", "HEAD", "--", "src"], check=True
    )
    subprocess.run(["sha256sum", "-c", "ready.sha256"], cwd=P, check=True)
    require(
        (v.OUT / "config.json").exists() and (v.OUT / "ready.json").exists(),
        "Missing ViBE cache",
    )
    v.setup()
    require(
        read(v.OUT / "ready.json")
        == dict(stats=sha(v.OUT / "stats.npy"), config=sha(v.OUT / "config.json")),
        "Cache mismatch",
    )
    rows = v.m.rows["test"]
    ds = v.Samples("test")
    require(
        [r["key"] for r in ds.rows] == [q["target_key"] for q in rows],
        "Unexpected manifest order",
    )
    stats = load_fp_stats(P / "fp_stats.npz")
    v.ref.data.freeze(
        DEST / "config.json",
        dict(
            script=sha(Path(__file__)),
            manifest=sha(v.MAN / "windows.json"),
            stats=sha(P / "fp_stats.npz"),
            vibe=sha(v.OUT / "config.json"),
        ),
    )
    y, h, b, r = masks()
    require(
        all(np.array_equal(a["new"], t) for a, t in zip(ds.rows, y, strict=True)),
        "ViBE targets differ",
    )
    baseline = table(rows, split_counts(r, y, h, b), 0, "BA_rule", 0)
    print("Six-observation rule", scores(baseline[baseline.group == "all"]))
    frames = [baseline]
    checks = []
    for name in MODELS:
        pending = {}
        infos = {}
        found = {}
        for seed in v.SEEDS:
            info = model_info(seed, name)
            if not info:
                print("pending", seed, name)
                continue
            file = DEST / f"{name}-{seed}.npz"
            signature = dict(
                seed=seed,
                name=name,
                sha256=sha(info[0]),
                threshold=info[1],
                epoch=info[2],
            )
            v.ref.data.freeze(file.with_suffix(".json"), signature)
            infos[seed] = info
            if file.exists():
                found[seed] = unpack(file)["pred"]
            else:
                pending[seed] = info
        print(name, "available", list(infos), "to replay", list(pending))
        if opt.check:
            for s, info in infos.items():
                load_net(name, s, info, torch.device("cpu"))
            continue
        if pending:
            require(torch.cuda.is_available(), "CUDA allocation required")
            device = torch.device("cuda")
            print(torch.cuda.get_device_name())
            new = infer(name, pending, device, rows, ds, y, stats)
            for s, pred in new.items():
                save_arrays(DEST / f"{name}-{s}.npz", pred=pred)
            found.update(new)
            torch.cuda.empty_cache()
        for s, info in infos.items():
            f = table(rows, split_counts(found[s], y, h, b), s, name, info[1])
            checks.append(
                dict(
                    seed=s,
                    model=name,
                    epoch=info[2],
                    threshold=info[1],
                    **replay_check(f, info[3]),
                )
            )
            frames.append(f)
    if opt.check:
        print("PASS available checkpoint loads and target audit")
        return
    require(checks, "No checkpoints")
    summarize(frames, checks)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
