"""ViT with a boundary-gated spread U-Net. Compare three temporal reductions per input length."""

from copy import deepcopy
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import inputs as d
from network import (
    FireViT,
    SpreadUNet,
    TEMPORAL_MODES,
    boundary_loss,
    segmentation_loss,
    detection_loss,
)

SEED = 4211
CUTS = np.arange(1, 1000, dtype="f4") / 1000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def loader(data, epoch=0):
    # Shuffle events, then retain day order to reuse overlapping daily rasters.
    groups = {}
    for i, row in enumerate(data.rows):
        groups.setdefault(row["event"], []).append(i)
    events = list(groups)
    if epoch:
        np.random.default_rng(SEED + epoch).shuffle(events)
    return DataLoader(
        data,
        batch_size=1,
        sampler=[idx for e in events for idx in groups[e]],
        num_workers=0,
    )


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def infer(model, x, stage):
    if stage == "vit":
        return model(x["v"], x["valid"])[0], None
    return model(x["v"], x["valid"], x["u"])


def train_epoch(model, data, opt, device, epoch, stage):
    model.train()
    total = 0.0
    for batch in loader(data, epoch):
        x = move(batch, device)
        opt.zero_grad(set_to_none=True)
        aux, pred = infer(model, x, stage)
        loss = detection_loss(aux, x)
        if pred is not None:
            loss = 0.25 * loss * sum(int(x["known"][:, j].any()) for j in [0, 1])
            loss = (
                loss
                + segmentation_loss(pred, x["new"], x["eligible"])
                + boundary_loss(pred, x["owner"], x["new"])
            )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += loss.item()
    return total / len(data)


def counts(p, y, ok, cut):
    if not np.isfinite(p).all():
        raise ValueError("Invalid predicted probability")
    mask = (p >= cut) & ok
    tp = int((mask & y).sum())
    fp = int((mask & ~y).sum())
    fn = int((~mask & y & ok).sum())
    u = tp + fp + fn
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        iou=tp / u if u else 1.0,
        f1=2 * tp / (u + tp) if u else 1.0,
    )


@torch.inference_mode()
def evaluate(model, data, device, task, cut=0.5):
    model.eval()
    rows = []
    for x in loader(data):
        event = x["event"][0]
        date = x["date"][0]
        b = move(x, device)
        if task == "spread":
            p = infer(model, b, "spread")[1][0].sigmoid().cpu().numpy()
            y = x["new"][0].numpy()
            ok = x["eligible"][0].numpy()
            if cut is None:
                if not np.isfinite(p).all():
                    raise ValueError("Invalid prediction")
                tp = y.sum() - np.searchsorted(np.sort(p[y]), CUTS)
                fp = (ok & ~y).sum() - np.searchsorted(np.sort(p[ok & ~y]), CUTS)
                u = y.sum() + fp
                rows.append(
                    (
                        event,
                        np.divide(tp, u, out=np.ones_like(u, dtype=float), where=u > 0),
                    )
                )
            else:
                rows.append(
                    dict(event=event, date=date, task=task, **counts(p, y, ok, cut))
                )
        else:
            z = infer(model, b, "vit")[0][0].sigmoid().cpu().numpy()
            for j, label in enumerate(("AF", "BA")):
                if task not in ("vit", label):
                    continue
                known = x["known"][0, j].numpy()
                if known.any():
                    rows.append(
                        dict(
                            event=event,
                            date=date,
                            task=label,
                            **counts(z[j], x["y"][0, j].numpy(), known, 0.5),
                        )
                    )
    if not rows:
        raise ValueError("No valid observations")
    if cut is None:
        grouped = {}
        for e, curve in rows:
            grouped.setdefault(e, []).append(curve)
        score = np.mean([np.mean(g, 0) for g in grouped.values()], 0)
        ties = np.flatnonzero(score == score.max())
        i = ties[np.argmin(abs(CUTS[ties] - 0.5))]
        return float(score[i]), float(CUTS[i])
    return pd.DataFrame(rows)


def fit(model, train, val, device, stage, folder, epochs):
    folder.mkdir(exist_ok=True, parents=True)
    mode = getattr(model, "temporal_mode", "vit")
    model.to(device)
    params = (
        model.parameters()
        if stage == "vit"
        else [
            dict(params=model.vit.parameters(), lr=1e-5),
            dict(
                params=[
                    p
                    for name, p in model.named_parameters()
                    if not name.startswith("vit.")
                ],
                lr=1e-4,
            ),
        ]
    )
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    history = []
    last = folder / "last.pt"
    if last.exists():
        ck = load(last)
        if ck["ts"] != train.ts or ck["stage"] != stage or ck["mode"] != mode:
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
    for epoch in range(len(history) + 1, epochs + 1):
        loss = train_epoch(model, train, opt, device, epoch, stage)
        if stage == "vit":
            scores = evaluate(model, val, device, "vit")
            score = float(
                scores.groupby(["task", "event"])
                .iou.mean()
                .groupby("task")
                .mean()
                .mean()
            )
            cut = 0.5
        else:
            score, cut = evaluate(model, val, device, "spread", None)
        row = dict(epoch=epoch, loss=loss, macro_iou=score, threshold=cut)
        if score > max([q["macro_iou"] for q in history], default=-1):
            save(
                dict(
                    model=model.state_dict(), ts=train.ts, stage=stage, mode=mode, **row
                ),
                folder / "best.pt",
            )
        history.append(row)
        save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                ts=train.ts,
                stage=stage,
                mode=mode,
                history=history,
            ),
            last,
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(f"TS{train.ts} {mode}", row, flush=True)
    best = load(folder / "best.pt")
    if (best["ts"], best["stage"], best["mode"]) != (train.ts, stage, mode):
        raise ValueError("Best checkpoint mismatch")
    model.load_state_dict(best["model"])
    return {k: v for k, v in best.items() if k != "model"}


def summarize(f):
    m = f.groupby("event")[["iou", "f1"]].mean().mean()
    return dict(
        events=f.event.nunique(),
        windows=len(f),
        macro_iou=m.iou,
        macro_f1=m.f1,
        **f[["tp", "fp", "fn"]].sum().to_dict(),
    )


def report(frames, common, out):
    tables = []
    for (ts, task), group in frames.groupby(["ts", "task"]):
        if set(group["mode"]) != set(TEMPORAL_MODES):
            raise ValueError(f"Missing method for TS{ts} {task}")
        reference = None
        for mode in TEMPORAL_MODES:
            g = group[group["mode"] == mode]
            keys = g.set_index(["event", "date"], verify_integrity=True).sort_index()
            truth = keys.tp + keys.fn
            if reference is None:
                reference = truth
            else:
                pd.testing.assert_series_equal(reference, truth)
    for (ts, mode, task), g in frames.groupby(["ts", "mode", "task"], sort=False):
        part = g.set_index(["event", "date"], verify_integrity=True).sort_index()
        scopes = {"native": part}
        if task == "spread":
            if len(common.difference(part.index)):
                raise ValueError("Incomplete common test set")
            scopes["common6"] = part.loc[common]
        for scope, rows in scopes.items():
            for cohort in ["all", "growth"] if task == "spread" else ["all"]:
                subset = rows if cohort == "all" else rows[rows.tp + rows.fn > 0]
                if not subset.empty:
                    tables.append(
                        dict(
                            ts=ts,
                            mode=mode,
                            task=task,
                            scope=scope,
                            cohort=cohort,
                            **summarize(subset.reset_index()),
                        )
                    )
    summary = pd.DataFrame(tables)
    summary.to_csv(out / "test_summary.csv", index=False)
    compare = summary[summary.task == "spread"].copy()
    keys = ["ts", "scope", "cohort"]
    metrics = ["macro_iou", "macro_f1", "fp", "fn"]
    baseline = compare[compare["mode"] == "mean"][keys + metrics]
    compare = compare.merge(
        baseline, on=keys, suffixes=("", "_baseline"), validate="many_to_one"
    )
    for metric in metrics:
        delta = compare[metric] - compare.pop(metric + "_baseline")
        if metric.startswith("macro"):
            compare["delta_" + metric + "_pp"] = 100 * delta
        else:
            compare["delta_" + metric] = delta
    compare.to_csv(out / "comparison.csv", index=False)
    print(compare.to_string(index=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["raw", "clean", "assets", "out"]:
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--vit-epochs", type=int, default=30)
    parser.add_argument(
        "--ts", type=int, choices=(2, 4, 6), nargs="+", default=[2, 4, 6]
    )
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if len(set(args.ts)) != len(args.ts):
        raise ValueError("Choose each length at most once")
    print(
        "Lengths",
        args.ts,
        "modes",
        TEMPORAL_MODES,
        "ViT epochs",
        args.vit_epochs,
        "joint epochs",
        args.epochs,
    )
    if min(args.epochs, args.vit_epochs) < 1:
        raise ValueError("Epochs must be positive")
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    w = d.setup(args.raw, args.clean, args.assets)
    print(w.groupby(["ts", "role"]).size().unstack())
    out = args.out
    out.mkdir(exist_ok=True, parents=True)

    common = pd.MultiIndex.from_frame(
        w[(w.ts == 6) & (w.role == "test_ba")][["event", "target_date"]].rename(
            columns={"target_date": "date"}
        )
    )
    for ts in [2, 4, 6]:
        if len(
            common.difference(
                pd.MultiIndex.from_frame(
                    w[(w.ts == ts) & (w.role == "test_ba")][["event", "target_date"]]
                )
            )
        ):
            raise ValueError("Different common dates")
    if args.audit:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a CUDA GPU node")
    device = "cuda"
    files = [
        args.clean / "split.csv",
        args.assets / "boundary_gpu/assets/windows.csv.gz",
        args.assets / "boundary_gpu/assets/firms.csv.gz",
        args.assets / "spacetime_vit/assets/af_thresholds.json",
        args.assets / "spacetime_vit_night/official_af_hashes.csv",
        *Path(__file__).parent.glob("*.py"),
    ]
    cfg = dict(
        seed=SEED,
        lengths=args.ts,
        modes=list(TEMPORAL_MODES),
        epochs=args.epochs,
        vit_epochs=args.vit_epochs,
        paths={k: str(getattr(args, k).resolve()) for k in ["raw", "clean", "assets"]},
        hashes={f.name: digest(f) for f in files},
        projection_std=0.001,
        vit=d.RAW[:8] + d.D_NAMES[:5],
        spread=d.RAW[8:] + d.D_NAMES[5:] + d.B_NAMES,
        forecast_issue_times="unverified, retrospective",
        batch=1,
    )
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Resume settings or inputs changed")
    config.write_text(json.dumps(cfg, indent=2))
    w.to_csv(out / "windows.csv", index=False)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    if not (cache / "complete").exists():
        needed = (
            sum(
                len(days)
                for e, days in d.dates.items()
                if not (cache / e / "done").exists()
            )
            * 11
            * 1024**2
        )
        if shutil.disk_usage(cache).free < needed:
            raise OSError(f"Allow {needed/2**30:.1f} GiB for remaining daily cache")
        for e in d.roles.index:
            d.build_event(e, cache)
            print("Cached", e, flush=True)
        (cache / "complete").touch()
    choices = []
    for ts in args.ts:
        folder = out / f"ts{ts}"
        folder.mkdir(exist_ok=True)
        split = w[w.ts == ts]
        tr = split[split.role == "train"]
        va = split[split.role == "val"]
        statsfile = folder / "stats.npy"
        if not statsfile.exists():
            np.save(statsfile, d.normalization(tr, cache))
        stats = np.load(statsfile)
        train = d.Samples(tr, cache, stats, ts)
        val = d.Samples(va, cache, stats, ts)
        torch.manual_seed(SEED)
        vit = FireViT(ts)
        fit(vit, train, val, device, "vit", folder / "vit", args.vit_epochs)
        vit.cpu()
        # Compare TS on identical validation dates with thresholds locked from validation.
        common_val = va.merge(
            w[(w.ts == 6) & (w.role == "val")][["event", "target_date"]],
            on=["event", "target_date"],
            validate="one_to_one",
        )
        if len(common_val) != 200:
            raise ValueError("Unexpected shared validation dates")
        for mode in TEMPORAL_MODES:
            # A fresh copy prevents the previous joint fit from updating the next arm.
            torch.manual_seed(SEED)
            model = SpreadUNet(deepcopy(vit), temporal_mode=mode)
            arm = folder / mode
            choice = fit(model, train, val, device, "spread", arm, args.epochs)
            vf = evaluate(
                model,
                d.Samples(common_val, cache, stats, ts),
                device,
                "spread",
                choice["threshold"],
            )
            vf.to_csv(arm / "common_validation.csv", index=False)
            choice["common_val_iou"] = float(summarize(vf)["macro_iou"])
            choices.append(choice)
            del model
        del vit
    # Freeze every decision before measuring any test score.
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                validation=choices,
                selected=max(choices, key=lambda x: x["common_val_iou"]),
            ),
            indent=2,
        )
    )
    frames = []
    for choice in choices:
        ts = choice["ts"]
        folder = out / f"ts{ts}"
        stats = np.load(folder / "stats.npy")
        mode = choice["mode"]
        arm = folder / mode
        model = SpreadUNet(FireViT(ts), temporal_mode=mode)
        ck = load(arm / "best.pt")
        if (ck["ts"], ck["mode"], ck["epoch"], ck["threshold"]) != (
            ts,
            mode,
            choice["epoch"],
            choice["threshold"],
        ):
            raise ValueError("Test checkpoint differs from validation choice")
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        test = w[(w.ts == ts) & (w.role == "test_ba")]
        rows = evaluate(
            model,
            d.Samples(test, cache, stats, ts),
            device,
            "spread",
            choice["threshold"],
        )
        for role, task in [("test_af", "AF"), ("test_ba", "BA")]:
            ds = d.Samples(d.detection_rows(role, ts), cache, stats, ts, False)
            det = evaluate(model.vit, ds, device, task)
            rows = pd.concat([rows, det], ignore_index=True)
        rows = rows.assign(ts=ts, mode=mode)
        if rows.groupby("task").size().to_dict() != dict(
            AF=85, BA=699, spread=len(test)
        ):
            raise ValueError(f"Incomplete test evaluation TS{ts}")
        rows.to_csv(arm / "test_frames.csv", index=False)
        frames.append(rows)
        del model
    frames = pd.concat(frames, ignore_index=True)
    frames.to_csv(out / "test_frames.csv", index=False)
    report(frames, common, out)
    print("Results", out)


if __name__ == "__main__":
    main()
