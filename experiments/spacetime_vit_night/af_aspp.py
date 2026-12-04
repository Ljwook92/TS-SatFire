"""TS2 active fire. Reuse archived baselines and train paired ASPP ablations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn

import task_specific_ts2 as task
from clean_ts4 import dataset as last_windows

# Each variant specifies its archived reference and optional dilation rates.
VARIANTS = {
    "AF_base": ("AF_base", None),
    "AF_base_ASPP": ("AF_base", (1, 2, 4)),
    "AF_base_control": ("AF_base", (1, 1, 1)),
    "AF_aux": ("AF_aux", None),
    "AF_aux_ASPP": ("AF_aux", (1, 2, 4)),
}
COMPLETE = {**VARIANTS, "AF_aux_control": ("AF_aux", (1, 1, 1))}
BINS = ("within_1px", "over_1_to_3px", "over_3px", "no_fire")
KEY = ["event", "start", "end", "slot", "date"]


class PyramidAF(task.TaskViT):
    """Mix valid patches separately for each time slot before upsampling."""

    def __init__(self, rates, ts=2):
        super().__init__(ts=ts)

        def branch(kernel, rate=1):
            return nn.Sequential(
                nn.Conv2d(32, 16, kernel, padding=(kernel // 2) * rate, dilation=rate, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )

        self.branches = nn.ModuleList([branch(1)] + [branch(3, rate) for rate in rates])
        self.context = branch(1)
        self.project = nn.Conv2d(16 * (2 + len(rates)), 32, 1)
        # All variants start with the identical TaskViT function and shared weights.
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def refine_patches(self, z, valid):
        x = z.flatten(0, 1).permute(0, 3, 1, 2)
        mask = valid.flatten(0, 1).unsqueeze(1)
        avg = (x * mask).sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True).clamp_min(1)
        features = [branch(x) for branch in self.branches]
        features.append(self.context(avg).expand(-1, -1, *x.shape[-2:]))
        residual = self.project(torch.cat(features, dim=1)) * mask
        return z + residual.permute(0, 2, 3, 1).reshape_as(z)


def audit(clean, archive):
    cache = clean / "cache"
    settings = json.loads((archive / "settings.json").read_text())
    if Path(settings["clean"]).resolve() != clean.resolve():
        raise ValueError("Archived AF run used a different clean folder")
    if not (archive / "extra/ready").exists():
        raise FileNotFoundError(archive / "extra/ready")
    split = pd.read_csv(clean / "split.csv", dtype=str)
    active = split[split.role != "excluded"].copy()
    active["partition"] = active.role.replace({"test_af": "test", "test_ba": "test"})
    meta = pd.read_csv(cache / "manifest.csv", dtype={"event": str})
    if (
        not active.event.is_unique
        or active.component.isna().any()
        or active.groupby("component").partition.nunique().max() != 1
        or meta.duplicated(["event", "date"]).any()
        or set(zip(meta.event, meta.role)) != set(zip(active.event, active.role))
    ):
        raise ValueError("Inconsistent clean partition or overlapping components")
    official = pd.read_csv(Path(__file__).with_name("official_af_hashes.csv"))
    test = meta[meta.role == "test_af"]
    if set(zip(test.event, test.date)) != set(zip(official.event, official.date)):
        raise ValueError("Unexpected official AF cohort")
    targets = task.target_dates(meta).query("task == 'AF'")
    if (targets.event.nunique(), len(targets)) != (17, 85):
        raise ValueError("Expected 17 fires and 85 common last days")
    for r in meta[meta.role != "test_ba"].itertuples():
        for folder in (cache, archive / "extra"):
            if not (folder / r.file).is_file():
                raise FileNotFoundError(folder / r.file)
    return (
        settings,
        set(zip(targets.event, targets.date)),
        official.set_index(["event", "date"]).sha256,
    )


def restore(model, path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.inference_mode()
def positive_logits(model, val, args):
    scores = []
    for x, y, k, *_ in task.loader(val, args.batch):
        logits = model(x.to(args.device))[:, -1, 0].cpu()
        scores.append(logits[y[:, -1, 0] & k[:, -1, 0]].numpy())
    scores = np.concatenate(scores)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite validation AF scores")
    return scores


def match_cut(scores, count):
    # Closest attainable validation TP count, including ties at identical logits.
    values, frequencies = np.unique(scores, return_counts=True)
    hits = np.cumsum(frequencies[::-1])[::-1]
    candidates = np.r_[values, np.nextafter(values[-1], np.float32(np.inf)), 0.0]
    hits = np.r_[hits, 0, (scores >= 0).sum()]
    best = np.lexsort((np.abs(candidates), np.abs(hits - count)))[0]
    return float(candidates[best])


def regions(truth, known):
    background = known & ~truth
    if not truth.any():
        return {"no_fire": background}
    distance = distance_transform_edt(~truth)
    return {
        "within_1px": background & (distance <= 1),
        "over_1_to_3px": background & (distance > 1) & (distance <= 3),
        "over_3px": background & (distance > 3),
    }


@torch.inference_mode()
def measure(models, data, args, protocol, cuts, hashes=None, ts4=False):
    rows = []
    for batch in task.loader(data, 1 if ts4 else args.batch):
        if ts4:
            x, y, events, _, dates = batch
            predictions = {
                "TS4_clean": models["TS4_clean"](x[:, 0].to(args.device), 0).cpu().numpy()
            }
            known, y = y[:, 2], y[:, 0]
        else:
            x, y, known, events, dates = batch
            x = x.to(args.device)
            predictions = {name: net(x)[:, :, 0].cpu().numpy() for name, net in models.items()}
            known, y = known[:, :, 0], y[:, :, 0]
        for i, event in enumerate(events):
            for slot in range(len(dates)) if protocol == "paper" else [len(dates) - 1]:
                day = dates[slot][i]
                mask = known[i, slot].numpy()
                truth = y[i, slot].numpy() & mask
                if hashes is not None:
                    digest = hashlib.sha256(np.packbits(truth).tobytes()).hexdigest()
                    if not mask.all() or digest != hashes.loc[(event, day)]:
                        raise ValueError(f"Official AF target mismatch {event}/{day}")
                elif not mask.any():
                    continue
                zones = regions(truth, mask)
                for name, logits in predictions.items():
                    values = logits[i, slot]
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite predictions for {name}")
                    modes = {"fixed_05": 0.0}
                    if protocol != "paper" and not ts4:
                        modes["val_recall"] = cuts[name]
                    for mode, cut in modes.items():
                        pred = (values >= cut) & mask
                        row = dict(
                            arm=name,
                            protocol=protocol,
                            mode=mode,
                            event=event,
                            start=dates[0][i],
                            end=dates[-1][i],
                            slot=slot,
                            date=day,
                            known=int(mask.sum()),
                            tp=int((pred & truth).sum()),
                            fp=int((pred & ~truth).sum()),
                            fn=int((truth & ~pred).sum()),
                        )
                        for zone in BINS:
                            area = zones.get(zone)
                            row["bg_" + zone] = int(area.sum()) if area is not None else 0
                            row["fp_" + zone] = int((pred & area).sum()) if area is not None else 0
                        if sum(row["fp_" + zone] for zone in BINS) != row["fp"]:
                            raise ValueError("Incomplete false positive partition")
                        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["iou"], frame["f1"] = task.ratio_table(frame)
    return frame


def report(frame, out, role):
    results, events, distances = [], [], []
    frame.to_csv(out / f"{role}_frames.csv", index=False)
    for (protocol, mode), part in frame.groupby(["protocol", "mode"], sort=False):
        base = part[part.arm == "AF_base"].set_index(["event", "date"], verify_integrity=True)
        for arm, group in part.groupby("arm", sort=False):
            check = group.set_index(["event", "date"], verify_integrity=True)
            pd.testing.assert_index_equal(check.index, base.index)
            np.testing.assert_array_equal(check.tp + check.fn, base.tp + base.fn)
            np.testing.assert_array_equal(check.known, base.known)
            keys = dict(protocol=protocol, mode=mode, arm=arm)
            stats = group.groupby("event").agg(
                days=("date", "size"),
                iou=("iou", "mean"),
                f1=("f1", "mean"),
                tp=("tp", "sum"),
                fp=("fp", "sum"),
                fn=("fn", "sum"),
            )
            events.append(stats.reset_index().assign(**keys))
            tp, fp, fn = map(int, group[["tp", "fp", "fn"]].sum())
            results.append(
                dict(
                    **keys,
                    events=len(stats),
                    slots=len(group),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    macro_iou=stats.iou.mean(),
                    macro_f1=stats.f1.mean(),
                    pooled_iou=tp / (tp + fp + fn),
                    pooled_f1=2 * tp / (2 * tp + fp + fn),
                    precision=tp / (tp + fp) if tp + fp else np.nan,
                    recall=tp / (tp + fn),
                )
            )
            for zone in BINS:
                bg, alarms = group["bg_" + zone].sum(), group["fp_" + zone].sum()
                distances.append(
                    dict(
                        **keys,
                        zone=zone,
                        background=bg,
                        fp=alarms,
                        fp_rate=alarms / bg if bg else np.nan,
                    )
                )
    table = pd.DataFrame(results)
    table["reference"] = table.arm.map({k: v[0] for k, v in COMPLETE.items()}).fillna("TS4_clean")
    refs = table.set_index(["protocol", "mode", "arm"])
    for metric in ["macro_iou", "pooled_iou", "macro_f1", "pooled_f1", "fp", "fn"]:
        scale = 1 if metric in ("fp", "fn") else 100
        table["delta_" + metric + ("_pp" if scale == 100 else "")] = [
            (getattr(r, metric) - refs.loc[(r.protocol, r.mode, r.reference), metric]) * scale
            for r in table.itertuples()
        ]
    table.to_csv(out / f"{role}_summary.csv", index=False)
    pd.concat(events).to_csv(out / f"{role}_events.csv", index=False)
    distance_table = pd.DataFrame(distances)
    distance_table.to_csv(out / f"{role}_fp_distance.csv", index=False)
    for metric in ("iou", "f1"):
        table[metric + " (pooled)"] = [
            f"{m:.2%} ({p:.2%})"
            for m, p in zip(table["macro_" + metric], table["pooled_" + metric])
        ]
    for col in ("precision", "recall"):
        table[col] = table[col].map("{:.2%}".format)
    print(
        role,
        table[
            [
                "protocol",
                "mode",
                "arm",
                "reference",
                "events",
                "slots",
                "iou (pooled)",
                "f1 (pooled)",
                "precision",
                "recall",
                "fp",
                "fn",
                "delta_fp",
                "delta_fn",
            ]
        ].to_string(index=False),
        sep="\n",
        flush=True,
    )
    if role == "test":
        counts = distance_table[distance_table.protocol == "last_day"].pivot(
            index=["mode", "arm"], columns="zone", values="fp"
        )
        print("Last-day FP by distance to AF", counts[list(BINS)].to_string(), sep="\n", flush=True)


def run(args):
    clean, archive, out = args.clean, args.archive, args.out
    cache, extra = clean / "cache", archive / "extra"
    settings, targets, hashes = audit(clean, archive)
    args.epochs, args.batch, args.lr = (settings[key] for key in ("epochs", "batch", "lr"))
    files = [
        clean / "split.csv",
        clean / "best.pt",
        cache / "manifest.csv",
        cache / "norm.npz",
        archive / "settings.json",
        extra / "norm.npz",
        archive / "AF_base/best.pt",
        archive / "AF_aux/best.pt",
    ]
    files.extend(
        archive / arm / f"{protocol}_frames.csv"
        for arm in ("AF_base", "AF_aux")
        for protocol in ("paper", "last_day")
    )
    config = dict(
        settings=settings,
        seed=4211,
        variants=VARIANTS,
        device=args.device,
        sources={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    previous = getattr(args, "previous", None)
    variants = VARIANTS
    if previous is not None:
        if previous.resolve() == out.resolve():
            raise ValueError("Use a separate folder for the new control")
        if json.loads((previous / "config.json").read_text()) != json.loads(json.dumps(config)):
            raise ValueError("Previous ASPP settings, split or source files differ")
        variants = COMPLETE
        config["variants"] = variants
        config["previous"] = str(previous.resolve())
        config["reused"] = {
            name: hashlib.sha256((previous / name / "best.pt").read_bytes()).hexdigest()
            for name, (_, rates) in VARIANTS.items()
            if rates
        }
    record = out / "config.json"
    content = json.dumps(config, indent=2)
    if record.exists() and record.read_text() != content:
        raise ValueError("Resume inputs differ. Use a new output folder.")
    record.write_text(content)
    print("Epochs", args.epochs, "batch", args.batch, "learning rate", args.lr, flush=True)
    models = {
        name: restore(task.TaskViT(), archive / name / "best.pt", args.device)
        for name, (_, rates) in variants.items()
        if rates is None
    }
    ts4 = restore(task.NightViT(ts=4), clean / "best.pt", args.device)
    train = task.Images(cache, extra, "train", "AF_base", "train")
    val = task.Images(cache, extra, "val", "AF_base", "paper")
    # AF_base and AF_aux share all images and both labels. Only the loss uses the aux flag.
    for name, (base, rates) in variants.items():
        if rates is None:
            continue
        if previous is not None and name in config["reused"]:
            print("Reusing", name, flush=True)
            models[name] = restore(PyramidAF(rates), previous / name / "best.pt", args.device)
            continue
        torch.manual_seed(4211)
        folder = out / name
        folder.mkdir(exist_ok=True)
        model = PyramidAF(rates).to(args.device)
        print(name, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
        task.fit(model, train, val, folder, task.ARMS[base][2], args)
        models[name] = model.eval()
    models = {name: models[name] for name in variants}
    dense = task.Images(cache, extra, "val", "AF_base", "dense")
    dense.windows = [
        w
        for w in dense.windows
        if w[2][0] is not None
        and (pd.Timestamp(w[2][-1].date) - pd.Timestamp(w[2][0].date)).days == 1
    ]
    positive = {name: positive_logits(model, dense, args) for name, model in models.items()}
    cuts, calibration = {}, []
    for name, (base, rates) in variants.items():
        scores = positive[name]
        target = int((positive[base] >= 0).sum())
        cut = match_cut(scores, target) if rates else 0.0
        cuts[name] = cut
        calibration.append(
            dict(
                arm=name,
                reference=base,
                logit_cut=cut,
                probability=float(torch.sigmoid(torch.tensor(cut))),
                target_recall=target / len(scores),
                val_recall=(scores >= cut).mean(),
            )
        )
    pd.DataFrame(calibration).to_csv(out / "validation_thresholds.csv", index=False)
    report(measure(models, dense, args, "last_day", cuts), out, "val")

    # All checkpoint and threshold choices are frozen before scoring official dates.
    frames = []
    for protocol in ("last_day", "paper"):
        data = task.Images(
            cache, extra, "test_af", "AF_base", "dense" if protocol == "last_day" else "paper"
        )
        if protocol == "last_day":
            data.windows = [w for w in data.windows if (w[0], w[2][-1].date) in targets]
        test = measure(models, data, args, protocol, cuts, hashes)
        expected = targets if protocol == "last_day" else set(hashes.index)
        for arm in ("AF_base", "AF_aux"):
            recorded = pd.read_csv(archive / arm / f"{protocol}_frames.csv", dtype={"event": str})
            replay = test[(test.arm == arm) & (test["mode"] == "fixed_05")]
            if set(zip(replay.event, replay.date)) != expected or len(replay) != len(expected):
                raise ValueError("Incomplete official AF dates")

            def indexed(f):
                return (
                    f.assign(positives=f.tp + f.fn)
                    .set_index(KEY, verify_integrity=True)
                    .sort_index()
                )

            old, current = indexed(recorded), indexed(replay)
            pd.testing.assert_frame_equal(
                old[["known", "positives"]], current[["known", "positives"]]
            )
            diff = current[["tp", "fp", "fn"]] - old[["tp", "fp", "fn"]]
            if diff.ne(0).any().any():
                diff.to_csv(out / f"{arm}_{protocol}_replay_delta.csv")
                print(
                    "Archive counts differ, reporting paired replay",
                    arm,
                    protocol,
                    diff.abs().sum().to_dict(),
                )
        frames.append(test)
    last = last_windows(cache, ["test_af"], {("AF", event, day) for event, day in targets})
    frames.append(measure({"TS4_clean": ts4}, last, args, "last_day", {}, hashes, ts4=True))
    report(pd.concat(frames, ignore_index=True), out, "test")
    print("Results:", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "archive", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--previous", type=Path, help="Reuse the original ASPP run and fit only AF_aux_control"
    )
    options = parser.parse_args()
    options.device = "cuda"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    run(options)
