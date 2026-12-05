"""Compare three and six boundary inputs under the reference-windows protocol."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import inputs as d
import ref_data as data
import reference as ref
import run as r
import variants as old

ARMS = ("full", "velocity")
CORE = ("inputs.py", "ref_data.py", "reference.py", "run.py", "network.py")


class MotionSamples(data.Samples):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        q = self.rows[index]
        e = q["event"]
        indices = q["indices"]
        if not self.spread or indices != tuple(
            range(q["target_index"] - self.ts, q["target_index"])
        ):
            raise ValueError("Unexpected spread history")
        extra = np.zeros((self.ts, 3, d.N, d.N), "f4")
        for j, (a, b) in enumerate(zip(indices, indices[1:]), 1):
            # Keep the source window. Never infer daily motion across missing days.
            if (d.dates[e][b] - d.dates[e][a]).days != 1:
                continue
            idx, vec = old.motion(self.cache, e, b)
            extra[j].reshape(3, -1)[:, idx] = vec.T
        sample["u"] = np.concatenate([sample["u"], extra], axis=1)
        return sample


def model(ts, arm, weights):
    if arm not in ARMS:
        raise ValueError(arm)
    vit = r.FireViT(ts)
    vit.load_state_dict(weights)
    net = ref.joint(vit, "full")
    net.experiment_arm = arm
    if arm == "velocity":
        for block in (net.encoder.full, net.encoder.history[0]):
            conv = block[0]
            conv.weight = torch.nn.Parameter(
                torch.nn.functional.pad(conv.weight, (0, 0, 0, 0, 0, 0, 0, 3))
            )
            conv.in_channels += 3
    return net


def compare(tables, dest, split):
    keys = ["mode", "event", "target_date"]
    same = ["tp_plus_fn", "calendar_consecutive", "lead_days", "any_finite"]
    frames = []
    for arm in ARMS:
        f = tables[arm].copy()
        f["tp_plus_fn"] = f.tp + f.fn
        frames.append(f.set_index(keys, verify_integrity=True).sort_index())
    a, b = frames
    pd.testing.assert_frame_equal(a[same], b[same])
    a[same].join(a[["iou", "f1", "fp", "fn"]].add_prefix("base_")).join(
        b[["iou", "f1", "fp", "fn"]].add_prefix("velocity_")
    ).to_csv(dest / f"{split}_pairs.csv")
    rows = []
    events = []
    for mode, group in a.reset_index().groupby("mode"):
        for name, keep in [
            ("source_order", np.ones(len(group), bool)),
            ("calendar", group.calendar_consecutive),
            ("lead_1day", group.lead_days == 1),
            ("any_finite", group.any_finite),
        ]:
            for growth in (False, True):
                sub = group[keep & ((group.tp_plus_fn > 0) if growth else True)]
                if sub.empty:
                    continue
                cohort = name + ("_growth" if growth else "")
                idx = sub.set_index(keys).index
                stats = []
                by_event = []
                for arm, f in zip(ARMS, (a, b)):
                    y = f.loc[idx].reset_index()
                    stats.append(r.summarize(y))
                    by_event.append(
                        y.groupby("event").agg(
                            windows=("iou", "size"),
                            iou=("iou", "mean"),
                            f1=("f1", "mean"),
                            fp=("fp", "sum"),
                            fn=("fn", "sum"),
                        )
                    )
                left, right = by_event
                ev = left.add_prefix("base_").join(right.add_prefix("velocity_"))
                ev["delta_iou_pp"] = 100 * (right.iou - left.iou)
                events.append(ev.assign(mode=mode, cohort=cohort).reset_index())
                for arm, s in zip(ARMS, stats):
                    rows.append(
                        dict(
                            mode=mode,
                            cohort=cohort,
                            arm=arm,
                            **s,
                            delta_iou_pp=100 * (s["macro_iou"] - stats[0]["macro_iou"]),
                            delta_f1_pp=100 * (s["macro_f1"] - stats[0]["macro_f1"]),
                            delta_fp=s["fp"] - stats[0]["fp"],
                            delta_fn=s["fn"] - stats[0]["fn"],
                        )
                    )
    pd.concat(events).to_csv(dest / f"{split}_events.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(dest / f"{split}_comparison.csv", index=False)
    print(
        split,
        result[result["mode"] == "validation_cut"].to_string(index=False),
        flush=True,
    )
    return result


def select_source(args, identity):
    path = args.out / "source.json"
    if path.exists():
        old_path = json.loads(path.read_text())["source"]
        if (args.fresh and old_path) or (
            args.source and str(args.source.resolve()) != old_path
        ):
            raise ValueError("Resume source changed")
        candidates = [Path(old_path)] if old_path else []
    elif args.source:
        candidates = [args.source.resolve()]
    elif args.fresh:
        candidates = []
    else:
        candidates = sorted(args.out.parent.glob("reference-*/settings.json"))
        candidates = [p.parent.resolve() for p in candidates]
    ready = []
    pending = []
    for p in candidates:
        cfg = json.loads((p / "settings.json").read_text())
        if (
            args.ts not in cfg["ts"]
            or "full" not in cfg["arms"]
            or any(cfg[k] != v for k, v in identity.items())
        ):
            continue
        base = p / f"ts{args.ts}"
        if (base / "full/selection.json").is_file():
            ready.append(p)
        else:
            pending.append(p)
    if len(ready) > 1 or (
        not ready and (candidates and (pending or args.source or path.exists()))
    ):
        raise ValueError(
            f"Choose a completed matching --source or use --fresh in a new run. Ready {ready}, incomplete {pending}"
        )
    src = ready[0] if ready else None
    record = dict(source=str(src) if src else None)
    if src:
        base = src / f"ts{args.ts}"
        selected = json.loads((base / "full/selection.json").read_text())
        for name, stage, n in [("vit", "vit", 30), ("full", "spread", 20)]:
            folder = base / name
            hist = pd.read_csv(folder / "history.csv")
            best = r.load(folder / "best.pt")
            if (
                hist.epoch.tolist() != list(range(1, n + 1))
                or best["epoch"] != int(hist.loc[hist.macro_iou.idxmax(), "epoch"])
                or {k: v for k, v in best.items() if k != "model"} != selected[stage]
            ):
                raise ValueError(f"Inconsistent reference checkpoint {folder}")
            record[name] = data.sha(folder / "best.pt")
        print("Reusing completed reference ViT and full model", src, flush=True)
    else:
        print(
            "Fresh reference training, 30 ViT epochs then 20 epochs per arm", flush=True
        )
    data.freeze(path, record)
    return src


def run(args, det, sp, device):
    t, cache = args.ts, args.cache
    here = Path(__file__).parent
    identity = dict(
        seed=args.seed,
        cache=data.sha(cache / "metadata.json"),
        stats=data.sha(cache / "stats.npy"),
        code={n: data.sha(here / n) for n in CORE},
    )
    data.freeze(
        args.out / "motion_settings.json",
        dict(
            **identity,
            ts=t,
            velocity=data.sha(Path(__file__)),
            variants=data.sha(here / "variants.py"),
        ),
    )
    src = select_source(args, identity)
    dest = args.out / f"ts{t}"
    dest.mkdir(exist_ok=True)
    stats = np.load(cache / "stats.npy")
    det = det[det.ts == t]
    sp = sp[sp.ts == t]
    if src:
        source = src / f"ts{t}"
    else:
        source = dest
        torch.manual_seed(r.SEED)
        ref.fit_vit(
            r.FireViT(t),
            *[data.Samples(det[det.role == k], cache, stats) for k in ("train", "val")],
            dest / "vit",
            device,
        )
    weights = r.load(source / "vit/best.pt")["model"]
    choices = {}
    paths = {}
    datasets = {}
    audit = pd.read_csv(cache / "label_audit.csv", dtype={"event": str})
    validation = {}
    for arm, cls in zip(ARMS, (data.Samples, MotionSamples)):
        out = dest / arm
        out.mkdir(exist_ok=True)
        train, val, test = [
            cls(sp[sp.role == k], cache, stats, True)
            for k in ("train", "val", "test_ba")
        ]
        datasets[arm] = test
        net = model(t, arm, weights)
        if src and arm == "full":
            folder = source / "full"
            best = r.load(folder / "best.pt")
            net.load_state_dict(best.pop("model"))
            net.to(device)
            choice = best
        else:
            folder = out
            choice = r.fit(net, train, val, device, "spread", out, 20)
        choices[arm] = choice
        paths[arm] = folder / "best.pt"
        vf = r.evaluate(net, val, device, "spread", choice["threshold"]).rename(
            columns={"date": "target_date"}
        )
        columns = [
            "event",
            "target_date",
            "target_index",
            "calendar_consecutive",
            "lead_days",
            "nan_zero_positives",
        ]
        info = sp[sp.role == "val"][columns].merge(
            audit[["event", "target_index", "any_finite"]],
            on=["event", "target_index"],
            how="left",
            validate="one_to_one",
        )
        f = info.merge(vf, on=["event", "target_date"], validate="one_to_one")
        if (
            len(f) != len(val)
            or not (f.tp + f.fn == f.nan_zero_positives).all()
            or f.any_finite.isna().any()
        ):
            raise ValueError("Incomplete validation")
        validation[arm] = f.assign(mode="validation_cut")
        del net
    data.freeze(
        dest / "selection.json",
        dict(
            choices=choices,
            preferred=max(choices, key=lambda k: choices[k]["macro_iou"]),
        ),
    )
    compare(validation, dest, "val")
    frames = {}
    for arm in ARMS:
        out = dest / arm
        net = model(t, arm, weights)
        net.load_state_dict(r.load(paths[arm])["model"])
        net.to(device)
        rows = []
        ref.test_detection(net.vit, "joint", det, cache, stats, device, out, rows)
        ref.test_spread(
            net, datasets[arm], device, choices[arm]["threshold"], out, rows
        )
        pd.DataFrame(rows).assign(arm=arm, ts=t).to_csv(
            out / "test_summary.csv", index=False
        )
        frames[arm] = pd.read_csv(out / "spread_frames.csv", dtype={"event": str})
        del net
    compare(frames, dest, "test")
    print("Completed", dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "assets", "out", "cache"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--ts", type=int, choices=data.LENGTHS, default=4)
    p.add_argument("--seed", type=int, default=4211)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--source", type=Path)
    g.add_argument("--fresh", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    r.SEED = args.seed
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    det, sp = data.manifests(data.setup(args.raw, args.assets))
    data.inventory(args.out, args.assets, det, sp)
    if args.audit:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a GPU allocation")
    data.prepare(args.cache, args.raw, args.assets)
    run(args, det, sp, "cuda")


if __name__ == "__main__":
    main()
