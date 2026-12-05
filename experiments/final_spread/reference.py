"""Fit the joint architecture under the original observation-index splits."""

import argparse
import fcntl
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import torch
import ref_data as data
import run as r
import inputs as d

ARMS = (
    "full",
    "no_boundary_gate",
    "no_spatial_gate",
    "no_features",
    "no_probabilities",
)


def joint(vit, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(r.SEED)
    net = r.SpreadUNet(
        vit,
        temporal_mode="mean",
        fusion="sum" if arm == "no_spatial_gate" else "spatial_gate",
    )
    net.encoder.disable_gate = arm == "no_boundary_gate"
    net.disable_features = arm == "no_features"
    net.disable_prob = arm == "no_probabilities"
    net.experiment_arm = arm
    return net


@torch.inference_mode()
def detection(net, ds, device, tasks):
    net.eval()
    rows = []
    for x in r.loader(ds):
        e = x["event"][0]
        p = (
            net(x["v"].to(device), x["valid"].to(device), all_slots=True)[0][0]
            .sigmoid()
            .cpu()
            .numpy()
        )
        for j, name in enumerate(("AF", "BA")):
            if name not in tasks:
                continue
            for slot, k in enumerate(x["indices"][0].tolist()):
                y = x["y"][0, j, slot].numpy()
                ok = x["known"][0, j, slot].numpy()
                rows.append(
                    dict(
                        task=name,
                        event=e,
                        window=int(x["window"][0]),
                        slot=slot,
                        date=str(d.dates[e][k]),
                        known=int(ok.sum()),
                        **r.counts(p[j, slot], y, ok, 0.5),
                    )
                )
    f = pd.DataFrame(rows)
    if (
        len(f) != len(ds) * ds.ts * len(tasks)
        or f.duplicated(["task", "event", "window", "slot"]).any()
    ):
        raise ValueError("Dropped or duplicate detection slots")
    return f


def fit_vit(net, train, val, folder, device, epochs=30):
    folder.mkdir(parents=True, exist_ok=True)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    history = []
    if (folder / "last.pt").exists():
        ck = r.load(folder / "last.pt")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
    for ep in range(len(history) + 1, epochs + 1):
        net.train()
        total = 0.0
        for batch in r.loader(train, ep):
            x = r.move(batch, device)
            opt.zero_grad(set_to_none=True)
            logits = net(x["v"], x["valid"], all_slots=True)[0]
            loss = r.detection_loss(logits, x)
            if not torch.isfinite(loss):
                raise ValueError("Invalid ViT loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item()
        scored = detection(net, val, device, ["AF", "BA"])
        macro = (
            scored[scored.known > 0]
            .groupby(["task", "event"])
            .iou.mean()
            .groupby("task")
            .mean()
        )
        if len(macro) != 2:
            raise ValueError("Missing validation task")
        row = dict(
            epoch=ep,
            loss=total / len(train),
            macro_iou=float(macro.mean()),
            af=float(macro.AF),
            ba=float(macro.BA),
        )
        if row["macro_iou"] > max([h["macro_iou"] for h in history], default=-1):
            r.save(dict(model=net.state_dict(), **row), folder / "best.pt")
        history.append(row)
        r.save(
            dict(model=net.state_dict(), optimizer=opt.state_dict(), history=history),
            folder / "last.pt",
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print("TS", train.ts, "vit", row, flush=True)
    best = r.load(folder / "best.pt")
    net.load_state_dict(best.pop("model"))
    return best


def add(rows, stage, task, cohort, f, threshold=0.5):
    if f.empty:
        raise ValueError(f"Empty {task} {cohort}")
    rows.append(
        dict(
            stage=stage, task=task, cohort=cohort, threshold=threshold, **r.summarize(f)
        )
    )


def test_detection(net, stage, det, cache, stats, device, out, summary):
    frames = []
    for role, task in [("test_af", "AF"), ("test_ba", "BA")]:
        ds = data.Samples(det[det.role == role], cache, stats)
        f = detection(net, ds, device, [task])
        expected = {2: (170, 864, 164), 4: (204, 892, 173), 6: (204, 918, 180)}[ds.ts]
        if (len(f), f.event.nunique(), int((f.known == 0).sum())) != (
            (expected[0], 17, 0) if task == "AF" else (expected[1], 24, expected[2])
        ):
            raise ValueError(f"{task} reference coverage changed")
        frames.append(f)
        add(summary, stage, task, "source_slots", f)
        add(summary, stage, task, "valid_slots", f[f.known > 0])
        if task == "AF":
            aliases = set(pd.read_csv(out.parent.parent / "af_overlap.csv").test_event)
            add(
                summary, stage, task, "without_known_overlap", f[~f.event.isin(aliases)]
            )
    pd.concat(frames).to_csv(out / f"{stage}_slots.csv", index=False)


@torch.inference_mode()
def test_spread(net, ds, device, cut, out, summary):
    net.eval()
    rows = []
    for batch in r.loader(ds):
        x = r.move(batch, device)
        p = r.infer(net, x, "spread")[1][0].sigmoid().cpu().numpy()
        y = batch["new"][0].numpy()
        ok = batch["eligible"][0].numpy()
        for mode, thr in [("fixed", 0.5), ("validation_cut", cut)]:
            rows.append(
                dict(
                    event=batch["event"][0],
                    target_date=batch["date"][0],
                    mode=mode,
                    **r.counts(p, y, ok, thr),
                )
            )
    ref = pd.DataFrame(ds.rows).drop(columns="indices")
    audit = pd.read_csv(ds.cache / "label_audit.csv", dtype={"event": str})
    ref = ref.merge(
        audit, on=["event", "target_index"], validate="one_to_one", how="left"
    )
    if not ref.target_date.eq(ref.date).all():
        raise ValueError("Date mismatch")
    result = []
    for mode, thr in [("fixed", 0.5), ("validation_cut", cut)]:
        sub = pd.DataFrame([q for q in rows if q["mode"] == mode])
        f = ref.merge(sub, on=["event", "target_date"], validate="one_to_one")
        if (
            len(f) != len(ds)
            or not (f.tp + f.fn == f.nan_zero_positives).all()
            or f.event.nunique() != 24
        ):
            raise ValueError("Missing test window or invalid label")
        result.append(f)
        for key, g in [
            ("source_order", f),
            ("calendar", f[f.calendar_consecutive]),
            ("lead_1day", f[f.lead_days == 1]),
        ]:
            add(summary, mode, "Spread", key, g, thr)
            add(summary, mode, "Spread", key + "_growth", g[g.tp + g.fn > 0], thr)
    pd.concat(result).to_csv(out / "spread_frames.csv", index=False)


def one(args, t, det, sp, cache, device):
    root = args.out / f"ts{t}"
    root.mkdir(exist_ok=True)
    det = det[det.ts == t]
    sp = sp[sp.ts == t]
    stats = np.load(cache / "stats.npy")
    tr, va = [data.Samples(det[det.role == k], cache, stats) for k in ("train", "val")]
    train, val, test = [
        data.Samples(sp[sp.role == k], cache, stats, True)
        for k in ("train", "val", "test_ba")
    ]
    torch.manual_seed(r.SEED)
    vit = r.FireViT(t)
    best = fit_vit(vit, tr, va, root / "vit", device)
    checkpoints = []
    for arm in args.arms:
        out = root / arm
        vit = r.FireViT(t)
        vit.load_state_dict(r.load(root / "vit/best.pt")["model"])
        net = joint(vit, arm)
        choice = r.fit(net, train, val, device, "spread", out, 20)
        data.freeze(out / "selection.json", dict(vit=best, spread=choice))
        checkpoints.append((arm, choice))
        del net
    # Neither task uses test data for selection.
    vit = r.FireViT(t)
    vit.load_state_dict(r.load(root / "vit/best.pt")["model"])
    pre = []
    test_detection(
        vit.to(device), "pretrain", det, cache, stats, device, root / "vit", pre
    )
    summaries = []
    for arm, choice in checkpoints:
        out = root / arm
        net = joint(r.FireViT(t), arm)
        net.load_state_dict(r.load(out / "best.pt")["model"])
        net.to(device)
        rows = pre.copy()
        test_detection(net.vit, "joint", det, cache, stats, device, out, rows)
        test_spread(net, test, device, choice["threshold"], out, rows)
        f = pd.DataFrame(rows).assign(ts=t, arm=arm, seed=r.SEED)
        f.to_csv(out / "test_summary.csv", index=False)
        print(f.to_string(index=False), flush=True)
        summaries.append(f)
        del net
    return pd.concat(summaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["assets", "raw", "out", "cache"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--ts", type=int, nargs="+", choices=data.LENGTHS, default=list(data.LENGTHS)
    )
    p.add_argument("--seed", type=int, default=4211)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=["full"])
    p.add_argument("--audit", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if len(set(args.ts)) != len(args.ts) or len(set(args.arms)) != len(args.arms):
        p.error("Duplicate TS or arm")
    r.SEED = args.seed
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    det, sp = data.manifests(data.setup(args.raw, args.assets))
    data.inventory(args.out, args.assets, det, sp)
    if args.audit:
        return
    data.prepare(args.cache, args.raw, args.assets)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run training on a GPU allocation")
    data.freeze(
        args.out / "settings.json",
        dict(
            seed=args.seed,
            ts=args.ts,
            arms=args.arms,
            cache=data.sha(args.cache / "metadata.json"),
            stats=data.sha(args.cache / "stats.npy"),
            code={x.name: data.sha(x) for x in Path(__file__).parent.glob("*.py")},
        ),
    )
    results = []
    for t in args.ts:
        results.append(one(args, t, det, sp, args.cache, "cuda"))
        pd.concat(results).to_csv(args.out / "results.csv", index=False)
    print("Completed", args.out, flush=True)


if __name__ == "__main__":
    main()
