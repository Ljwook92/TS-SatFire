"""Compare raw directions and V3 components on a single shared CUDA GPU."""

import os
import sys
import subprocess
import time
import resource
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
    boundary_loss,
    segmentation_loss,
    detection_loss,
)

ARMS = ("scalar", "vectors")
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
    mode = getattr(model, "mode", "vit")
    model.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(
        f"TS{train.ts} {mode} trainable parameters",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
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
        if (
            ck["ts"] != train.ts
            or ck["stage"] != stage
            or ck["mode"] != mode
            or ck["temporal"] != getattr(model, "temporal_mode", None)
        ):
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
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
        row = dict(
            epoch=epoch,
            loss=loss,
            macro_iou=score,
            threshold=cut,
            seconds=round(time.monotonic() - start, 2),
        )
        if device == "cuda":
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        if score > max([q["macro_iou"] for q in history], default=-1):
            save(
                dict(
                    model=model.state_dict(),
                    ts=train.ts,
                    stage=stage,
                    mode=mode,
                    temporal=getattr(model, "temporal_mode", None),
                    **row,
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
                temporal=getattr(model, "temporal_mode", None),
                history=history,
            ),
            last,
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(f"TS{train.ts} {mode}", row, flush=True)
    best = load(folder / "best.pt")
    if (best["ts"], best["stage"], best["mode"]) != (train.ts, stage, mode):
        raise ValueError("Best checkpoint mismatch")
    if best["temporal"] != getattr(model, "temporal_mode", None):
        raise ValueError("Temporal aggregation mismatch")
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


def report(frames, common, out, split="test"):
    tables = []
    for (ts, task), group in frames.groupby(["ts", "task"]):
        if set(group["mode"]) != set(ARMS):
            raise ValueError(f"Missing method for TS{ts} {task}")
        reference = None
        for mode in ARMS:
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
    summary.to_csv(out / f"{split}_summary.csv", index=False)
    compare = summary[summary.task == "spread"].copy()
    keys = ["ts", "scope", "cohort"]
    metrics = ["macro_iou", "macro_f1", "fp", "fn"]
    baseline = compare[compare["mode"] == "scalar"][keys + metrics]
    compare = compare.merge(
        baseline, on=keys, suffixes=("", "_baseline"), validate="many_to_one"
    )
    for metric in metrics:
        delta = compare[metric] - compare.pop(metric + "_baseline")
        if metric.startswith("macro"):
            compare["delta_" + metric + "_pp"] = 100 * delta
        else:
            compare["delta_" + metric] = delta
    filename = "comparison.csv" if split == "test" else "validation_comparison.csv"
    compare.to_csv(out / filename, index=False)
    print(split, "differences relative to scalar")
    print(compare.to_string(index=False))
    return summary


def splits(w, ts, tiny):
    if not tiny:
        return w[w.ts == ts]
    examples = []
    for role in ("train", "val", "test_ba"):
        r = w[(w.ts == 6) & (w.role == role) & (w.nan_zero_positives > 0)].iloc[0]
        examples.append(
            w[(w.ts == ts) & (w.event == r.event) & (w.target_index == r.target_index)]
        )
    return pd.concat(examples)


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def data(rows, cache, folder, arm, ts):
    stats = np.load(folder / arm / "stats.npy")
    vec = folder.parent / "vectors" if arm == "vectors" else None
    return d.Samples(rows, cache, stats, ts, vectors=vec)


def trained_model(folder, ts, mode):
    ck = load(folder / "vit/best.pt")
    if (ck["ts"], ck["stage"], ck["mode"]) != (ts, "vit", "vit"):
        raise ValueError("Wrong pretrained ViT")
    vit = FireViT(ts)
    vit.load_state_dict(ck["model"])
    torch.manual_seed(SEED)
    return SpreadUNet(vit, mode)


def worker(out, mode):
    cfg = json.loads((out / "config.json").read_text())
    ts = cfg["ts"]
    folder = out / f"ts{ts}"
    cache = Path(cfg["cache"])
    rows = pd.read_csv(out / "windows.csv", dtype={"event": str})
    tr, va = [
        data(rows[rows.role == role], cache, folder, mode, ts)
        for role in ("train", "val")
    ]
    device = cfg["device"]
    model = trained_model(folder, ts, mode)
    choice = fit(model, tr, va, device, "spread", folder / mode, cfg["epochs"])
    scores = evaluate(model, va, device, "spread", choice["threshold"])
    if not np.isclose(summarize(scores)["macro_iou"], choice["macro_iou"], atol=1e-5):
        raise ValueError("Validation replay differs from the selected score")
    scores.to_csv(folder / mode / "validation.csv", index=False)
    atomic_json(folder / mode / "choice.json", choice)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        mode,
        "peak host RSS GiB",
        round(rss / (2**30 if sys.platform == "darwin" else 2**20), 3),
        flush=True,
    )


def launch(out, sequential):
    groups = [[m] for m in ARMS] if sequential else [ARMS]
    for group in groups:
        jobs = {}
        try:
            for m in group:
                print("Starting", m, flush=True)
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    m,
                    str(out),
                ]
                jobs[m] = subprocess.Popen(
                    cmd,
                    pass_fds=(9,) if os.environ.get("DIRECTION_LOCK") == "1" else (),
                )
            status = {m: j.wait() for m, j in jobs.items()}
            if any(status.values()):
                raise SystemExit(
                    f"Workers {status}. Evaluation skipped. Resume with the same settings and --sequential if needed."
                )
        finally:
            for j in jobs.values():
                if j.poll() is None:
                    j.terminate()
            for j in jobs.values():
                j.wait()


def evaluate_pair(out, split, w, cfg):
    ts = cfg["ts"]
    cache = Path(cfg["cache"])
    folder = out / f"ts{ts}"
    validation = []
    choices = []
    for m in ARMS:
        arm = folder / m
        choice = json.loads((arm / "choice.json").read_text())
        if choice["mode"] != m or choice["ts"] != ts:
            raise ValueError("Choice mismatch")
        choices.append(choice)
        validation.append(
            pd.read_csv(arm / "validation.csv", dtype={"event": str}).assign(
                ts=ts, mode=m
            )
        )

    def keys(role):
        rows = split if cfg["tiny"] else w[w.ts == 6]
        return pd.MultiIndex.from_frame(
            rows[rows.role == role][["event", "target_date"]].rename(
                columns={"target_date": "date"}
            )
        )

    report(pd.concat(validation, ignore_index=True), keys("val"), out, "validation")
    selected = max(choices, key=lambda x: x["macro_iou"])
    atomic_json(out / "selection.json", dict(validation=choices, selected=selected))
    print("Validation-selected", selected, flush=True)
    if not cfg["tiny"]:
        from recover_test import detection_coverage, check_keys
        detection, audit = detection_coverage(d, cache, ts)
        audit.to_csv(folder / "detection_coverage.csv", index=False)
    frames = []
    for choice in choices:
        m = choice["mode"]
        model = SpreadUNet(FireViT(ts), m)
        ck = load(folder / m / "best.pt")
        if any(ck[k] != choice[k] for k in ("ts", "mode", "epoch", "threshold")):
            raise ValueError("Test checkpoint mismatch")
        model.load_state_dict(ck["model"])
        model.to(cfg["device"]).eval()
        ds = data(split[split.role == "test_ba"], cache, folder, m, ts)
        scores = evaluate(model, ds, cfg["device"], "spread", choice["threshold"])
        if not cfg["tiny"]:
            for task, eligible in detection.items():
                det = d.Samples(eligible, cache, ds.stats, ts, False)
                scores = pd.concat(
                    [scores, evaluate(model.vit, det, cfg["device"], task)],
                    ignore_index=True,
                )
            check_keys(scores, split[split.role == "test_ba"], detection)
        frames.append(scores.assign(ts=ts, mode=m))
        del model
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out / "test_frames.csv", index=False)
    report(table, keys("test_ba"), out)
    print("Results", out)


def verify_source(source, cfg):
    old = json.loads((source / "config.json").read_text())
    expected = {
        "inputs.py": "a5cf5bfd6400ab53c589ddb241b00455e6d66bd1f3ee36e9d05e65eb1713ab25",
        "network.py": "6299a8d25ef366074dfdc638332c1f04d20077586ccd6492d0dea6434f30c293",
        "run.py": "269aa0d62397606ca4738a09d5479164dfe0976b4f4b801d23529fe684481838",
    }
    if old["hashes"].get("run.py") == "7fa9738291fa4657642714e73bad2e372e3da7c8f0d9c3b3cfccfc9e4272be94":
        expected.update({"run.py": "7fa9738291fa4657642714e73bad2e372e3da7c8f0d9c3b3cfccfc9e4272be94", "recover_test.py": "eeab00e1444451c295ed1dfa670547b16170df21defbcc66d232fb8560d47742"})
    if (
        any(old["hashes"].get(k) != v for k, v in {**cfg["assets"], **expected}.items())
        or old["paths"]["raw"] != cfg["raw"]
        or not (source / "cache/complete").is_file()
    ):
        raise ValueError(
            "Expected a complete, matching V100 daily cache. Omit --source to build a fresh one."
        )
    return old


def shared_vit(out, folder, split, cfg, source, old):
    dest = folder / "vit"
    dest.mkdir(exist_ok=True)
    marker = dest / "ready.json"
    if marker.exists():
        if digest(dest / "best.pt") != json.loads(marker.read_text())["sha256"]:
            raise ValueError("Shared ViT changed")
        return
    ts = cfg["ts"]
    prior = source / f"ts{ts}" if source else None
    if (
        prior
        and (prior / "vit/last.pt").is_file()
        and not (dest / "last.pt").exists()
        and old["vit_epochs"] == cfg["vit_epochs"]
        and old["seed"] == SEED
        and old["batch"] == 1
    ):
        last = load(prior / "vit/last.pt")
        if (
            len(last["history"]) == cfg["vit_epochs"]
            and last["ts"] == ts
            and last["mode"] == "vit"
            and np.array_equal(
                np.load(prior / "stats.npy"), np.load(folder / "scalar/stats.npy")
            )
        ):
            best = load(prior / "vit/best.pt")
            record = max(last["history"], key=lambda x: x["macro_iou"])
            if (
                best["epoch"] != record["epoch"]
                or best["macro_iou"] != record["macro_iou"]
                or best["ts"] != ts
                or best["mode"] != "vit"
            ):
                raise ValueError("Inconsistent shared ViT checkpoint")
            save(best, dest / "best.pt")
            atomic_json(
                marker, dict(source=str(prior), sha256=digest(dest / "best.pt"))
            )
            print("Reused completed validation-selected ViT", prior, flush=True)
            return
    torch.manual_seed(SEED)
    tr, va = [
        data(split[split.role == role], Path(cfg["cache"]), folder, "scalar", ts)
        for role in ("train", "val")
    ]
    fit(FireViT(ts), tr, va, cfg["device"], "vit", dest, cfg["vit_epochs"])
    atomic_json(
        marker, dict(source="trained once here", sha256=digest(dest / "best.pt"))
    )


def main():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    if sys.argv[1:2] == ["--worker"]:
        mode = sys.argv[2]
        if mode not in ARMS:
            raise ValueError(mode)
        worker(Path(sys.argv[3]), mode)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "clean", "assets", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        help="Read the existing completed daily cache from a compatible fusion run",
    )
    parser.add_argument("--ts", type=int, choices=(2, 4, 6), default=4)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--cpu-check", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    out = a.out.resolve()
    ts = a.ts
    tiny = a.probe or a.cpu_check
    if a.audit and (out / "config.json").exists():
        raise ValueError("Use an independent audit directory")
    if a.probe and os.environ.get("DIRECTION_RUN"):
        raise ValueError("Use a fresh probe directory")
    w = d.setup(a.raw, a.clean, a.assets)
    split = splits(w, ts, tiny)
    print("TS", ts, "windows", split.role.value_counts().to_dict(), flush=True)
    files = [
        a.clean / "split.csv",
        a.assets / "boundary_gpu/assets/windows.csv.gz",
        a.assets / "boundary_gpu/assets/firms.csv.gz",
        a.assets / "spacetime_vit/assets/af_thresholds.json",
        a.assets / "spacetime_vit_night/official_af_hashes.csv",
    ]
    source = a.source.resolve() if a.source else None
    cache = (source or out) / "cache"
    vectors = out / "vectors"
    folder = out / f"ts{ts}"
    cfg = dict(
        experiment="directions",
        ts=ts,
        epochs=1 if tiny else 20,
        vit_epochs=1 if tiny else 30,
        seed=SEED,
        batch=1,
        device="cpu" if a.cpu_check else "cuda",
        tiny=tiny,
        temporal="mean",
        fusion="sum",
        cache=str(cache),
        raw=str(a.raw.resolve()),
        assets={p.name: digest(p) for p in files},
        code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        scalar=d.SCALAR_NAMES,
        vectors=d.VECTOR_INPUTS,
        forecast_issue_times="unverified, retrospective",
    )
    old = verify_source(source, cfg) if source else None
    if a.audit:
        print("Audit passed", cfg)
        return
    if not a.cpu_check:
        if not torch.cuda.is_available():
            raise RuntimeError("Run on an allocated CUDA node")
        print(
            "GPU",
            torch.cuda.get_device_name(),
            "parallel",
            not a.sequential,
            flush=True,
        )
    file = out / "config.json"
    if file.exists() and json.loads(file.read_text()) != cfg:
        raise ValueError("Incompatible run, source or settings")
    atomic_json(file, cfg)
    if (out / "complete.json").exists() and not a.cpu_check:
        if (
            digest(out / "comparison.csv")
            != json.loads((out / "complete.json").read_text())["comparison_sha256"]
        ):
            raise ValueError("Completed comparison changed")
        print("Already complete", out)
        return
    split.to_csv(out / "windows.csv", index=False)
    if tiny:
        print("PROBE ONLY. Single-window scores are not benchmark results.", flush=True)
    events = split.event.unique() if tiny else d.roles.index
    needed = 0
    for e in events:
        days = (
            len(d.dates[e])
            if not tiny
            else int(split[split.event == e].target_index.max()) + 1
        )
        if not source and not (cache / e / "done").exists():
            needed += days * 11 * 1024**2
        if not (vectors / e / "done").exists() and d.roles.at[e, "role"] != "test_af":
            needed += days * 6 * 256 * 256 * 4
    if shutil.disk_usage(out).free < needed:
        raise OSError(f"Allow {needed/2**30:.1f} GiB of disk space")
    for i, e in enumerate(events):
        if a.cpu_check and (out / "complete.json").exists():
            break
        limit = int(split[split.event == e].target_index.max()) + 1 if tiny else None
        if source:
            if not (cache / e / "done").is_file():
                raise ValueError(f"Missing source event {e}")
        else:
            d.build_event(e, cache, limit)
        d.build_vectors(e, vectors, limit)
        if i % 10 == 0:
            print("Prepared", i + 1, "of", len(events), flush=True)
    if not source and not tiny:
        (cache / "complete").touch()
    tr = split[split.role == "train"]
    for m in ARMS:
        arm = folder / m
        arm.mkdir(parents=True, exist_ok=True)
        stats = arm / "stats.npy"
        if not stats.exists():
            z = d.normalization(tr, cache, vectors if m == "vectors" else None)
            tmp = arm / "stats.tmp.npy"
            np.save(tmp, z)
            tmp.replace(stats)
    x, y = [data(tr.iloc[:1], cache, folder, m, ts)[0] for m in ARMS]
    for key in ("v", "valid", "y", "known", "new", "eligible", "owner"):
        np.testing.assert_array_equal(x[key], y[key])
    for j, k in enumerate(d.VECTOR_ORDER):
        if k < 24:
            np.testing.assert_array_equal(x["u"][:, k], y["u"][:, j])
    del x, y
    shared_vit(out, folder, split, cfg, source, old)
    d.image.cache_clear()
    if cfg["device"] == "cuda":
        torch.cuda.empty_cache()
    launch(out, a.sequential)
    evaluate_pair(out, split, w, cfg)
    atomic_json(
        out / "complete.json",
        dict(probe=tiny, comparison_sha256=digest(out / "comparison.csv")),
    )
    if tiny:
        print("Probe passed. Use a fresh directory for full training.")


if __name__ == "__main__":
    main()
