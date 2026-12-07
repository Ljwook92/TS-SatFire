"""Two independent TS6 queues. Existing runs and the TS10 cache are read-only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import random
import subprocess
import sys

import d19_clean as g
from d19_clean import check, np, pd
import direct_mean as direct
import wang_ts6 as wang
import backbone_gate as swin
import projected19 as prior
import torch

HERE = Path(__file__).resolve()
ROOT = g.ROOT / "firevibe-ts6-seeds-v1"
SEEDS = range(4211, 4216)
EPOCHS = 20
PAIR = {"firevibe": "boundary_b3", "no_boundary": "no_gates"}
GROUP = {"h100": (*PAIR, *direct.ARMS), "l40s": (*wang.ARMS, "swin")}
ALL = GROUP["h100"] + GROUP["l40s"]
WANG = g.ROOT / "wang-wang5-fixed05-v1/ts6"
D19 = g.ROOT / "reference-d19-native8-fixed05-v1/ts6"
OLD = {
    **{a: D19 / b / "no_d" for a, b in PAIR.items()},
    **{a: g.ROOT / "direct-b3-loss-mean-fixed05-v1/ts6" / a for a in direct.ARMS},
    **{a: WANG / a for a in wang.ARMS},
    "swin": g.ROOT / "transfer-swin-b3-fixed05-v1/ts6/baseline",
}
EXPECTED = {
    "firevibe": (16, 18610, 32479, 25316),
    "no_boundary": (8, 22447, 58882, 21479),
    "direct27": (13, 16479, 24605, 27447),
    "direct31": (14, 21455, 55258, 22471),
    "convlstm": (18, 13732, 22488, 30194),
    "patchwise": (18, 13201, 22479, 30725),
    "swin": (11, 7871, 16085, 36055),
}
LEGACY = swin.LEGACY / "spatial_models/swinunetr"
SOURCES = [
    HERE,
    *[Path(x.__file__) for x in (g, prior, direct, direct.original, wang, swin)],
]
VERSION = hashlib.sha256("".join(g.sha(p) for p in SOURCES).encode()).hexdigest()


def setup():
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    prior.audit(w, 6)
    test = w[w.role == "test_ba"]
    check(
        (
            test.event.nunique(),
            len(test),
            test.nan_zero_positives.sum(),
            (test.nan_zero_positives > 0).sum(),
        )
        == (24, 710, 43926, 534),
        "Test split",
    )
    check(
        [x.split()[-1] for x in ref.d.B_NAMES]
        == ["distance_km", "recent_distance_km", "new_record"],
        "B3 order",
    )
    check(
        ref.d.RAW[8:13]
        == ["NDVI", "EVI2", "Precipitation", "Wind speed", "Wind direction"],
        "Wang input order",
    )
    cfg.update(
        launcher=VERSION,
        ts=6,
        epochs=EPOCHS,
        threshold=0.5,
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
        detection=g.sha(g.SRC[6] / "detection_windows.csv"),
        torch=str(torch.__version__),
    )
    return ref, cfg, w


def seed_all(ref, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ref.r.SEED = wang.SEED = swin.SEED = seed
    g.OUT = ROOT / str(seed)


def swinhash():
    files = {p.name: g.sha(p) for p in LEGACY.glob("*.py")}
    check("swinunetr.py" in files, "Missing legacy Swin code")
    return files


def stats():
    st = g.read(WANG / "stats.json")
    check(st["fuel_max"] > 0 and min(st["wind_sd"]) > 0, "Bad normalization")
    return st


def verify_run(p, w):
    sel = g.read(p / "selection.json")
    h = g.frame(p / "history.csv")
    check(
        h.epoch.tolist() == list(range(1, EPOCHS + 1))
        and h.threshold.eq(0.5).all()
        and np.isfinite(h.macro_iou).all()
        and sel["threshold"] == 0.5
        and sel["epoch"] == int(h.loc[h.macro_iou.idxmax(), "epoch"])
        and abs(sel["macro_iou"] - h.macro_iou.max()) < 1e-8,
        "Bad history or selection",
    )
    f = g.validate(g.frame(p / "test.csv"), w[w.role == "test_ba"])
    return sel, f


def reuse(a, cfg, w):
    p = OLD[a]
    s = g.read(p / "settings.json")
    check(
        all(
            s[k] == cfg[k]
            for k in ("cache", "stats", "code", "ts", "epochs", "threshold")
        )
        and s["seed"] == 4211
        and s.get("torch", cfg["torch"]) == cfg["torch"],
        "Reference settings",
    )
    if a in PAIR:
        check(
            s["architecture"] == PAIR[a]
            and s["variant"] == "no_d"
            and s["temporal"] == "mean"
            and s["channels"] == 19
            and s["vit_predictors"] == 8
            and s["boundary_loss"]
            and s["eligible_mask"]
            and s["history"] == (3 if a == "firevibe" else 0)
            and s["vit8_sha256"] == g.sha(D19 / "vit8/best.pt")
            and s["launcher"] == g.sha(Path(g.__file__)),
            "ViT reference",
        )
        check(
            cfg["windows"] in s["files"].values()
            and s["vit8_pretraining"]["detection"] == cfg["detection"],
            "Training split",
        )
    else:
        engine = direct if a in direct.ARMS else wang if a in wang.ARMS else swin
        check(
            s["script"] == g.sha(Path(engine.__file__))
            and s["engine"] == g.sha(Path(g.__file__))
            and s["windows"] == cfg["windows"],
            "Archived engine or windows",
        )
        if a in direct.ARMS:
            check(
                s["arm"] == a
                and s["temporal"] == "mean"
                and s["channels"] == int(a[-2:])
                and s["boundary_loss"]
                and s["history"] == 3
                and s["direct_source"] == g.sha(Path(direct.original.__file__)),
                "Direct settings",
            )
        elif a in wang.ARMS:
            check(
                s["arm"] == a
                and s["inputs"] == "wang5"
                and s["normalization"] == stats(),
                "Wang settings",
            )
        else:
            check(
                s["backbone"] == "swin"
                and s["arm"] == "baseline"
                and s["swin"] == swinhash(),
                "Swin settings",
            )
    sel, f = verify_run(p, w)
    check(
        (sel["epoch"], int(f.tp.sum()), int(f.fp.sum()), int(f.fn.sum()))
        == EXPECTED[a],
        "Mismatch with original TS6 counts",
    )
    check(
        (p / "last.pt").stat().st_size > 0 and (p / "best.pt").stat().st_size > 0,
        "Missing weights",
    )


def old_ready(a, cfg, w):
    try:
        for b in PAIR if a in PAIR else [a]:
            reuse(b, cfg, w)
        return True
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as e:
        print("4211 fallback to new training", a, str(e), flush=True)
        return False


def spec(a):
    return g.GRID[
        PAIR[a] if a in PAIR else "boundary_b3" if a in direct.ARMS else "no_gates"
    ]


def model_data(ref, w, a):
    if a in wang.ARMS:
        return wang.build(a, "wang5"), wang.datasets(ref, w, "wang5", stats())
    sets = g.datasets(ref, w, g.CACHE, spec(a), "no_d", None)
    if a in PAIR:
        model = g.build(ref, spec(a), g.vit8(6).state_dict(), "no_d")
    elif a in direct.ARMS:
        model = direct.DirectMean(ref.r, a)
    else:
        model = swin.build("swin", 6, "baseline")
    return model, sets


def fit(ref, w, a, p, opt, device):
    if a in PAIR:
        state = ref.r.load(g.vit_dir() / "best.pt")["model"]
        g.fit(ref, w, state, spec(a), "no_d", p, device, opt, None, EPOCHS)
    elif a in direct.ARMS:
        direct.fit(ref, w, a, p, opt.workers, device, EPOCHS)
    elif a in wang.ARMS:
        wang.fit(ref, w, a, "wang5", stats(), p, opt.workers, device, EPOCHS)
    else:
        swin.fit(ref, w, "swin", 6, "baseline", p, opt.workers, device, EPOCHS)


def audit(ref, w, a, seed, src, p, workers, device):
    sel, best = verify_run(src, w)
    model, sets = model_data(ref, w, a)
    model.to(device)
    rows = []
    with g.parallel_io(ref, sets, device, workers, 1):
        for tag in ("best", "last"):
            ck = ref.r.load(src / (tag + ".pt"))
            epoch = sel["epoch"] if tag == "best" else EPOCHS
            record = ck.get("row", ck) if tag == "best" else ck["history"][-1]
            check(
                record["epoch"] == epoch and record["threshold"] == 0.5,
                "Checkpoint epoch",
            )
            if tag == "last":
                check(len(ck["history"]) == EPOCHS, "Incomplete training")
                if a in PAIR:
                    check(
                        ck["mode"] == spec(a)[1]
                        and ck["temporal"] == "mean"
                        and ck["ts"] == 6,
                        "Wrong ViT",
                    )
                else:
                    ident = (
                        ("swin", 6, "baseline")
                        if a == "swin"
                        else (a, "wang5" if a in wang.ARMS else "mean_b3_loss", 6)
                    )
                    check(ck["id"] == ident, "Wrong checkpoint")
            model.load_state_dict(ck["model"], strict=True)
            del ck
            for split, data in zip(("val", "test_ba"), sets[1:]):
                if tag == "best" and split == "test_ba":
                    f = best
                else:
                    f = ref.r.evaluate(model, data, device, "spread", 0.5).rename(
                        columns={"date": "target_date"}
                    )
                    f = g.validate(f, w[w.role == split])
                g.atomic(f, p / f"{tag}_{split}.csv")
                for cohort, z in (("all", f), ("growth", f[f.tp + f.fn > 0])):
                    row = dict(
                        seed=seed,
                        arm=a,
                        checkpoint=tag,
                        epoch=epoch,
                        split=split,
                        cohort=cohort,
                        threshold=0.5,
                        reused=src != p,
                        **prior.metrics(z),
                    )
                    row["empty_prediction"] = row["tp"] + row["fp"] == 0
                    rows.append(row)
                    print("Metric", row, flush=True)
            del record
    g.atomic(pd.DataFrame(rows), p / "metrics.csv")


def run_arm(ref, cfg, w, a, seed, opt, device="cuda"):
    p = ROOT / str(seed) / a
    p.mkdir(exist_ok=True, parents=True)
    seed_all(ref, seed)
    meta = dict(
        cfg,
        seed=seed,
        model=a,
        boundary_loss=a != "swin",
        history=spec(a)[2],
        eligible=True,
    )
    if a == "swin":
        meta["swin"] = swinhash()
    if a in wang.ARMS:
        meta["normalization"] = stats()
    if (p / "settings.json").exists():
        use = g.read(p / "settings.json")["reused"]
    elif a == "no_boundary" and (p.parent / "firevibe/settings.json").exists():
        use = g.read(p.parent / "firevibe/settings.json")["reused"]
    else:
        use = seed == 4211 and old_ready(a, cfg, w)
    if use:
        reuse(a, cfg, w)
    src = OLD[a] if use else p
    meta.update(reused=use)
    if use:
        meta["original"] = {
            f: g.sha(src / f)
            for f in (
                "settings.json",
                "selection.json",
                "test.csv",
                "last.pt",
                "best.pt",
            )
        }
    if a in PAIR and not use:
        g.pretrain8(
            ref, dict(cfg, seed=seed), g.detection_rows(ref, w), device, opt.workers
        )
        meta["vit_sha"] = g.sha(g.vit_dir() / "best.pt")
    ref.data.freeze(p / "settings.json", meta)
    if (p / "metrics.csv").exists():
        print("Already complete", p, flush=True)
        return
    if not use and not all((p / f).exists() for f in ("test.csv", "selection.json")):
        fit(ref, w, a, p, opt, device)
    print("Evaluating best and last", a, seed, src, flush=True)
    audit(ref, w, a, seed, src, p, opt.workers, device)
    print("Done", seed, a, flush=True)


def report():
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = []
        missing = []
        for seed in SEEDS:
            for a in ALL:
                p = ROOT / str(seed) / a
                if not (p / "metrics.csv").exists():
                    missing.append(dict(seed=seed, arm=a))
                    continue
                frame = g.frame(p / "metrics.csv")
                check(
                    g.read(p / "settings.json")["launcher"] == VERSION
                    and len(frame) == 8
                    and frame.arm.eq(a).all()
                    and frame.seed.eq(seed).all()
                    and not frame.duplicated(["checkpoint", "split", "cohort"]).any(),
                    "Wrong result " + str(p),
                )
                results.append(frame)
        print(
            "Complete", len(results), "/", len(ALL) * len(SEEDS), "in", ROOT, flush=True
        )
        g.atomic(pd.DataFrame(missing, columns=["seed", "arm"]), ROOT / "pending.csv")
        if not results:
            return
        f = pd.concat(results, ignore_index=True)
        g.atomic(f, ROOT / "all_metrics.csv")
        keys = ["checkpoint", "cohort"]
        scores = ["macro_iou", "macro_f1", "pooled_iou", "pooled_f1"]
        test = f[f.split == "test_ba"]

        def aggregate(x, name):
            out = x.groupby(keys + ["arm"])[scores].agg(["mean", "std"])
            out.columns = ["_".join(q) for q in out.columns]
            out.insert(0, "n_seeds", x.groupby(keys + ["arm"]).seed.nunique())
            out.insert(1, "complete", out.n_seeds == len(SEEDS))
            out = out.reset_index()
            g.atomic(out, ROOT / name)
            return out

        summary = aggregate(test, "summary.csv")
        paired = test[test.arm != "firevibe"].merge(
            test[test.arm == "firevibe"][keys + ["seed"] + scores],
            on=keys + ["seed"],
            suffixes=("", "_ours"),
            validate="many_to_one",
        )
        for col in scores:
            paired[col] = 100 * (paired[col + "_ours"] - paired[col])
        aggregate(paired, "paired_delta_pp.csv")
        print(
            summary.query("checkpoint=='best'")[
                [
                    "arm",
                    "cohort",
                    "n_seeds",
                    "macro_iou_mean",
                    "macro_iou_std",
                    "macro_f1_mean",
                ]
            ].to_string(index=False)
        )
        zero = test[(test.cohort == "all") & test.empty_prediction]
        if len(zero):
            print(
                "All-background predictions",
                zero[["arm", "seed", "checkpoint"]].to_dict("records"),
            )


def plan(group):
    # A shared seed's two ViT arms execute serially in one subprocess.
    lanes = ("pair", "direct27", "direct31") if group == "h100" else GROUP[group]
    return (
        [(s, a) for s in SEEDS for a in lanes]
        if group == "l40s"
        else [(s, a) for a in lanes for s in SEEDS]
    )


def members(a):
    return tuple(PAIR) if a == "pair" else (a,)


def launch(item, opt):
    seed, a = item
    name = f"{seed}-{a}"
    log = ROOT / (name + ".log")
    if all((ROOT / str(seed) / arm / "metrics.csv").exists() for arm in members(a)):
        print("Skip", name, flush=True)
        return 0
    cmd = [
        sys.executable,
        "-u",
        str(HERE),
        opt.group,
        "--worker",
        str(seed),
        a,
        "--workers",
        str(opt.workers),
    ]
    print("Starting", name, log, flush=True)
    with log.open("a") as stream:
        rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
    print("Finished" if rc == 0 else "FAILED", name, "log", log, flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=[*GROUP, "report"])
    ap.add_argument("--jobs", type=int, choices=[1, 2], default=2)
    ap.add_argument("--workers", type=int, choices=[0, 1, 2, 3, 4], default=2)
    opt = ap.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.group == "report":
        return report()
    ref, cfg, w = setup()
    print(
        "TS6 1519/200/710 | 24 fires | 43926 positive pixels | threshold 0.5",
        flush=True,
    )
    if args.worker:
        seed, a = args.worker
        seed = int(seed)
        check((seed, a) in plan(args.group), "Invalid worker")
        folder = ROOT / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / (a + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for arm in members(a):
                run_arm(ref, cfg, w, arm, seed, args)
        return
    if args.group == "h100":
        g.detection_rows(ref, w)
    else:
        stats()
        swinhash()
        from spatial_models.swinunetr.swinunetr import SwinUNETR

        check(SwinUNETR is not None, "Swin unavailable")
    for a in GROUP[args.group]:
        ok = old_ready(a, cfg, w)
        print(
            a,
            "4211",
            "reuse + last evaluation" if ok else "retrain in separate folder",
            flush=True,
        )
    if args.check:
        for a in GROUP[args.group]:
            initial = []
            for seed in (4212, 4213):
                seed_all(ref, seed)
                model, sets = model_data(ref, w, a)
                initial.append(
                    next(
                        p
                        for p in model.parameters()
                        if p.ndim >= 2
                        and p.detach().flatten()[:100].abs().sum().item() > 0
                    )
                    .detach()
                    .flatten()[:100]
                    .clone()
                )
                del model
            check(not torch.equal(*initial), "Seed did not change initialization: " + a)
            print("PASS", a, "seed-dependent initialization", flush=True)
        print("Check passed | CUDA", torch.cuda.is_available())
        return
    check(torch.cuda.is_available(), "GPU allocation required")
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / (args.group + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(
            ROOT / (args.group + ".json"),
            dict(cfg, group=args.group, seeds=list(SEEDS)),
        )
        print(
            torch.cuda.get_device_name(0),
            "jobs",
            args.jobs,
            "workers per job",
            args.workers,
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            codes = list(pool.map(lambda i: launch(i, args), plan(args.group)))
        report()
        check(
            not any(codes),
            "One or more workers failed. Inspect FAILED logs and rerun the same queue.",
        )
        print("Queue complete", args.group)


if __name__ == "__main__":
    main()
