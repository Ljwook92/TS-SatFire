"""TS6 matched CLS and Encoder32 replications. No selection on test scores."""

import argparse, fcntl, random, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import step2, step3
from step3 import g, torch

pd = g.pd
ROOT = g.ROOT / "firevibe-ts6-cls-encoder32-seeds-v1"
ARMS = ("cls", "encoder32")
SEEDS = range(4212, 4216)
SPEC = g.GRID["boundary_b3"]
SCORES = ["macro_iou", "macro_f1", "pooled_iou", "growth_iou", "growth_f1"]
HERE = Path(__file__).resolve()


def build(ref, state, seed, arm):
    random.seed(seed)
    g.np.random.seed(seed)
    torch.manual_seed(seed)
    ref.r.SEED = seed
    if arm == "encoder32":
        return step3.build(ref, state, arm)
    net = step2.attach(g.build(ref, SPEC, state, "no_d"), "cls")
    net.experiment_arm = "cls"
    return net


def metrics(ref, df, windows, seed, arm, split, epoch):
    f = g.validate(df, windows)
    m = ref.r.summarize(f)
    h = ref.r.summarize(f[f.tp + f.fn > 0])
    expected = (
        (13, 200, 11, 141, 22255) if split == "val" else (24, 710, 21, 534, 43926)
    )
    g.check(
        (m["events"], m["windows"], h["events"], h["windows"], m["tp"] + m["fn"])
        == expected,
        "Wrong cohort",
    )
    return dict(
        seed=seed,
        arm=arm,
        split=split,
        epoch=epoch,
        **m,
        pooled_iou=m["tp"] / (m["tp"] + m["fp"] + m["fn"]),
        growth_iou=h["macro_iou"],
        growth_f1=h["macro_f1"],
    )


def pilot(ref, w):
    rows = []
    for arm, kind, run, epoch in [
        ("cls", "global", "eval-kullald2", 19),
        ("encoder32", "step3", "eval-zmz6srvr", 11),
    ]:
        val = g.ROOT / f"firevibe-ts6-{kind}-val-v1" / "4211" / arm
        test = g.ROOT / f"firevibe-ts6-{kind}-test-v1" / "4211" / run
        for split, path, folder in [
            ("val", val / "validation.csv", val),
            ("test_ba", test / (arm + ".csv"), test),
        ]:
            m = metrics(ref, g.frame(path), w[w.role == split], 4211, arm, split, epoch)
            t = pd.read_csv(folder / "comparison.csv")
            a = t[(t.arm == arm) & (t.cohort == "all")].iloc[0]
            g.check(
                a.epoch == epoch and abs(a.macro_iou - m["macro_iou"]) < 1e-7,
                "Pilot mismatch",
            )
            rows.append(m)
    return rows


def vit_path(cfg, seed):
    p = g.ROOT / "firevibe-ts6-seeds-v1" / str(seed) / "ts6" / "vit8"
    if not all(
        (p / f).is_file() for f in ["settings.json", "selection.json", "best.pt"]
    ):
        return None
    s = g.read(p / "settings.json")
    expected = g.pre_config(dict(cfg, seed=seed, launcher=s["launcher"]))
    g.check(
        s == expected
        and g.sha(p / "best.pt") == g.read(p / "selection.json")["sha256"],
        f"ViT mismatch {p}",
    )
    return p / "best.pt"


def run(ref, cfg, w, seed, arm, workers):
    path = ROOT / str(seed) / arm
    path.mkdir(parents=True, exist_ok=True)
    with (path / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ck = vit_path(cfg, seed)
        if ck is None:
            # Both jobs share one fallback pretraining run, never touch the old runs.
            g.OUT = path.parent
            with (path.parent / "pretrain.lock").open("a") as pl:
                fcntl.flock(pl, fcntl.LOCK_EX)
                ref.r.SEED = seed
                g.pretrain8(
                    ref,
                    dict(cfg, seed=seed, launcher=g.sha(HERE)),
                    g.detection_rows(ref, w),
                    "cuda",
                    workers,
                )
                ck = g.vit_dir() / "best.pt"
        meta = dict(
            cfg,
            seed=seed,
            ts=6,
            arm=arm,
            epochs=20,
            threshold=0.5,
            vit=g.sha(ck),
            windows=g.sha(g.SRC[6] / "spread_windows.csv"),
            scripts=[
                g.sha(Path(f))
                for f in (HERE, g.__file__, step2.__file__, step3.__file__)
            ],
        )
        ref.data.freeze(path / "settings.json", meta)
        if (path / "metrics.csv").is_file():
            print("Reuse", seed, arm)
            return
        net = build(ref, ref.r.load(ck)["model"], seed, arm)
        sets = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)
        rows = []
        with g.parallel_io(ref, sets, "cuda", workers, 1):
            best = ref.r.fit(net, sets[0], sets[1], "cuda", "spread", path, 20)
            g.check(
                best["threshold"] == 0.5 and best["temporal"] == "mean",
                "Selection mismatch",
            )
            for idx, split in [(1, "val"), (2, "test_ba")]:
                print(
                    "Evaluating",
                    seed,
                    arm,
                    split,
                    "best epoch",
                    best["epoch"],
                    flush=True,
                )
                raw = ref.r.evaluate(net, sets[idx], "cuda", "spread", 0.5).rename(
                    columns={"date": "target_date"}
                )
                f = g.validate(raw, w[w.role == split])
                row = metrics(
                    ref, f, w[w.role == split], seed, arm, split, best["epoch"]
                )
                if idx == 1:
                    g.check(
                        abs(row["macro_iou"] - best["macro_iou"]) < 1e-4,
                        "Validation mismatch",
                    )
                rows.append(row)
                g.atomic(f, path / (split + ".csv"))
        g.atomic(pd.DataFrame(rows), path / "metrics.csv")
        print("Completed", seed, arm, rows[-1])


def report(pilot_rows):
    rows = list(pilot_rows)
    for seed in SEEDS:
        ids = set()
        for arm in ARMS:
            p = ROOT / str(seed) / arm
            if not (p / "metrics.csv").exists():
                continue
            ids.add(g.read(p / "settings.json")["vit"])
            t = pd.read_csv(p / "metrics.csv")
            g.check(
                t.seed.eq(seed).all()
                and t.arm.eq(arm).all()
                and t.split.tolist() == ["val", "test_ba"],
                "Invalid result",
            )
            rows.extend(t.to_dict("records"))
        g.check(len(ids) <= 1, "Mismatched pretraining")
    df = pd.DataFrame(rows)
    g.atomic(df, ROOT / "per_seed.csv")
    print("New runs", (len(df) - 4) // 2, "/ 8")
    summaries = []
    deltas = []
    for group, z in [("all5", df), ("new4", df[df.seed != 4211])]:
        for split, part in z.groupby("split"):
            pairs = part.pivot(index="seed", columns="arm", values=SCORES).dropna()
            if len(pairs) == 0 or len(pairs.columns) != 2 * len(SCORES):
                continue
            a, b = [100 * pairs.xs(k, level=1, axis=1) for k in ARMS]
            diff = b - a
            deltas.append(diff.assign(group=group, split=split).reset_index())
            for name, x in [
                ("cls", a),
                ("encoder32", b),
                ("encoder32_minus_cls_pp", diff),
            ]:
                row = dict(group=group, split=split, arm=name, n=len(x))
                for metric in SCORES:
                    row[metric + "_mean"] = x[metric].mean()
                    row[metric + "_sd"] = x[metric].std(ddof=1)
                summaries.append(row)
    summary = pd.DataFrame(summaries)
    g.atomic(summary, ROOT / "summary_pct.csv")
    g.atomic(pd.concat(deltas, ignore_index=True), ROOT / "paired_delta_pp.csv")
    print(summary.round(4).to_string(index=False))


def smoke():
    import network

    ref = SimpleNamespace(r=network)
    torch.set_num_threads(2)
    state = g.vit8(6).state_dict()
    prior = None
    for seed in SEEDS:
        a, b = [build(ref, state, seed, k) for k in ARMS]
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
        if prior is not None:
            assert not torch.equal(prior, a.readout.query)
        prior = a.readout.query.detach().clone()
        print("PASS shared initialization", seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    ap.add_argument("--workers", type=int, default=2)
    mode = ap.add_mutually_exclusive_group()
    for option in ["smoke", "check", "run", "report"]:
        mode.add_argument("--" + option, action="store_true")
    mode.add_argument("--worker", nargs=2)
    args = ap.parse_args()
    g.configure(6)
    if args.smoke:
        return smoke()
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    if args.worker:
        seed, arm = args.worker
        g.check(int(seed) in SEEDS and arm in ARMS, "Bad worker")
        return run(ref, cfg, w, int(seed), arm, args.workers)
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = pilot(ref, w)
    if args.report:
        return report(rows)
    g.check(torch.cuda.is_available(), "Run inside a GPU allocation")
    for seed in SEEDS:
        print(seed, vit_path(cfg, seed) or "Will pretrain in new folder")
    print("PASS pilot and split checks", torch.cuda.get_device_name())
    if not args.run:
        return

    def launch(pair):
        seed, arm = pair
        log = ROOT / f"{seed}-{arm}.log"
        print("Starting", seed, arm, log, flush=True)
        with log.open("a") as f:
            code = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(HERE),
                    "--worker",
                    str(seed),
                    arm,
                    "--workers",
                    str(args.workers),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        print("Failed" if code else "Finished", seed, arm, log, flush=True)
        return code

    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(args.jobs) as pool:
            status = list(pool.map(launch, [(s, a) for s in SEEDS for a in ARMS]))
        report(rows)
        if any(status):
            raise SystemExit("Check failed worker logs")


if __name__ == "__main__":
    main()
