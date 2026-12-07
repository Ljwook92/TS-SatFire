"""Mean + 1x1 projection for the 18 completed No D controls. Keep d19_clean.py beside this file."""

import argparse, fcntl, hashlib, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import d19_clean as g
from d19_clean import check, np, pd

HERE = Path(__file__).resolve()
ENGINE = "83216777f6d2bcebb235f0c82cc613b3d97500a7a9dad63a0ff45627c97a0813"
OUT = g.ROOT / "reference-d19-native8-projected-fixed05-v1"
MODE = "no_d"
TEMP = "mean_projected"
LENGTHS = (2, 4, 6)
ORDER = ("boundary_b6", "boundary_b3", "full_b3", "no_gates", "spatial_only", "full_b6")
# Offline TIFF survey, selected bands in the 256x256 crop. Reporting only.
AUDIT_DIGEST = {
    2: "7dccdd3a6a07eec39292ac2b938464af48f55a31e32f0e9ecda248214debeac7",
    4: "76c601e181d020f4cccd3bd18a3edbcbf91ca734f71580d5b2a6be18bfaee0bb",
    6: "8bb4c93d9a5b58f2f527973e95a58f8ecb521087dbe4c80d536a9e1656783709",
}
NAN_DATES = {
    "US_2021_AZ3345510938920210616": [
        "2021-06-30",
        "2021-07-01",
        "2021-07-02",
        "2021-07-03",
        "2021-07-04",
        "2021-07-05",
    ],
    "US_2021_AZ3368910927620210616": [
        "2021-06-30",
        "2021-07-01",
        "2021-07-02",
        "2021-07-03",
        "2021-07-04",
        "2021-07-05",
        "2021-07-06",
        "2021-07-07",
    ],
    "US_2021_CA3451712013120211011": [
        "2021-10-07",
        "2021-10-08",
        "2021-10-09",
        "2021-10-10",
    ],
    "US_2021_CA3658211879520210912": [
        "2021-10-18",
        "2021-10-20",
        "2021-10-24",
        "2021-10-25",
        "2021-10-27",
        "2021-10-28",
        "2021-10-29",
    ],
    "US_2021_FL2521008104520210308": [
        "2021-03-02",
        "2021-03-06",
        "2021-03-07",
        "2021-03-09",
        "2021-03-10",
        "2021-03-12",
        "2021-03-13",
    ],
    "US_2021_ID4453211532920210810": [
        "2021-08-21",
        "2021-08-25",
        "2021-09-19",
        "2021-09-20",
        "2021-09-29",
    ],
    "US_2021_ID4558511544420210705": [
        "2021-08-18",
        "2021-08-19",
        "2021-08-20",
        "2021-08-21",
        "2021-08-22",
    ],
    "US_2021_ID4762711608320210708": [
        "2021-07-20",
        "2021-07-21",
        "2021-08-02",
        "2021-08-04",
        "2021-08-06",
        "2021-08-07",
        "2021-08-08",
        "2021-08-09",
        "2021-08-10",
        "2021-08-18",
        "2021-08-20",
        "2021-08-21",
        "2021-08-22",
        "2021-08-23",
        "2021-08-24",
        "2021-08-25",
        "2021-08-26",
        "2021-08-27",
        "2021-08-28",
        "2021-08-30",
        "2021-08-31",
        "2021-09-01",
        "2021-09-04",
    ],
    "US_2021_MT4568311385420210708": [
        "2021-07-20",
        "2021-08-01",
        "2021-08-04",
        "2021-08-06",
        "2021-08-07",
        "2021-08-08",
        "2021-08-09",
        "2021-08-18",
        "2021-08-19",
        "2021-08-20",
        "2021-08-21",
        "2021-08-22",
        "2021-08-23",
        "2021-08-24",
        "2021-08-25",
        "2021-08-26",
        "2021-08-27",
        "2021-08-28",
    ],
    "US_2021_MT4579011310120210708": [
        "2021-08-18",
        "2021-08-19",
        "2021-08-21",
        "2021-08-22",
        "2021-08-23",
        "2021-08-24",
        "2021-08-26",
        "2021-08-27",
        "2021-08-28",
    ],
    "US_2021_MT4714310953420211004": [
        "2021-10-06",
        "2021-10-08",
        "2021-10-09",
        "2021-10-10",
        "2021-10-11",
        "2021-10-12",
        "2021-10-13",
        "2021-10-14",
        "2021-10-15",
        "2021-10-16",
        "2021-10-17",
        "2021-10-18",
        "2021-10-19",
        "2021-10-20",
        "2021-10-21",
        "2021-10-22",
        "2021-10-23",
        "2021-10-24",
        "2021-10-25",
    ],
    "US_2021_NM3323810847220210520": ["2021-05-19"],
    "US_2021_NM3340210587120210426": [
        "2021-04-25",
        "2021-04-27",
        "2021-04-28",
        "2021-04-29",
        "2021-04-30",
        "2021-05-01",
        "2021-05-02",
    ],
    "US_2021_NM3676810505920211120": [
        "2021-11-21",
        "2021-11-22",
        "2021-11-23",
        "2021-11-24",
        "2021-11-25",
        "2021-11-26",
        "2021-11-27",
        "2021-11-28",
        "2021-11-29",
        "2021-11-30",
        "2021-12-01",
        "2021-12-02",
        "2021-12-03",
        "2021-12-04",
        "2021-12-05",
        "2021-12-06",
        "2021-12-07",
        "2021-12-08",
        "2021-12-09",
        "2021-12-10",
        "2021-12-11",
        "2021-12-12",
        "2021-12-13",
        "2021-12-14",
        "2021-12-15",
        "2021-12-16",
        "2021-12-17",
    ],
    "US_2021_WA4828511853120210713": [
        "2021-08-22",
        "2021-09-11",
        "2021-09-14",
        "2021-09-15",
    ],
    "US_2021_WA4877811903420210803": ["2021-08-21", "2021-08-22", "2021-08-24"],
    "US_2021_WA4879111827120210805": [
        "2021-08-09",
        "2021-08-10",
        "2021-08-21",
        "2021-08-22",
        "2021-08-23",
        "2021-08-24",
        "2021-08-27",
    ],
}


def audit(w, t):
    test = w[w.role == "test_ba"]
    rows = sorted(
        (q.event, q.target_date, int(q.label_sel), int(q.nan_zero_positives))
        for q in test.itertuples()
    )
    check(
        hashlib.sha256(json.dumps(rows).encode()).hexdigest() == AUDIT_DIGEST[t],
        f"TS{t} target mismatch with archived survey",
    )
    flags = test[g.KEY].copy()
    flags["selected_all_nan"] = [d in NAN_DATES.get(e, []) for e, d in flags.values]
    check(
        flags.selected_all_nan.sum() == {2: 160, 4: 151, 6: 144}[t],
        "Unexpected all-NaN count",
    )
    check(
        not (flags.selected_all_nan & test.nan_zero_positives.gt(0)).any(),
        "All-NaN target has growth",
    )
    return flags


def projected(ref, spec, state):
    net = g.build(ref, spec, state, MODE)
    torch = ref.r.torch
    with torch.random.fork_rng(devices=[]):
        net.temporal_projection = torch.nn.Conv2d(128, 128, 1, bias=False)
    torch.nn.init.eye_(net.temporal_projection.weight[:, :, 0, 0])
    net.temporal_mode = TEMP
    net.aggregate_time = lambda deep: net.temporal_projection(deep.mean(2))
    return net


def probe(ref, w, state, name, pairs):
    spec = g.GRID[name]
    torch = ref.r.torch
    rows = w[(w.role == "val") & (w.nan_zero_positives > 0)].head(1)
    ds = g.Samples19(rows, g.CACHE, np.load(g.CACHE / "stats.npy"), spec, MODE, pairs)
    x = next(iter(ref.r.loader(ds)))
    a = g.build(ref, spec, state, MODE).eval()
    b = projected(ref, spec, state).eval()
    with torch.no_grad():
        args = (x["v"], x["valid"], x["u"], x.get("boundary"))
        pred = a(*args)[1]
        proj = b(*args)[1]
        torch.testing.assert_close(proj, pred, rtol=1e-4, atol=2e-5)
    deep = torch.randn(1, 128, g.TS, 4, 4)
    po = b.aggregate_time(deep)
    torch.testing.assert_close(po, deep.mean(2))
    po.square().mean().backward()
    grad = b.temporal_projection.weight.grad
    check(torch.isfinite(grad).all() and grad.abs().sum() > 0, "Missing gradient")
    print(f"PASS TS{g.TS} {name} ViT8 U19 identity + projection gradient", flush=True)


def path(t, name):
    return OUT / f"ts{t}" / name


def settings(cfg, name):
    old = g.folder(g.TS, name, MODE)
    return dict(
        g.signature(cfg, name, MODE),
        temporal=TEMP,
        projection_sha=g.sha(HERE),
        projection="identity_128x128_bias_free",
        mean_control=str(old),
        mean_test_sha=g.sha(old / "test.csv"),
        audit_sha=AUDIT_DIGEST[g.TS],
    )


def load_result(w, name):
    p = path(g.TS, name)
    frame = g.frame(p / "test.csv")
    check(
        frame.temporal.eq(TEMP).all()
        and frame.vit_inputs.eq(8).all()
        and frame.unet_channels.eq(19).all()
        and frame.variant.eq(MODE).all(),
        "Wrong projected inputs",
    )
    return g.scored(p, w[w.role == "test_ba"], g.GRID[name][1], TEMP)


def train(ref, w, state, name, p, args, pairs, device="cuda", epochs=20):
    spec = g.GRID[name]
    net = projected(ref, spec, state)
    sets = g.datasets(ref, w, g.CACHE, spec, MODE, pairs)
    start = time.monotonic()
    with g.parallel_io(ref, sets, device, args.workers, 1):
        best = ref.r.fit(net, sets[0], sets[1], device, "spread", p, epochs)
        check(
            best["temporal"] == TEMP and best["threshold"] == g.CUT,
            "Selection mismatch",
        )
        ref.data.freeze(p / "selection.json", best)
        pred = ref.r.evaluate(net, sets[2], device, "spread", g.CUT).rename(
            columns={"date": "target_date"}
        )
    f = g.validate(pred, w[w.role == "test_ba"])
    g.atomic(
        f.assign(
            ts=g.TS,
            arm=spec[1],
            threshold=g.CUT,
            epoch=best["epoch"],
            temporal=TEMP,
            variant=MODE,
            vit_inputs=8,
            unet_channels=19,
        ),
        p / "test.csv",
    )
    print(
        "Completed",
        g.TS,
        name,
        TEMP,
        best["epoch"],
        round(time.monotonic() - start, 1),
        ref.r.summarize(f),
        flush=True,
    )


def sources(t):
    g.configure(t)
    ref, cfg, w, _ = g.setup()
    check(g.pre_ready(cfg), f"Missing TS{t} ViT8. No new pretraining will run.")
    flags = audit(w, t)
    state = ref.r.load(g.vit_dir() / "best.pt")["model"]
    check(state["patch.weight"].shape[1] == 8, "Wrong ViT8 checkpoint")
    return ref, cfg, w, state, flags


def worker(args):
    t, name = args.worker
    t = int(t)
    check(t in LENGTHS and name in ORDER, "Unknown arm")
    ref, cfg, w, state, _ = sources(t)
    g.completed(cfg, w, name, MODE)
    p = path(t, name)
    p.mkdir(parents=True, exist_ok=True)
    with (p / "run.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(p / "settings.json", settings(cfg, name))
        if not (p / "test.csv").exists():
            print(
                "Started",
                t,
                name,
                TEMP,
                "ViT8 epoch",
                g.read(g.vit_dir() / "selection.json")["epoch"],
                flush=True,
            )
            train(
                ref,
                w,
                state,
                name,
                p,
                args,
                g.read_motion() if g.GRID[name][2] == 6 else None,
            )
        load_result(w, name)


def metrics(f):
    tp, fp, fn = map(int, f[["tp", "fp", "fn"]].sum())
    macro = f.groupby("event")[["iou", "f1"]].mean().mean()
    return dict(
        events=f.event.nunique(),
        windows=len(f),
        macro_iou=macro.iou,
        macro_f1=macro.f1,
        pooled_iou=tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        pooled_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def compare(t, name, flags, control, projected_result):
    rows, events = [], []
    for temporal, (f, sel) in [("mean", control), (TEMP, projected_result)]:
        x = f.merge(flags, on=g.KEY, how="left", validate="one_to_one")
        check(not x.selected_all_nan.isna().any(), "Unmatched dates")
        for cohort, z in [
            ("source_order", x),
            ("growth", x[x.tp + x.fn > 0]),
            ("selected_finite", x[~x.selected_all_nan]),
            ("lead_1day", x[x.lead_days == 1]),
        ]:
            key = dict(
                ts=t,
                model=name,
                cohort=cohort,
                temporal=temporal,
                epoch=sel["epoch"],
                threshold=g.CUT,
            )
            rows.append(dict(**key, **metrics(z)))
            for e, sub in z.groupby("event"):
                events.append(dict(**key, event=e, **metrics(sub)))
    data = pd.DataFrame(rows)
    for m in ("macro_iou", "macro_f1", "pooled_iou", "pooled_f1"):
        base = data[data.temporal == "mean"].set_index("cohort")[m]
        data["delta_" + m + "_pp"] = 100 * (data[m] - data.cohort.map(base))
    return data, pd.DataFrame(events)


def plan(probe_all=False, report=False):
    todo, rows, events = [], [], []
    for t in LENGTHS:
        ref, cfg, w, state, flags = sources(t)
        motion = g.read_motion()
        print(
            "TS",
            t,
            "ViT8 epoch",
            g.read(g.vit_dir() / "selection.json")["epoch"],
            "train/val/test",
            g.COUNTS[t],
            flush=True,
        )
        for name in ORDER:
            old = g.completed(cfg, w, name, MODE)
            p = path(t, name)
            if (p / "settings.json").exists():
                check(
                    g.read(p / "settings.json") == settings(cfg, name),
                    f"Configuration mismatch {p}",
                )
            else:
                check(
                    not any(
                        (p / s).exists() for s in ("last.pt", "best.pt", "test.csv")
                    ),
                    "Orphan checkpoint",
                )
            if (p / "test.csv").exists():
                new = load_result(w, name)
                if report:
                    d, e = compare(t, name, flags, old, new)
                    rows.append(d)
                    events.append(e)
            else:
                todo.append((t, name))
            if probe_all:
                probe(ref, w, state, name, motion if g.GRID[name][2] == 6 else None)
    if rows:
        g.atomic(pd.concat(rows, ignore_index=True), OUT / "comparison.csv")
        g.atomic(pd.concat(events, ignore_index=True), OUT / "per_fire.csv")
        print("Results", OUT / "comparison.csv")
    print(
        f"Completed {18-len(todo)}/18 | pending {len(todo)} | ViT pretraining 0",
        flush=True,
    )
    return sorted(todo, key=lambda a: (ORDER.index(a[1]), a[0])), ref


def launch(item, args):
    t, name = item
    log = OUT / f"ts{t}-{name}.log"
    print("Starting", log, flush=True)
    with log.open("a") as fd:
        rc = subprocess.call(
            [
                sys.executable,
                "-u",
                str(HERE),
                "--worker",
                str(t),
                name,
                "--workers",
                str(args.workers),
            ],
            stdout=fd,
            stderr=subprocess.STDOUT,
        )
    print("Failed" if rc else "Finished", t, name, log, flush=True)
    return str(log) if rc else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    p.add_argument("--workers", type=int, choices=range(9), default=2)
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    check(
        g.sha(Path(g.__file__)) == ENGINE,
        "Use the original d19_clean.py beside projected19.py",
    )
    check(set(ORDER) == set(g.GRID), "Grid changed")
    if args.worker:
        return worker(args)
    if args.check:
        plan(probe_all=True)
        print("Read-only CPU check passed")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ("report.lock" if args.report else "queue.lock")).open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.report:
            plan(report=True)
            return
        todo, ref = plan()
        if todo:
            torch = ref.r.torch
            check(
                torch.cuda.is_available() and "H100" in torch.cuda.get_device_name(0),
                "Run on the allocated H100 node",
            )
            print(
                "GPU",
                torch.cuda.get_device_name(0),
                "jobs",
                args.jobs,
                "workers",
                args.workers,
                "output",
                OUT,
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                failures = [
                    r for r in pool.map(lambda item: launch(item, args), todo) if r
                ]
        else:
            failures = []
        with (OUT / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            left, _ = plan(report=True)
        check(
            not failures and not left,
            f"Inspect logs and rerun: {failures}, pending {left}",
        )


if __name__ == "__main__":
    main()
