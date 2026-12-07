"""Three TS10 models on shared TS-SatFire windows. Use --check then --jobs 3."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import fcntl
from pathlib import Path
import subprocess
import sys
import d19_clean as g
from d19_clean import check, pd
import projected19 as prior
import wang10 as wang
import torch

OURS = "vit8_u19_b3_mean"
ARMS = (OURS, *wang.ARMS)
APP = Path(sys.argv[0]).resolve()
ROOT = g.ROOT / "ts10-mean-wang5-fixed05-v1"
OUT = ROOT / "ts10"
ROLES = ("train", "val", "test_ba")


def windows(ref):
    dates = ref.d.dates
    six = g.load_windows(6, dates)
    prior.audit(six, 6)
    old = g.detection_rows(ref, six)
    w = six[six.target_index >= 10].copy()
    w["ts"] = 10
    w["indices"] = [tuple(range(k - 10, k)) for k in w.target_index]
    w["first_input"] = [dates[q.event][q.target_index - 10] for q in w.itertuples()]
    for e, f in w.groupby("event"):
        ds = dates[e]
        check(all(a < b for a, b in zip(ds, ds[1:])), "Dates out of order")
        check(
            sorted(f.target_index) == list(range(10, len(ds))), "Missing TS10 targets"
        )
    w["calendar_consecutive"] = [
        (date.fromisoformat(q.target_date) - date.fromisoformat(q.first_input)).days
        == 10
        for q in w.itertuples()
    ]
    test = w[w.role == "test_ba"]
    check(
        [(len(w[w.role == s]), w[w.role == s].event.nunique()) for s in ROLES]
        == [(1105, 84), (151, 11), (614, 22)],
        "Split mismatch",
    )
    check(
        w[w.role != "test_ba"].calendar_consecutive.all(), "Training or validation gaps"
    )
    cal = test[test.calendar_consecutive]
    check(
        (
            len(cal),
            cal.event.nunique(),
            cal.nan_zero_positives.sum(),
            test.nan_zero_positives.sum(),
        )
        == (544, 22, 32601, 35677),
        "TS10 target mismatch",
    )
    # Retain the established AF/BA repeated-tail sampling only for complete histories.
    rows = []
    for e, f in old.groupby("event", sort=False):
        ds = dates[e]
        if len(ds) < 10:
            continue
        for j, idx in enumerate(ref.data.detection_indices(len(ds), 10, False)):
            check(
                list(idx) == list(range(idx[0], idx[0] + 10)),
                "Wrapped pretraining dates",
            )
            rows.append(
                dict(
                    event=e,
                    role=f.role.iloc[0],
                    ts=10,
                    window=j,
                    indices=idx,
                    first_input=ds[idx[0]],
                    last_input=ds[idx[-1]],
                )
            )
    det = pd.DataFrame(rows)
    check(
        [
            (len(det[det.role == s]), det[det.role == s].event.nunique())
            for s in ROLES[:2]
        ]
        == [(2045, 94), (261, 11)],
        "Pretraining mismatch",
    )
    check(not set(det.event) & set(test.event), "Test fire in pretraining")
    return w, det, six


def setup():
    g.configure(6)
    ref, cfg = g.preflight()
    w, det, six = windows(ref)
    src = g.SRC[6]
    cfg.update(
        launcher=g.sha(APP),
        spread=g.sha(src / "spread_windows.csv"),
        detection=g.sha(src / "detection_windows.csv"),
        threshold=0.5,
        ts=10,
        epochs=20,
        vit_epochs=30,
        temporal="mean",
        boundary_loss=True,
        eligible=True,
        torch=str(torch.__version__),
    )
    g.SRC[10] = src
    g.TS = 10
    g.OUT = ROOT
    print(
        "TS10 spread train/val/test 1105/151/614 | consecutive next day 544 | AF/BA 2045/261",
        flush=True,
    )
    return ref, cfg, w, det, six


def probe(ref, w, det):
    wang.probe(ref, w, "wang5")
    state = g.pre_probe(ref, det)
    model = g.build(ref, g.GRID["boundary_b3"], state, "no_d")
    sets = g.datasets(ref, w, g.CACHE, g.GRID["boundary_b3"], "no_d", None)
    x = next(iter(ref.r.loader(sets[0])))
    aux, pred = model(x["v"], x["valid"], x["u"], x["boundary"])
    loss = (
        ref.r.segmentation_loss(pred, x["new"], x["eligible"])
        + ref.r.boundary_loss(pred, x["owner"], x["new"])
        + 0.25
        * ref.r.detection_loss(aux, x)
        * sum(int(x["known"][:, j].any()) for j in [0, 1])
    )
    loss.backward()
    check(
        pred.shape == (1, 256, 256)
        and torch.isfinite(loss)
        and model.temporal_mode == "mean"
        and model.encoder.history[-1].weight.grad is not None,
        "Joint probe",
    )
    print("PASS TS10 Mean + B3 + boundary loss", flush=True)


def collect(w, six, arms, dest):
    test = w[w.role == "test_ba"]
    rows = []

    def score(f, arm, epoch, ts):
        for cohort, sub in (
            ("calendar", f[f.calendar_consecutive]),
            ("source_order", f),
        ):
            for suffix, z in (("", sub), ("_growth", sub[sub.tp + sub.fn > 0])):
                rows.append(
                    dict(
                        arm=arm,
                        ts=ts,
                        epoch=epoch,
                        cohort=cohort + suffix,
                        threshold=0.5,
                        **prior.metrics(z),
                    )
                )

    for arm in arms:
        sub = dest / arm
        sel = g.read(sub / "selection.json")
        hist = g.frame(sub / "history.csv")
        check(
            hist.epoch.tolist() == list(range(1, 21))
            and hist.threshold.eq(0.5).all()
            and sel["threshold"] == 0.5
            and sel["epoch"] == hist.loc[hist.macro_iou.idxmax(), "epoch"],
            "Bad validation selection",
        )
        f = g.validate(g.frame(sub / "test.csv"), test)
        score(f, arm, sel["epoch"], 10)
    for arm in ARMS:
        if arm not in arms:
            continue
        if arm == OURS:
            sub = g.ROOT / "reference-d19-native8-fixed05-v1/ts6/boundary_b3/no_d"
        else:
            sub = g.ROOT / "wang-wang5-fixed05-v1/ts6" / arm
        if not (sub / "selection.json").exists() or not (sub / "test.csv").exists():
            print("TS6 comparison unavailable", arm, flush=True)
            continue
        sel = g.read(sub / "selection.json")
        check(sel["threshold"] == 0.5, "TS6 threshold")
        if arm == OURS:
            check(
                sel["temporal"] == "mean"
                and sel["mode"] == "boundary_only"
                and sel["epoch"] == 16,
                "Wrong TS6 model",
            )
        sixf = g.validate(g.frame(sub / "test.csv"), six[six.role == "test_ba"])
        # Attach the TS10 calendar flags even to the shorter-history model.
        common = sixf.merge(test[g.KEY], on=g.KEY, validate="one_to_one")
        score(g.validate(common, test), arm, sel["epoch"], 6)
    table = pd.DataFrame(rows)
    for key in ["macro_iou", "macro_f1"]:
        ours = table[(table.arm == OURS) & (table.ts == 10)].set_index("cohort")[key]
        table["ours10_minus_row_" + key + "_pp"] = 100 * (
            table.cohort.map(ours) - table[key]
        )
    table = table.sort_values(["cohort", "ts", "arm"])
    g.atomic(table, dest / "comparison.csv")
    print(table.to_string(index=False), flush=True)
    print("Results", dest / "comparison.csv", flush=True)


def worker(ref, cfg, w, det, arm, args):
    dest = OUT / arm
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(dest / "settings.json", dict(**cfg, arm=arm))
        if (dest / "test.csv").exists() and (dest / "selection.json").exists():
            print("Reuse", dest)
            return
        if arm == OURS:
            g.pretrain8(ref, cfg, det, "cuda", args.workers)
            state = ref.r.load(g.vit_dir() / "best.pt")["model"]
            check(state["day"].shape[1] == 10, "Unexpected ViT time axis")
            g.fit(
                ref, w, state, g.GRID["boundary_b3"], "no_d", dest, "cuda", args, None
            )
        else:
            stats = g.read(OUT / "wang_stats.json")
            wang.fit(ref, w, arm, "wang5", stats, dest, args.workers)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, choices=[1, 2, 3], default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--group", choices=["all", "ours", "wang"], default="all")
    opt = ap.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--report", action="store_true")
    opt.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    check(args.workers >= 0, "Invalid workers")
    ref, cfg, w, det, six = setup()
    arms = {"all": ARMS, "ours": (OURS,), "wang": wang.ARMS}[args.group]
    if args.check:
        probe(ref, w, det)
        print("Read-only checks passed. CUDA available:", torch.cuda.is_available())
        return
    if args.report:
        check(g.read(OUT / "settings.json") == cfg, "Settings mismatch")
        collect(w, six, arms, OUT)
        return
    check(torch.cuda.is_available(), "CUDA required")
    if args.worker:
        check(g.read(OUT / "settings.json") == cfg, "Worker settings mismatch")
        worker(ref, cfg, w, det, args.worker, args)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ref.data.freeze(OUT / "settings.json", cfg)
        g.atomic(w, OUT / "spread_windows.csv")
        g.atomic(det, OUT / "detection_windows.csv")
        if args.group != "ours" and not (OUT / "wang_stats.json").exists():
            ref.data.freeze(OUT / "wang_stats.json", wang.moments(w))

    def launch(arm):
        log = OUT / (arm + ".log")
        print("Starting", arm, log, flush=True)
        with log.open("a") as stream:
            rc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(APP),
                    "--worker",
                    arm,
                    "--workers",
                    str(args.workers),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
            ).returncode
        check(
            rc == 0, f"Inspect {log}. Retry with --jobs 1 if GPU memory is exhausted."
        )
        print("Finished", arm, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch, arms))
    if args.group == "all":
        collect(w, six, arms, OUT)
    else:
        print("After both groups finish, use --report to combine all three models.")
