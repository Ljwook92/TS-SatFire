"""Paired, full-cohort TS4 experiments starting from one completed fusion run."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import inputs as d
import run as r
from recover_test import read_config, detection_coverage, check_keys
from variants import ARMS, Samples, model_for, plan

EPOCHS = 20
HERE = Path(__file__).resolve().parent


def freeze(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Changed experiment or selection in {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def prepare(source, study):
    cfg, direction, cache, paths = read_config(source, None, None)
    if (
        direction
        or cfg["temporal"] != "mean"
        or cfg["seed"] != r.SEED
        or cfg["vit_epochs"] != 30
        or cfg["hashes"]["inputs.py"] != r.digest(HERE / "inputs.py")
    ):
        raise ValueError(
            "Use the original TS4 mean fusion run with matching daily inputs"
        )
    folder = source / "ts4"
    best = folder / "vit/best.pt"
    last = r.load(folder / "vit/last.pt")
    ck = r.load(best)
    if (last["ts"], last["stage"], len(last["history"]), ck["ts"], ck["stage"]) != (
        4,
        "vit",
        30,
        4,
        "vit",
    ) or ck["epoch"] != max(last["history"], key=lambda row: row["macro_iou"])["epoch"]:
        raise ValueError(
            "ViT must have completed 30 epochs with a validation-selected best.pt"
        )
    stats = np.load(folder / "stats.npy")
    if stats.shape != (2, 50) or not np.isfinite(stats).all() or (stats[1] <= 0).any():
        raise ValueError("Invalid training statistics")
    w = d.setup(*paths).query("ts==4")
    parts = [w[w.role == role].copy() for role in ("train", "val", "test_ba")]
    tr, va, te = parts
    if [(q.event.nunique(), len(q)) for q in parts] != [
        (102, 1408),
        (13, 226),
        (24, 730),
    ] or (te.nan_zero_positives > 0).sum() != 551:
        raise ValueError("Unexpected official TS4 cohorts")
    meta = dict(
        study=study,
        source=str(source),
        ts=4,
        epochs=EPOCHS,
        seed=r.SEED,
        arms=list(ARMS[study]),
        max_batch=4 if study == "mixed" else 1,
        vit_epoch=int(ck["epoch"]),
        vit_sha=r.digest(best),
        stats_sha=r.digest(folder / "stats.npy"),
        source_sha=r.digest(source / "config.json"),
        code={p.name: r.digest(p) for p in HERE.glob("*.py")},
        fusion="spatial_gate",
        temporal="mean",
    )
    return meta, parts, cache, stats, ck["model"]


def train(args, arm, parts, cache, stats, weights):
    tr, va, _ = parts
    train = Samples(tr, cache, stats, arm)
    val = Samples(va, cache, stats, arm)
    model = model_for(arm, weights)
    if args.probe:
        batch = train.batch_plan(1)[0]
        data = Samples(tr.iloc[batch], cache, stats, arm)
        model.cuda()
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss = r.train_epoch(model, data, opt, "cuda", 1, "spread")
        print(
            arm,
            "probe",
            len(batch),
            "loss",
            loss,
            "GiB",
            torch.cuda.max_memory_allocated() / 2**30,
            flush=True,
        )
        return
    folder = args.out / arm
    choice = r.fit(model, train, val, "cuda", "spread", folder, EPOCHS)
    scores = r.evaluate(model, val, "cuda", "spread", choice["threshold"])
    validate_spread(scores, va)
    if not np.isclose(r.summarize(scores)["macro_iou"], choice["macro_iou"], atol=1e-7):
        raise ValueError("Selected validation score mismatch")
    scores.to_csv(folder / "val_frames.csv", index=False)
    freeze(folder / "choice.json", dict(**choice, sha256=r.digest(folder / "best.pt")))


def validate_spread(scores, frame):
    keys = frame.set_index(
        ["event", "target_date"], verify_integrity=True
    ).nan_zero_positives
    got = scores.set_index(["event", "date"], verify_integrity=True)
    if len(got) != len(keys) or not np.array_equal(
        (got.tp + got.fn).reindex(keys.index).values, keys.values
    ):
        raise ValueError("Spread dates or pixel counts differ")


def audit(test):
    rows = []
    for q in test.itertuples():
        af, per = d.day(q.event, q.target_index)[6:8]
        rows.append(
            [
                q.event,
                q.target_date,
                int(np.isfinite(af).sum()),
                int(np.isfinite(per).sum()),
            ]
        )
    f = pd.DataFrame(rows, columns=["event", "date", "af_finite", "perimeter_finite"])
    f["any_finite"] = (f.af_finite + f.perimeter_finite) > 0
    print(
        "Target days with any finite AF or perimeter value:",
        f.any_finite.sum(),
        "of",
        len(f),
    )
    return f


def report(frames, arms, out, split, audit_frame=None):
    results = []
    all_frames = pd.concat([frames[a].assign(arm=a) for a in arms], ignore_index=True)
    all_frames.to_csv(out / f"{split}_frames.csv", index=False)
    for arm in arms:
        f = frames[arm]
        for task, g in f.groupby("task"):
            groups = {"all": g}
            if task == "spread":
                groups["growth"] = g[g.tp + g.fn > 0]
                if audit_frame is not None:
                    joined = g.merge(
                        audit_frame,
                        on=["event", "date"],
                        validate="one_to_one",
                        how="left",
                    )
                    if joined.any_finite.isna().any():
                        raise ValueError("Incomplete label audit")
                    groups["any_finite"] = joined[joined.any_finite]
            for cohort, rows in groups.items():
                results.append(
                    dict(arm=arm, task=task, cohort=cohort, **r.summarize(rows))
                )
    result = pd.DataFrame(results)
    keys = ["task", "cohort"]
    base = result[result.arm == arms[0]].set_index(keys)
    for field in ("macro_iou", "macro_f1", "fp", "fn"):
        factor = 100 if field.startswith("macro") else 1
        result["delta_" + field + ("_pp" if factor == 100 else "")] = factor * (
            result[field]
            - base[field].reindex(pd.MultiIndex.from_frame(result[keys])).values
        )
    result.to_csv(out / f"{split}_summary.csv", index=False)
    event = all_frames.groupby(["arm", "task", "event"]).agg(
        windows=("date", "size"),
        iou=("iou", "mean"),
        f1=("f1", "mean"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum"),
    )
    event.to_csv(out / f"{split}_events.csv")
    print(split, "differences relative to", arms[0], flush=True)
    print(result.to_string(index=False), flush=True)
    return result


def score(args, parts, cache, stats, weights):
    _, val, test = parts
    arms = ARMS[args.study]
    choices = {}
    validation = {}
    for arm in arms:
        folder = args.out / arm
        choice = json.loads((folder / "choice.json").read_text())
        if (
            choice["mode"] != arm
            or choice["sha256"] != r.digest(folder / "best.pt")
            or len(r.load(folder / "last.pt")["history"]) != EPOCHS
        ):
            raise ValueError("Incomplete fit or changed checkpoint")
        choices[arm] = choice
        validation[arm] = pd.read_csv(folder / "val_frames.csv", dtype={"event": str})
        validate_spread(validation[arm], val)
    report(validation, arms, args.out, "val")
    winner = max(arms, key=lambda a: choices[a]["macro_iou"])
    freeze(args.out / "selection.json", dict(selected=winner, choices=choices))
    print("Validation-selected", winner, flush=True)
    tables, labels = detection_coverage(d, cache, 4)
    labels.to_csv(args.out / "detection_coverage.csv", index=False)
    flags = audit(test)
    flags.to_csv(args.out / "spread_coverage.csv", index=False)
    frames = {}
    for arm in arms:
        ck = r.load(args.out / arm / "best.pt")
        model = model_for(arm, weights)
        model.load_state_dict(ck["model"])
        model.cuda()
        print(
            "Testing",
            arm,
            "epoch",
            ck["epoch"],
            "threshold",
            ck["threshold"],
            flush=True,
        )
        scores = [
            r.evaluate(
                model,
                Samples(test, cache, stats, arm),
                "cuda",
                "spread",
                ck["threshold"],
            )
        ]
        for task, rows in tables.items():
            scores.append(
                r.evaluate(
                    model.vit, d.Samples(rows, cache, stats, 4, False), "cuda", task
                )
            )
        frames[arm] = pd.concat(scores, ignore_index=True)
        check_keys(frames[arm], test, tables)
        frames[arm].to_csv(args.out / arm / "test_frames.csv", index=False)
        del model
    report(frames, arms, args.out, "test", flags)
    print("Completed", args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=ARMS)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    meta, parts, cache, stats, weights = prepare(args.source.resolve(), args.study)
    if not torch.cuda.is_available():
        raise RuntimeError("Launch on an allocated GPU node")
    arms = ARMS[args.study]
    if not args.probe:
        freeze(args.out / "paired_config.json", meta)
    if args.worker:
        if args.worker not in arms:
            raise ValueError(args.worker)
        train(args, args.worker, parts, cache, stats, weights)
        return
    print(
        "TS4 train 1408 / validation 226 / test 730 (24 fires), starting ViT epoch",
        meta["vit_epoch"],
        flush=True,
    )
    rows = parts[0].to_dict("records")
    steps = []
    for epoch in range(1, EPOCHS + 1):
        a, b = (plan(rows, epoch, arm) for arm in arms)
        if list(map(len, a)) != list(map(len, b)):
            raise ValueError("Unmatched updates")
        steps.append(
            dict(
                epoch=epoch,
                steps=len(a),
                windows=sum(map(len, a)),
                partial=sum(len(x) < meta["max_batch"] for x in a),
            )
        )
    pd.DataFrame(steps).to_csv(args.out / "schedule.csv", index=False)
    print("Optimizer updates per arm", sum(q["steps"] for q in steps), flush=True)
    workers = []
    try:
        for arm in arms:
            print("Starting", arm, flush=True)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "paired.py"),
                    *sys.argv[1:],
                    "--worker",
                    arm,
                ],
                pass_fds=(9,),
            )
            workers.append(proc)
            if args.sequential and proc.wait():
                raise RuntimeError(f"{arm} failed")
        codes = [proc.wait() for proc in workers]
        if any(codes):
            raise RuntimeError(
                f"Worker exit codes {codes}. Resume with the same PAIRED_RUN."
            )
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            proc.wait()
    if args.probe:
        print("GPU probe complete. No trained checkpoints saved.")
    else:
        score(args, parts, cache, stats, weights)


if __name__ == "__main__":
    main()
