"""TS6 Mean, fixed 0.5, boundary loss. Reuse the archived seed-specific ViT8."""

import argparse
import fcntl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_seeds as seeds
from run_seeds import check, direct, g, pd, prior, torch

SCRIPT = Path(__file__).resolve()
ROOT = g.ROOT / "firevibe-ts6-ablation13-v1"
DIRECT = "direct27_no_gate"
GATES = ("spatial_only", "full_b3")
PLAN = [(seed, arm) for seed in seeds.SEEDS if seed != 4211 for arm in GATES]
PLAN.extend((seed, DIRECT) for seed in seeds.SEEDS)


def initialization(seed, cfg):
    base = seeds.ROOT / str(seed)
    settings = g.read(base / "firevibe/settings.json")
    path = base / "ts6/vit8/best.pt"
    check(
        settings["seed"] == seed
        and not settings["reused"]
        and all(
            settings[key] == cfg[key]
            for key in ("windows", "detection", "cache", "stats", "code", "torch")
        )
        and settings["vit_sha"] == g.sha(path),
        f"ViT mismatch for {seed}",
    )
    return path


def probe(ref, windows, arm, weights):
    spec = g.GRID["no_gates" if arm == DIRECT else arm]
    train = g.datasets(ref, windows, g.CACHE, spec, "no_d", None)[0]
    batch = next(iter(ref.r.loader(train)))
    if arm == DIRECT:
        model = direct.DirectMean(ref.r, "direct27", boundary=False)
        check(
            "boundary" not in batch and not hasattr(model.encoder, "history"),
            "Direct27 must have no gate",
        )
    else:
        state = ref.r.load(weights)["model"]
        model = g.build(ref, spec, state, "no_d")
    loss = sum(direct.original.terms(ref.r, model, batch))
    loss.backward()
    params = [model.encoder.full[0].weight]
    if arm in GATES:
        params.append(model.fusion_gate.weight)
    if arm == "full_b3":
        params.append(model.encoder.history[-1].weight)
    check(
        torch.isfinite(loss)
        and all(
            param.grad is not None and torch.isfinite(param.grad).all()
            for param in params
        ),
        "Gradient check failed",
    )
    print(
        "PASS",
        arm,
        "CPU forward/backward, parameters",
        sum(param.numel() for param in model.parameters()),
        flush=True,
    )


def train(ref, cfg, windows, seed, arm, args, device="cuda"):
    folder = ROOT / str(seed) / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds.seed_all(ref, seed)
        weights = None if arm == DIRECT else initialization(seed, cfg)
        settings = dict(
            cfg,
            seed=seed,
            arm=arm,
            temporal="mean",
            boundary_loss=True,
            history=3 if arm == "full_b3" else 0,
            spatial_gate=arm in GATES,
            vit_sha=g.sha(weights) if weights else None,
            script=g.sha(SCRIPT),
        )
        ref.data.freeze(folder / "settings.json", settings)
        if (
            not (folder / "test.csv").exists()
            or not (folder / "selection.json").exists()
        ):
            if arm == DIRECT:
                direct.fit(
                    ref,
                    windows,
                    "direct27",
                    folder,
                    args.workers,
                    device,
                    seeds.EPOCHS,
                    boundary=False,
                )
            else:
                state = ref.r.load(weights)["model"]
                g.fit(
                    ref,
                    windows,
                    state,
                    g.GRID[arm],
                    "no_d",
                    folder,
                    device,
                    args,
                    None,
                    seeds.EPOCHS,
                )
        selection, frame = seeds.verify_run(folder, windows)
        print(
            "Complete", seed, arm, selection["epoch"], prior.metrics(frame), flush=True
        )


def archive(seed, arm, windows):
    if arm in GATES:
        folder = seeds.D19 / arm / "no_d"
        settings = g.read(folder / "settings.json")
        check(
            settings["seed"] == 4211
            and settings["architecture"] == arm
            and settings["variant"] == "no_d"
            and settings["boundary_loss"]
            and settings["vit8_sha256"] == g.sha(seeds.D19 / "vit8/best.pt"),
            f"Wrong archived gate {arm}",
        )
        frame, selection = g.scored(
            folder, windows[windows.role == "test_ba"], g.GRID[arm][1], "mean"
        )
        expected = {"spatial_only": (14, 21615, 50114), "full_b3": (11, 20975, 41355)}
        check(
            (selection["epoch"], frame.tp.sum(), frame.fp.sum()) == expected[arm],
            "Seed 4211 counts changed",
        )
        return frame
    root = (
        g.ROOT / "firevibe-ts6-single-v1"
        if arm in ("af_only", "ba_only")
        else seeds.ROOT
    )
    folder = root / str(seed) / arm
    return g.validate(
        g.frame(folder / "best_test_ba.csv"), windows[windows.role == "test_ba"]
    )


def report(windows, cfg):
    rows = []
    pending = []

    def record(seed, arm, frame):
        for cohort, subset in (
            ("all", frame),
            ("growth", frame[frame.tp + frame.fn > 0]),
        ):
            rows.append(
                dict(seed=seed, arm=arm, cohort=cohort, **prior.metrics(subset))
            )

    for seed in seeds.SEEDS:
        for arm in (
            "direct27",
            "direct31",
            "no_boundary",
            "firevibe",
            "af_only",
            "ba_only",
        ):
            record(seed, arm, archive(seed, arm, windows))
    for arm in GATES:
        record(4211, arm, archive(4211, arm, windows))
    for seed, arm in PLAN:
        folder = ROOT / str(seed) / arm
        if not all(
            (folder / name).is_file() for name in ("test.csv", "selection.json")
        ):
            pending.append((seed, arm))
            continue
        meta = g.read(folder / "settings.json")
        check(
            meta["script"] == g.sha(SCRIPT)
            and meta["launcher"] == cfg["launcher"]
            and meta["seed"] == seed
            and meta["arm"] == arm,
            f"Wrong result {folder}",
        )
        selection, frame = seeds.verify_run(folder, windows)
        record(seed, arm, frame)
    result = pd.DataFrame(rows)
    group = result.groupby(["arm", "cohort"])
    summary = group[["macro_iou", "macro_f1", "pooled_iou", "pooled_f1"]].agg(
        ["mean", "std"]
    )
    summary.columns = ["_".join(key) for key in summary.columns]
    summary.insert(0, "n_seeds", group.seed.nunique())
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        g.atomic(result, ROOT / "best_test.csv")
        g.atomic(summary.reset_index(), ROOT / "summary.csv")
        g.atomic(pd.DataFrame(pending, columns=["seed", "arm"]), ROOT / "pending.csv")
    print("New runs", len(PLAN) - len(pending), "/", len(PLAN), ROOT, flush=True)
    print(summary[["n_seeds", "macro_iou_mean", "macro_f1_mean"]].to_string())
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 14), default=2)
    parser.add_argument("--workers", type=int, choices=range(5), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    ref, cfg, windows = seeds.setup()
    if args.worker:
        seed, arm = args.worker
        check((int(seed), arm) in PLAN, "Invalid job")
        train(ref, cfg, windows, int(seed), arm, args)
        return
    pending = report(windows, cfg)
    if args.report or not pending:
        return
    for seed, arm in pending:
        if arm in GATES:
            initialization(seed, cfg)
    if args.check:
        seeds.seed_all(ref, 4212)
        for arm in (*GATES, DIRECT):
            probe(ref, windows, arm, initialization(4212, cfg))
        return
    check(torch.cuda.is_available(), "GPU allocation required")

    def launch(item):
        seed, arm = item
        log = ROOT / f"{seed}-{arm}.log"
        command = [
            sys.executable,
            "-u",
            str(SCRIPT),
            "--worker",
            str(seed),
            arm,
            "--workers",
            str(args.workers),
        ]
        print("Starting", log, flush=True)
        with log.open("a") as stream:
            code = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT
            ).returncode
        print("FAILED" if code else "Finished", log, flush=True)
        return code

    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            codes = list(pool.map(launch, pending))
        remaining = report(windows, cfg)
        check(
            not any(codes) and not remaining, "Inspect failed logs and rerun the queue"
        )


if __name__ == "__main__":
    main()
