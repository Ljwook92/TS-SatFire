"""TS6 baseline suite. Compare to the archived full-pixel ViBE-Net by seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import random
import subprocess
import sys
import train as base
import ablation as protocol
import baseline_models as bm
from train import g, check, torch, np, pd, SEEDS, METRICS, ROLES, EPOCHS

HERE = Path(__file__).resolve()
OUT = g.ROOT / "vibe-net-ts6-fullpixel-baselines-v1"
NAMES = {
    "convlstm": "ConvLSTM",
    "patchwise": "Patchwise-ConvLSTM",
    "swin": "SwinUNETR-3D",
}
TAGS = ["raw27", "wang5"]
LEGACY = bm.LEGACY / "spatial_models/swinunetr"


def mode_for(arm, mode):
    return "raw27" if arm == "swin" else mode


def dest(arm, mode, s):
    return OUT / mode_for(arm, mode) / arm / str(s)


def net(arm, mode):
    return bm.Swin() if arm == "swin" else bm.Forecast(arm, mode)


def stats_path():
    return OUT / "wang5_stats.json"


def inputs(w, mode):
    if mode == "wang5":
        st = g.read(stats_path())
        return tuple(bm.WangData(w[w.role.eq(role)], st) for role in ROLES)
    return protocol.datasets(w, "no_gates")


def config(cfg, arm, mode, s):
    return dict(
        seed=s,
        arm=arm,
        inputs=mode,
        base=cfg,
        ts=6,
        epochs=EPOCHS,
        threshold=0.5,
        eligible_mask=False,
        windows=g.sha(g.SRC[6] / "spread_windows.csv"),
        boundary_loss=arm != "swin",
        stats=g.sha(protocol.FINAL / "stats.npy" if mode == "raw27" else stats_path()),
        scripts={
            Path(q).name: g.sha(Path(q))
            for q in (HERE, bm.__file__, protocol.__file__, base.__file__, g.__file__)
        },
        swin=(
            {p.name: g.sha(p) for p in sorted(LEGACY.glob("*.py"))}
            if arm == "swin"
            else {}
        ),
    )


def score(p, test):
    hist = g.frame(p / "history.csv")
    best = g.read(p / "selection.json")
    check(
        hist.epoch.tolist() == list(range(1, EPOCHS + 1))
        and hist.threshold.eq(0.5).all()
        and best["epoch"] == int(hist.loc[hist.macro_iou.idxmax(), "epoch"])
        and best["threshold"] == 0.5
        and np.isclose(best["macro_iou"], hist.macro_iou.max()),
        f"Selection mismatch {p}",
    )
    f = g.validate(g.frame(p / "test.csv"), test)
    return dict(epoch=best["epoch"], **base.metrics(f))


def worker(ref, cfg, w, arm, mode, s, workers, device="cuda"):
    p = dest(arm, mode, s)
    p.mkdir(parents=True, exist_ok=True)
    with (p / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.r.SEED = s
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        model = net(arm, mode)
        params = sum(x.numel() for x in model.parameters() if x.requires_grad)
        ref.data.freeze(
            p / "settings.json", dict(config(cfg, arm, mode, s), parameters=params)
        )
        if not (p / "test.csv").exists():
            sets = inputs(w, mode)
            base.check_mask(ref, sets)
            print(arm, mode, s, params, "parameters", flush=True)
            bm.fit(ref, sets, w, p, workers, EPOCHS, device, model, arm, mode)
        print("Complete", arm, s, score(p, w[w.role.eq("test_ba")]), flush=True)


def report(cfg, w, mode):
    result = OUT / mode
    result.mkdir(parents=True, exist_ok=True)
    test = w[w.role.eq("test_ba")]
    rows = []
    for s in SEEDS:
        p = protocol.folder(6, s, "boundary_b3")
        c = g.read(p / "settings.json")
        check(
            c["eligible_mask"] is False
            and c["base"] == cfg
            and c["seed"] == s
            and c["env_stats"] == g.sha(protocol.FINAL / "stats.npy")
            and c["windows"] == g.sha(g.SRC[6] / "spread_windows.csv")
            and c["script"] == g.sha(base.HERE)
            and c["model_source"] == g.sha(Path(g.__file__))
            and c["threshold"] == 0.5
            and c["spread_epochs"] == EPOCHS,
            f"Wrong ViBE-Net archive {p}",
        )
        rows.append(
            dict(model="ViBE-Net", seed=s, parameters=635715, **base.score(p, test))
        )
    for arm, name in NAMES.items():
        pending = []
        for s in SEEDS:
            p = dest(arm, mode, s)
            if not (p / "test.csv").is_file():
                pending.append(s)
                continue
            c = g.read(p / "settings.json")
            params = c.pop("parameters")
            check(
                c == config(cfg, arm, mode_for(arm, mode), s), f"Incompatible run {p}"
            )
            rows.append(dict(model=name, seed=s, parameters=params, **score(p, test)))
        print(name, 5 - len(pending), "/ 5", pending or "OK")
    df = pd.DataFrame(rows)
    g.atomic(df, result / "per_seed.csv")
    print("New baseline results", len(rows) - 5, "/ 15 | 5 archived ViBE-Net")
    if len(rows) == 20:
        cols = METRICS + base.COUNTS
        tab = df.groupby(["model", "parameters"])[cols].agg(["mean", "std"])
        check(len(tab) == 4, "Parameter count changed")
        print(tab[METRICS].round(4).to_string())
        tab.columns = ["_".join(k) for k in tab.columns]
        g.atomic(tab.reset_index(), result / "summary.csv")
        view = df.set_index(["model", "seed"])[cols]
        diffs = pd.concat(
            {name: view.loc["ViBE-Net"] - view.loc[name] for name in NAMES.values()},
            names=["baseline", "seed"],
        )
        g.atomic(diffs.reset_index(), result / "vibe_minus_baseline_pp_counts.csv")
        print("Results", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "all", "worker", "report"])
    parser.add_argument("--inputs", choices=TAGS, default="raw27")
    parser.add_argument("--jobs", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--swin-jobs", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--workers", type=int, choices=range(5), default=1)
    parser.add_argument("--arm", choices=NAMES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    ref, cfg, w = protocol.setup(6)
    check(
        w[w.role.eq("test_ba")].nan_zero_positives.sum() == 43926, "Test labels changed"
    )
    if a.action == "report":
        return report(cfg, w, a.inputs)
    if a.action == "worker":
        check(
            a.seed and a.arm and torch.cuda.is_available(), "Missing seed, arm or GPU"
        )
        return worker(ref, cfg, w, a.arm, mode_for(a.arm, a.inputs), a.seed, a.workers)
    check(a.arm is None and a.seed is None, "Use --arm and --seed with worker only")
    OUT.mkdir(exist_ok=True)
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.inputs == "wang5":
            ref.data.freeze(
                OUT / "wang5_source.json",
                dict(
                    base=cfg,
                    engine=g.sha(Path(bm.__file__)),
                    windows=g.sha(g.SRC[6] / "spread_windows.csv"),
                ),
            )
            if not stats_path().exists():
                ref.data.freeze(stats_path(), bm.moments(w))
        for arm in NAMES:
            mode = mode_for(arm, a.inputs)
            model = net(arm, mode)
            print(
                "PASS",
                arm,
                mode,
                sum(p.numel() for p in model.parameters()),
                "parameters",
            )
            del model
        base.check_mask(ref, inputs(w, "raw27"))
        if a.inputs == "wang5":
            base.check_mask(ref, inputs(w, "wang5"))
        report(cfg, w, a.inputs)
        if a.action == "check":
            return
        check(torch.cuda.is_available(), "GPU required")
        print(torch.cuda.get_device_name(0), flush=True)

        def launch(seed):
            p = dest(arm, a.inputs, seed)
            if (p / "test.csv").exists():
                return 0
            p.mkdir(exist_ok=True, parents=True)
            log = p / "train.log"
            print("Starting", log, flush=True)
            with log.open("a") as f:
                rc = subprocess.call(
                    [
                        sys.executable,
                        "-u",
                        str(HERE),
                        "worker",
                        "--inputs",
                        a.inputs,
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--workers",
                        str(a.workers),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            print("Exit", arm, seed, rc, flush=True)
            return rc

        for arm in NAMES:
            jobs = min(a.jobs, a.swin_jobs) if arm == "swin" else a.jobs
            with ThreadPoolExecutor(jobs) as pool:
                codes = list(pool.map(launch, SEEDS))
            report(cfg, w, a.inputs)
            check(not any(codes), f"Inspect {arm} train.log files {codes}")


if __name__ == "__main__":
    main()
