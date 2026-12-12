"""TS6 Global CLS + encoder-only gate at 256, ungated direct skip, 32 bottleneck. No selection on test scores."""

import argparse, fcntl, random, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import step2, step3
from step3 import g, torch

pd = g.pd
ROOT = g.ROOT / "firevibe-ts6-encoder-only32-seeds-v1"
ARMS = ("encoder_only32",)
SEEDS = range(4211, 4216)
SPEC = g.GRID["boundary_b3"]
SCORES = ["macro_iou", "macro_f1", "pooled_iou", "growth_iou", "growth_f1"]
HERE = Path(__file__).resolve()


class EncoderOnly32(step3.DepthPilot):
    def encode(self, u, b):
        enc = self.encoder
        full = enc.full(u.transpose(1, 2))
        raw = full[:, :, -1]
        h = enc.history(b.transpose(1, 2)).squeeze(2)
        high = raw * (1 + h.tanh())
        trunk = torch.cat((full[:, :, :-1], high.unsqueeze(2)), 2)
        mid = enc.mid(step3.pool(trunk))
        deep = enc.deep(step3.pool(mid))
        # Parent forward concatenates the third return value at 256 only.
        return deep, mid[:, :, -1], raw


def build(ref, state, seed, arm):
    random.seed(seed)
    g.np.random.seed(seed)
    torch.manual_seed(seed)
    ref.r.SEED = seed
    if arm == "encoder32":
        return step3.build(ref, state, arm)
    g.check(arm == ARMS[0], "Unknown model")
    base = step2.attach(g.build(ref, SPEC, state, "no_d"), "cls")
    net = EncoderOnly32(base, "encoder32")
    net.experiment_arm = arm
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


def vit_path(cfg, seed):
    if seed == 4211:
        ck = g.vit_dir() / "best.pt"
        g.check(
            g.sha(ck) == g.read(ck.parent / "selection.json")["sha256"],
            "Pilot ViT mismatch",
        )
        return ck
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
            # Isolate fallback pretraining from other experiments.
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


def report():
    rows = []
    for seed in SEEDS:
        p = ROOT / str(seed) / ARMS[0] / "metrics.csv"
        if p.exists():
            t = pd.read_csv(p)
            g.check(
                t.seed.eq(seed).all()
                and t.arm.eq(ARMS[0]).all()
                and t.split.tolist() == ["val", "test_ba"],
                "Invalid rows",
            )
            rows.extend(t.to_dict("records"))
    print("Complete", len(rows) // 2, "/ 5")
    if not rows:
        return
    df = pd.DataFrame(rows)
    g.atomic(df, ROOT / "per_seed.csv")
    pct = df[["seed", "split", "epoch"]].copy()
    pct[SCORES] = df[SCORES] * 100
    print(pct.round(4).to_string(index=False))
    out = pct.groupby("split")[SCORES].agg(["mean", "std"])
    out.columns = ["_".join(k) for k in out.columns]
    out["n"] = pct.groupby("split").size()
    g.atomic(out.reset_index(), ROOT / "summary_pct.csv")
    print(out.round(4).to_string())


def smoke():
    import network

    ref = SimpleNamespace(r=network)
    torch.set_num_threads(2)
    torch.manual_seed(4211)
    state = g.vit8(6).state_dict()
    for seed in SEEDS:
        a, b = [build(ref, state, seed, k).eval() for k in ("encoder32", ARMS[0])]
        assert a.state_dict().keys() == b.state_dict().keys()
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    x = (
        torch.randn(1, 2, 6, 8, 256, 256),
        torch.ones(1, 2, 6, 256, 256, dtype=torch.bool),
        torch.randn(1, 6, 19, 256, 256),
        torch.randn(1, 6, 3, 256, 256),
    )
    with torch.no_grad():
        torch.testing.assert_close(a(*x)[1], b(*x)[1])
        b.encoder.history[-1].weight.normal_(0, 0.01)
        a.load_state_dict(b.state_dict())
        old = a.encode(*x[-2:])
        new = b.encode(*x[-2:])
        zero = b.encode(x[2], torch.zeros_like(x[3]))
        for i in (0, 1):
            torch.testing.assert_close(old[i], new[i])
            assert not torch.equal(new[i], zero[i])
        raw = b.encoder.full(x[2].transpose(1, 2))[:, :, -1]
        assert torch.equal(raw, new[2]) and torch.equal(raw, zero[2])
        assert not torch.equal(old[2], new[2])
    y = b.train()(*x)[1]
    assert y.shape == (1, 256, 256) and torch.isfinite(y).all()
    y.square().mean().backward()
    for p in (b.encoder.history[-1].weight, b.readout.out.weight, b.down32[0].weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    print(
        "PASS matched initialization, raw skip, gated trunk, gradients",
        sum(p.numel() for p in b.parameters()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2, choices=range(1, 6))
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
    if args.report:
        return report()
    g.check(torch.cuda.is_available(), "Run inside a GPU allocation")
    for seed in SEEDS:
        print(seed, vit_path(cfg, seed) or "Will pretrain in new folder")
    print("PASS split checks", torch.cuda.get_device_name())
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
        report()
        if any(status):
            raise SystemExit("Check failed worker logs")


if __name__ == "__main__":
    main()
