"""TS6 B3 without CLS: change only the 256 skip in two encoder-gated arms."""

import argparse, fcntl, random, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import d19_clean as g
import torch
from torch.nn import functional as F

pd = g.pd
ROOT = g.ROOT / "firevibe-ts6-gate64-nocls-seeds-v1"
ARMS = ("encoder_only64", "encoder_skip64")
SEEDS = range(4211, 4216)
SPEC = g.GRID["boundary_b3"]
SCORES = ["macro_iou", "macro_f1", "pooled_iou", "growth_iou", "growth_f1"]
HERE = Path(__file__).resolve()


class Encoder64(torch.nn.Module):
    def __init__(self, original, gate_skip):
        super().__init__()
        self.full, self.mid, self.deep = original.full, original.mid, original.deep
        self.history = original.history
        self.gate_skip = gate_skip

    def forward(self, u, b):
        g.check(
            u.shape[1:3] == (6, 19) and b.shape == (len(u), 6, 3, *u.shape[-2:]),
            "Expected TS6 U19 B3",
        )
        full = self.full(u.transpose(1, 2))
        raw = full[:, :, -1]
        h = self.history(b.transpose(1, 2)).squeeze(2)
        gated = raw * (1 + h.tanh())
        # Only replace the latest frame. Earlier slots keep their original values.
        trunk = torch.cat((full[:, :, :-1], gated.unsqueeze(2)), 2)
        mid = self.mid(F.avg_pool3d(trunk, (1, 2, 2)))
        deep = self.deep(F.avg_pool3d(mid, (1, 2, 2)))
        return deep, mid[:, :, -1], gated if self.gate_skip else raw


def build(ref, state, seed, arm):
    g.check(arm in ARMS, "Unexpected arm")
    random.seed(seed)
    g.np.random.seed(seed)
    torch.manual_seed(seed)
    ref.r.SEED = seed
    net = g.build(ref, SPEC, state, "no_d")
    net.encoder = Encoder64(net.encoder, arm == "encoder_skip64")
    net.experiment_arm = arm
    g.check(
        not hasattr(net, "readout")
        and not hasattr(net, "fusion_gate")
        and sum(p.numel() for p in net.parameters()) == 635715,
        "Unexpected architecture",
    )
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
    old = g.ROOT / "firevibe-ts6-seeds-v1" / str(seed)
    meta = old / "firevibe" / "settings.json"
    info = g.read(meta) if meta.exists() else {}
    if seed == 4211 and info.get("reused", True):
        ck = g.vit_dir() / "best.pt"
        g.check(
            g.sha(ck) == g.read(ck.parent / "selection.json")["sha256"],
            "Pilot ViT mismatch",
        )
        return ck
    p = old / "ts6" / "vit8"
    digest = g.sha(p / "best.pt")
    g.check(digest == info.get("vit_sha", digest), "Different ViT than original")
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
        meta = dict(
            cfg,
            seed=seed,
            ts=6,
            arm=arm,
            epochs=20,
            threshold=0.5,
            vit=g.sha(ck),
            windows=g.sha(g.SRC[6] / "spread_windows.csv"),
            scripts=[g.sha(Path(f)) for f in (HERE, g.__file__)],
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
    frames = []
    for seed in SEEDS:
        hashes = set()
        for arm in ARMS:
            p = ROOT / str(seed) / arm
            if not (p / "metrics.csv").exists():
                continue
            t = pd.read_csv(p / "metrics.csv")
            g.check(
                t.seed.eq(seed).all()
                and t.arm.eq(arm).all()
                and t.split.tolist() == ["val", "test_ba"],
                "Invalid metrics",
            )
            hashes.add(g.read(p / "settings.json")["vit"])
            frames.append(t)
        g.check(len(hashes) <= 1, "Different ViT within seed")
    print("Complete", len(frames), "/ 10")
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    g.atomic(df, ROOT / "per_seed.csv")
    pct = df[["seed", "arm", "split", "epoch"]].copy()
    pct[SCORES] = df[SCORES] * 100
    out = pct.groupby(["split", "arm"])[SCORES].agg(["mean", "std"])
    out.columns = ["_".join(k) for k in out.columns]
    out["n"] = pct.groupby(["split", "arm"]).size()
    g.atomic(out.reset_index(), ROOT / "summary_pct.csv")
    print(out.round(4).to_string())
    a, b = [pct[pct.arm == arm].set_index(["split", "seed"])[SCORES] for arm in ARMS]
    delta = (b - a).dropna().reset_index()
    g.atomic(delta, ROOT / "paired_delta_pp.csv")
    if len(delta):
        print("Encoder + Skip minus Encoder Only (pp)")
        print(delta.groupby("split")[SCORES].mean().round(4).to_string())


def smoke():
    import network

    ref = SimpleNamespace(r=network)
    torch.set_num_threads(2)
    torch.manual_seed(4211)
    state = g.vit8(6).state_dict()
    prior = None
    for seed in SEEDS:
        a, b = [build(ref, state, seed, k).eval() for k in ARMS]
        orig = g.build(ref, SPEC, state, "no_d").eval()
        for model in (a, b):
            assert model.state_dict().keys() == orig.state_dict().keys()
            assert all(
                torch.equal(v, model.state_dict()[k])
                for k, v in orig.state_dict().items()
            )
        w = a.encoder.full[0].weight
        assert prior is None or not torch.equal(w, prior)
        prior = w.detach().clone()
    x = (
        torch.randn(1, 2, 6, 8, 256, 256),
        torch.ones(1, 2, 6, 256, 256, dtype=torch.bool),
        torch.randn(1, 6, 19, 256, 256),
        torch.randn(1, 6, 3, 256, 256),
    )
    with torch.no_grad():
        y0 = orig(*x)[1]
        for net in (a, b):
            torch.testing.assert_close(net(*x)[1], y0)
        a.encoder.history[-1].weight.normal_(0, 0.01)
        b.load_state_dict(a.state_dict())
        full = a.encoder.full(x[2].transpose(1, 2))
        raw = full[:, :, -1]
        gated = raw * (1 + a.encoder.history(x[3].transpose(1, 2)).squeeze(2).tanh())
        assert not torch.equal(raw, gated)
        trunk = full.clone()
        trunk[:, :, -1] = gated
        mid = a.encoder.mid(F.avg_pool3d(trunk, (1, 2, 2)))
        deep = a.encoder.deep(F.avg_pool3d(mid, (1, 2, 2)))
        assert deep.shape[-2:] == (64, 64)
        for net, skip in [(a, raw), (b, gated)]:
            d, m, h = net.encoder(*x[-2:])
            for got, expected in zip((d, m, h), (deep, mid[:, :, -1], skip)):
                torch.testing.assert_close(got, expected)
            assert not torch.equal(d, net.encoder(x[2], torch.zeros_like(x[3]))[0])
    for net in (a, b):
        y = net.train()(*x)[1]
        assert y.shape == (1, 256, 256) and torch.isfinite(y).all()
        y.square().mean().backward()
        grad = net.encoder.history[-1].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        print(
            "PASS",
            net.experiment_arm,
            "635715 parameters, matched seeds, route and gradients",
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
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.report:
        return report()
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    if args.worker:
        seed, arm = args.worker
        g.check(int(seed) in SEEDS and arm in ARMS, "Bad worker")
        return run(ref, cfg, w, int(seed), arm, args.workers)
    g.check(torch.cuda.is_available(), "Run inside a GPU allocation")
    for seed in SEEDS:
        print(seed, vit_path(cfg, seed))
    print("PASS split checks", torch.cuda.get_device_name())
    if not args.run:
        return

    def launch(pair):
        seed, arm = pair
        if (ROOT / str(seed) / arm / "metrics.csv").is_file():
            print("Already complete", seed, arm, flush=True)
            return 0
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
