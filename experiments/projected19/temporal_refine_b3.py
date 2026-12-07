"""Replace mean_projected by AF-style residual refinement for TS6 No-D B3.
Run from TS-SatFire-transfer, with this file in $HOME or experiments/projected19.
"""

import argparse
import fcntl
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
driver = Path.cwd() / "experiments" / "projected19"
sys.path.insert(0, str(driver if driver.is_dir() else HERE.parent))
import d19_clean as g
import projected19 as prev
from d19_clean import check, pd
import torch
from torch import nn

NAME = "boundary_b3"
SPEC = g.GRID[NAME]
MODE = "mean_refine"
T = 6


class Refine128(nn.Module):
    """AF refinement topology on the full, dense U-Net bottleneck, no AF mask."""

    def __init__(self):
        super().__init__()

        def branch(k):
            return nn.Sequential(
                nn.Conv2d(128, 16, k, padding=k // 2, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )

        self.branches = nn.ModuleList(branch(k) for k in (1, 3, 3, 3))
        self.context = branch(1)
        self.project = nn.Conv2d(80, 128, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):
        local = [b(x) for b in self.branches]
        context = self.context(x.mean((2, 3), keepdim=True))
        return x + self.project(torch.cat(local + [context.expand_as(local[0])], 1))


def build(ref, state):
    net = g.build(ref, SPEC, state, "no_d")
    with torch.random.fork_rng(devices=[]):
        net.temporal_refine = Refine128()
    net.temporal_mode = MODE
    net.aggregate_time = lambda deep: net.temporal_refine(deep.mean(2))
    check(
        not hasattr(net, "temporal_projection"), "Old temporal projection still active"
    )
    return net


def probe(ref, state):
    net = build(ref, state).eval()
    base = prev.projected(ref, SPEC, state).eval()
    for name, q in net.state_dict().items():
        if not name.startswith("temporal_refine."):
            check(
                torch.equal(q, base.state_dict()[name]),
                f"Initialization differs: {name}",
            )
    deep = torch.randn(1, 128, T, 64, 64, requires_grad=True)
    y = net.aggregate_time(deep)
    torch.testing.assert_close(y, base.aggregate_time(deep))
    opt = torch.optim.SGD(net.temporal_refine.parameters(), lr=0.01)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        net.aggregate_time(deep).square().mean().backward()
        module = net.temporal_refine
        layers = (
            [module.project]
            if i == 0
            else [b[0] for b in module.branches] + [module.context[0]]
        )
        for layer in layers:
            grad = layer.weight.grad
            check(
                grad is not None
                and torch.isfinite(grad).all()
                and grad.abs().sum() > 0,
                "Bad gradient",
            )
        opt.step()
    print(
        "PASS identity, shared weights and branch gradients. Parameters projected/refined",
        *(sum(p.numel() for p in n.parameters()) for n in (base, net)),
        flush=True,
    )


def train(ref, w, state, p, workers, device="cuda", epochs=20):
    net = build(ref, state)
    sets = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)
    with g.parallel_io(ref, sets, device, workers, 1):
        best = ref.r.fit(net, sets[0], sets[1], device, "spread", p, epochs)
        check(
            best["temporal"] == MODE and best["threshold"] == g.CUT,
            "Selection mismatch",
        )
        ref.data.freeze(p / "selection.json", best)
        f = ref.r.evaluate(net, sets[2], device, "spread", g.CUT).rename(
            columns={"date": "target_date"}
        )
    test = g.validate(f, w[w.role == "test_ba"])
    g.atomic(
        test.assign(
            ts=T,
            arm=SPEC[1],
            threshold=g.CUT,
            epoch=best["epoch"],
            temporal=MODE,
            variant="no_d",
            vit_inputs=8,
            unet_channels=19,
        ),
        p / "test.csv",
    )


def report(results, p):
    rows = []
    for mode, (f, sel) in results.items():
        for cohort, sub in [
            ("source_order", f),
            ("source_order_growth", f[f.tp + f.fn > 0]),
        ]:
            rows.append(
                dict(
                    ts=T,
                    temporal=mode,
                    epoch=sel["epoch"],
                    threshold=g.CUT,
                    cohort=cohort,
                    **prev.metrics(sub),
                )
            )
    tab = pd.DataFrame(rows)
    base = tab[tab.temporal == prev.TEMP].set_index("cohort")
    for k in ("macro_iou", "macro_f1"):
        tab["delta_" + k + "_pp"] = 100 * (tab[k] - tab.cohort.map(base[k]))
    g.atomic(tab, p / "comparison.csv")
    print(tab.to_string(index=False), flush=True)
    print("Results", p / "comparison.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    check(args.workers >= 0, "Invalid worker count")
    ref, cfg, w, state, _ = prev.sources(T)
    g.completed(cfg, w, NAME, "no_d")
    test = w[w.role == "test_ba"]
    old = prev.path(T, NAME)
    mean = g.folder(T, NAME, "no_d")
    results = {
        "mean": g.scored(mean, test, SPEC[1], "mean"),
        prev.TEMP: prev.load_result(w, NAME),
    }
    settings = prev.settings(cfg, NAME)
    saved = g.read(old / "settings.json")
    for key in (
        "seed",
        "cache",
        "stats",
        "code",
        "vit8_sha256",
        "boundary_loss",
        "eligible_mask",
        "history",
        "temporal",
        "threshold",
        "epochs",
        "mean_test_sha",
    ):
        check(saved[key] == settings[key], f"Previous run differs: {key}")
    print("TS6 projected B3 control", prev.metrics(results[prev.TEMP][0]), flush=True)
    if args.check:
        probe(ref, state)
        return
    p = g.ROOT / "reference-d19-native8-refine-fixed05-v1" / "ts6" / NAME
    p.mkdir(exist_ok=True, parents=True)
    settings.update(
        temporal=MODE,
        projection="residual_128_16_128_dense_bottleneck",
        projection_sha=g.sha(HERE),
        projected_test_sha=g.sha(old / "test.csv"),
    )
    with (p / "run.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(p / "settings.json", settings)
        if not (p / "test.csv").exists():
            check(torch.cuda.is_available(), "Training needs CUDA")
            train(ref, w, state, p, args.workers)
        results[MODE] = g.scored(p, test, SPEC[1], MODE)
        report(results, p)


if __name__ == "__main__":
    main()
