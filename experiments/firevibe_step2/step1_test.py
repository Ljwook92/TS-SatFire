"""FireViBE TS6 checkpoint evaluation."""

import argparse, fcntl, random, sys
from pathlib import Path
from types import SimpleNamespace
import d19_clean as g
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("local", "mean", "cls")


class Global(nn.Module):
    """One learned CLS-style query, four heads. Keys/values use identity projections."""

    def __init__(self, arm):
        super().__init__()
        self.out = nn.Linear(32, 32, bias=False)
        nn.init.zeros_(self.out.weight)
        if arm == "cls":
            self.query = nn.Parameter(torch.randn(4, 8))

    def forward(self, z, valid):
        x = z[:, -1]
        m = valid[:, -1].flatten(1)[:, None, :]
        v = F.layer_norm(x, (32,)).reshape(len(x), -1, 4, 8).transpose(1, 2)
        v = v.masked_fill(~m[..., None], 0.0)
        if hasattr(self, "query"):
            scores = (v * self.query[:, None, :]).sum(-1) / (8**0.5)
            weights = (
                scores.masked_fill(~m, torch.finfo(scores.dtype).min).softmax(-1) * m
            )
        else:
            weights = m.to(v.dtype) / m.sum(-1, keepdim=True).clamp_min(1)
        context = (weights[..., None] * v).sum(-2).reshape(len(x), 32)
        y = x + self.out(context)[:, None, None, :] * valid[:, -1, ..., None]
        return torch.cat((z[:, :-1], y[:, None]), 1)


def attach(net, arm):
    if arm != "local":
        net.readout = Global(arm)

        # Shared AF/BA weights, separate summaries. This runs before AF refinement.
        def inject(block, inputs, output):
            return net.readout(output, inputs[1])

        net.vit.blocks[-1].register_forward_hook(inject)
    return net


def smoke():
    import network

    torch.set_num_threads(2)
    torch.manual_seed(4211)
    g.configure(6)
    network.SEED = 4211
    ref = SimpleNamespace(r=network)
    net = g.build(ref, g.GRID["boundary_b3"], g.vit8(6).state_dict(), "no_d")
    x = [
        torch.randn(1, 2, 6, 8, 256, 256),
        torch.rand(1, 2, 6, 256, 256) > 0.2,
        torch.randn(1, 6, 19, 256, 256),
        torch.randn(1, 6, 3, 256, 256),
    ]
    net.eval()
    with torch.no_grad():
        base = net(*x)
    for a in ARMS:
        torch.manual_seed(4211)
        model = attach(
            g.build(ref, g.GRID["boundary_b3"], net.vit.state_dict(), "no_d"), a
        )
        model.eval()
        with torch.no_grad():
            for y, t in zip(model(*x), base):
                torch.testing.assert_close(y, t, rtol=0, atol=0)
        print(a, sum(p.numel() for p in model.parameters()), "identity OK")
        if a == "local":
            continue
        model.train()
        for step in range(2):
            model.zero_grad()
            y = model(*x)[1]
            y.square().mean().backward()
            for p in model.readout.parameters():
                assert torch.isfinite(p.grad).all() and (
                    step == 0 or p.grad.abs().max() > 0
                )
            with torch.no_grad():
                model.readout.out.weight.add_(torch.eye(32) * 0.01)
        z = torch.randn(2, 6, 8, 8, 32)
        m = torch.ones(z.shape[:-1], dtype=torch.bool)
        m[0] = False
        m[1, -1, 0, 0] = False
        r = model.readout(z, m)
        assert torch.equal(r[~m], z[~m]) and torch.isfinite(r).all()
        z[1, -1, 0, 0] += 30
        assert torch.equal(r[m], model.readout(z, m)[m])
        z[1, -1, 1, 1, 0] += 30
        assert not torch.equal(r[1, -1, -1, -1], model.readout(z, m)[1, -1, -1, -1])
        print("gradient, mask, distant dependency OK")


def main():
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    root = g.ROOT / "firevibe-ts6-global-val-v1" / "4211"
    ref.r.SEED = 4211
    spec = g.GRID["boundary_b3"]
    ck = g.vit_dir() / "best.pt"
    g.check(g.read(ck.parent / "selection.json")["sha256"] == g.sha(ck), "Wrong ViT")
    state = ref.r.load(ck)["model"]
    data = g.datasets(ref, w, g.CACHE, spec, "no_d", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for arm in ARMS:
        p = root / arm
        settings = g.read(p / "settings.json")
        expected = dict(
            arm=arm,
            ts=6,
            threshold=0.5,
            vit=g.sha(ck),
            windows=g.sha(g.SRC[6] / "spread_windows.csv"),
        )
        g.check(
            all(settings[k] == v for k, v in expected.items()), f"Wrong settings {arm}"
        )
        b = ref.r.load(p / "best.pt")
        g.check(
            (b["ts"], b["stage"], b["temporal"], b["threshold"])
            == (6, "spread", "mean", 0.5),
            "Wrong checkpoint",
        )
        net = attach(g.build(ref, spec, state, "no_d"), arm)
        net.load_state_dict(b["model"], strict=True)
        models[arm] = (net.eval(), b["epoch"], g.sha(p / "best.pt"))
        print(arm, "loaded epoch", b["epoch"], device, flush=True)
    test = w[w.role == "test_ba"]
    g.check(
        (
            test.event.nunique(),
            len(test),
            int(test.nan_zero_positives.sum()),
            int((test.nan_zero_positives > 0).sum()),
        )
        == (24, 710, 43926, 534),
        "Unexpected test set",
    )
    with g.parallel_io(ref, data, device, args.workers, 1), torch.no_grad():

        def evaluate(net, index, windows):
            raw = ref.r.evaluate(net.to(device), data[index], device, "spread", 0.5)
            return g.validate(raw.rename(columns={"date": "target_date"}), windows)

        for arm, (net, epoch, h) in models.items():
            f = evaluate(net, 1, w[w.role == "val"])
            old = g.pd.read_csv(root / arm / "comparison.csv").set_index("cohort")
            for cohort, q in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
                m = ref.r.summarize(q)
                g.check(
                    epoch == old.loc[cohort, "epoch"]
                    and all(
                        abs(m[k] - old.loc[cohort, k]) < 1e-4
                        for k in ("macro_iou", "macro_f1")
                    ),
                    f"Validation mismatch {arm} {cohort}: {m}",
                )
            print("PASS val", arm, ref.r.summarize(f), flush=True)
        if not args.test:
            return
        base = g.ROOT / "firevibe-ts6-global-test-v1" / "4211"
        base.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=base, prefix="eval-"))
        print("Output", out, flush=True)
        rows = []
        for arm, (net, epoch, h) in models.items():
            f = evaluate(net, 2, test)
            g.atomic(f, out / (arm + ".csv"))
            for cohort, q in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
                m = ref.r.summarize(q)
                rows.append(
                    dict(
                        arm=arm,
                        cohort=cohort,
                        epoch=epoch,
                        **m,
                        pooled_iou=m["tp"] / (m["tp"] + m["fp"] + m["fn"]),
                        sha256=h,
                    )
                )
            print("Finished", arm, flush=True)
        df = g.pd.DataFrame(rows)
        g.atomic(df, out / "comparison.csv")
        print(df.drop(columns="sha256").to_string(index=False))
        print("Results", out / "comparison.csv")


if __name__ == "__main__":
    main()
