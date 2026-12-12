"""FireViBE TS6 validation pilot. No test inference."""

import argparse, fcntl, random, sys
from pathlib import Path
from types import SimpleNamespace
import d19_clean as g
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("local_both", "cls_mid", "cls_both")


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


class GatedSkips(nn.Module):
    """Keep the 3D trunk unchanged. Gate only the final-time skip tensors."""

    def __init__(self, enc, both):
        super().__init__()
        self.full, self.mid, self.deep = enc.full, enc.mid, enc.deep
        self.shared = enc.history[0]
        self.high_gate = enc.history[1] if both else None
        self.mid_gate = nn.Conv3d(16, 64, (6, 1, 1))
        nn.init.zeros_(self.mid_gate.weight)
        nn.init.zeros_(self.mid_gate.bias)

    def forward(self, u, b):
        assert u.shape[1:3] == (6, 19) and b.shape == (len(u), 6, 3, *u.shape[-2:])
        full = self.full(u.transpose(1, 2))
        mid = self.mid(F.avg_pool3d(full, (1, 2, 2)))
        deep = self.deep(F.avg_pool3d(mid, (1, 2, 2)))
        history = self.shared(b.transpose(1, 2))
        score = self.mid_gate(F.avg_pool3d(history, (1, 2, 2))).squeeze(2)
        middle = mid[:, :, -1] * (1 + score.tanh())
        high = full[:, :, -1]
        if self.high_gate is not None:
            high = high * (1 + self.high_gate(history).squeeze(2).tanh())
        return deep, middle, high


def build(ref, state, arm):
    assert arm in ARMS
    net = g.build(ref, g.GRID["boundary_b3"], state, "no_d")
    # Attach CLS before creating the new head to preserve the pilot query.
    if arm.startswith("cls"):
        net = attach(net, "cls")
    net.encoder = GatedSkips(net.encoder, arm.endswith("both"))
    net.experiment_arm = arm
    return net


def smoke():
    import network

    torch.set_num_threads(2)
    torch.manual_seed(4211)
    g.configure(6)
    network.SEED = 4211
    ref = SimpleNamespace(r=network)
    state = g.vit8(6).state_dict()
    x = [
        torch.randn(1, 2, 6, 8, 256, 256),
        torch.rand(1, 2, 6, 256, 256) > 0.2,
        torch.randn(1, 6, 19, 256, 256),
        torch.randn(1, 6, 3, 256, 256),
    ]
    base = attach(g.build(ref, g.GRID["boundary_b3"], state, "no_d"), "cls").eval()
    with torch.no_grad():
        target = base(*x)
    for arm in ARMS:
        model = build(ref, state, arm).eval()
        assert hasattr(model, "readout") == arm.startswith("cls")
        if hasattr(model, "readout"):
            assert torch.equal(model.readout.query, base.readout.query)
        enc = model.encoder
        assert (enc.high_gate is not None) == arm.endswith("both")
        with torch.no_grad():
            for y, t in zip(model(*x), target):
                torch.testing.assert_close(y, t, rtol=0, atol=0)
        model.train()
        for step in range(2):
            model.zero_grad()
            model(*x)[1].square().mean().backward()
            for name, p in model.named_parameters():
                if any(
                    k in name
                    for k in ("mid_gate", "high_gate", "readout", "encoder.shared")
                ):
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    if step or "gate" in name:
                        assert p.grad.abs().max() > 0, name
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-0.01)
        with torch.no_grad():
            u, b = x[-2:]
            a = enc(u, b)
            z = enc(u, torch.zeros_like(b))
            assert torch.equal(a[0], z[0]) and not torch.equal(a[1], z[1])
            assert torch.equal(a[2], z[2]) == (arm == "cls_mid")
            clone = build(ref, state, arm)
            clone.load_state_dict(model.state_dict(), strict=True)
        print(
            "PASS",
            arm,
            sum(p.numel() for p in model.parameters()),
            "identity, gradients, gate routing, reload",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--arm", choices=ARMS, default="cls_both")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    g.configure(6)
    ref, cfg = g.preflight()
    w = g.load_windows(6, ref.d.dates)
    val = w[w.role == "val"]
    assert (
        val.event.nunique() == 13
        and len(val) == 200
        and (val.nan_zero_positives > 0).sum() == 141
    )
    ck = g.vit_dir() / "best.pt"
    assert g.read(ck.parent / "selection.json")["sha256"] == g.sha(ck)
    state = ref.r.load(ck)["model"]
    seed = 4211
    ref.r.SEED = seed
    spec = g.GRID["boundary_b3"]
    data = g.datasets(ref, w, g.CACHE, spec, "no_d", None)[:2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for arm in ARMS if args.check else [args.arm]:
        random.seed(seed)
        g.np.random.seed(seed)
        torch.manual_seed(seed)
        model = build(ref, state, arm)
        print(arm, device, "parameters", sum(p.numel() for p in model.parameters()))
        if args.check:
            model.to(device).eval()
            with torch.no_grad():
                batch = ref.r.move(
                    torch.utils.data.default_collate([data[1][0]]), device
                )
                pred = model(*(batch[k] for k in ("v", "valid", "u", "boundary")))[1]
                assert torch.isfinite(pred).all()
                if arm == ARMS[0]:
                    target = pred
                else:
                    torch.testing.assert_close(pred, target)
            print("PASS validation forward and initial equivalence", arm)
            continue
        assert device == "cuda", "GPU required"
        path = g.ROOT / "firevibe-ts6-step2-val-v1" / str(seed) / arm
        path.mkdir(parents=True, exist_ok=True)
        with (path / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ref.data.freeze(
                path / "settings.json",
                dict(
                    cfg,
                    arm=arm,
                    ts=6,
                    epochs=20,
                    threshold=0.5,
                    vit=g.sha(ck),
                    windows=g.sha(g.SRC[6] / "spread_windows.csv"),
                    program=g.sha(Path(__file__)),
                    driver=g.sha(Path(g.__file__)),
                ),
            )
            if (
                (path / "comparison.csv").is_file()
                and (path / "best.pt").is_file()
                and (path / "validation.csv").is_file()
            ):
                print("Already completed", arm)
                continue
            with g.parallel_io(ref, data, device, args.workers, 1):
                best = ref.r.fit(model, *data, device, "spread", path, 20)
                assert best["threshold"] == 0.5 and best["temporal"] == "mean"
                f = ref.r.evaluate(model, data[1], device, "spread", 0.5).rename(
                    columns={"date": "target_date"}
                )
            f = g.validate(f, val)
            g.atomic(f, path / "validation.csv")
            rows = []
            for cohort, frame in [("all", f), ("growth", f[f.tp + f.fn > 0])]:
                d = ref.r.summarize(frame)
                rows.append(
                    dict(
                        arm=arm,
                        cohort=cohort,
                        epoch=best["epoch"],
                        **d,
                        pooled_iou=d["tp"] / (d["tp"] + d["fp"] + d["fn"])
                    )
                )
            df = g.pd.DataFrame(rows)
            g.atomic(df, path / "comparison.csv")
            print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
