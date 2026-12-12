"""TS6 depth x gate routing pilot. Original CLS + skip64 is the saved control."""

import argparse, fcntl, random
from pathlib import Path
from types import SimpleNamespace
from step2 import g, attach, torch, nn, F

ARMS = ("skip32", "encoder32", "encoder64")


def pool(x):
    return F.avg_pool3d(x, (1, 2, 2))


def up(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class DepthPilot(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        self.experiment_arm = arm
        self.temporal_mode = "mean"
        self.propagate = arm.startswith("encoder")
        self.extra = arm.endswith("32")
        self.vit, self.readout = base.vit, base.readout
        self.encoder, self.projection = base.encoder, base.projection
        self.up128, self.up256, self.output = base.up128, base.up256, base.output
        if self.extra:
            self.down32 = nn.Sequential(
                nn.Conv3d(128, 256, 3, padding=1), nn.GroupNorm(2, 256), nn.SiLU()
            )
            self.up64 = nn.Sequential(
                nn.Conv2d(256 + 128, 128, 3, padding=1), nn.GroupNorm(2, 128), nn.SiLU()
            )

    def encode(self, u, b):
        enc = self.encoder
        full = enc.full(u.transpose(1, 2))
        h = enc.history(b.transpose(1, 2)).squeeze(2)
        high = full[:, :, -1] * (1 + h.tanh())
        # Keep past slots intact. Only the final slot receives the full-history score.
        if self.propagate:
            full = torch.cat((full[:, :, :-1], high.unsqueeze(2)), 2)
        mid = enc.mid(pool(full))
        deep = enc.deep(pool(mid))
        return deep, mid[:, :, -1], high

    def forward(self, v, valid, u, b):
        aux, features = self.vit(v, valid)
        deep, mid, high = self.encode(u, b)
        if self.extra:
            low = self.down32(pool(deep)).mean(2)
            z = self.up64(torch.cat((up(low), deep[:, :, -1]), 1))
        else:
            z = deep.mean(2)
        # Keep 4x4 ViT patches and the 64x64 additive fusion site.
        merged = z + self.projection(features)
        half = self.up128(torch.cat((up(merged), mid), 1))
        final = self.up256(torch.cat((up(half), high, aux.sigmoid()), 1))
        return aux, self.output(final)[:, 0]


def build(ref, state, arm):
    g.check(arm in ARMS, "Unexpected arm")
    base = attach(g.build(ref, g.GRID["boundary_b3"], state, "no_d"), "cls")
    return DepthPilot(base, arm)


def smoke():
    import network

    torch.set_num_threads(2)
    network.SEED = 4211
    torch.manual_seed(4211)
    ref = SimpleNamespace(r=network)
    g.configure(6)
    state = g.vit8(6).state_dict()
    x = (
        torch.randn(1, 2, 6, 8, 256, 256),
        torch.rand(1, 2, 6, 256, 256) > 0.2,
        torch.randn(1, 6, 19, 256, 256),
        torch.randn(1, 6, 3, 256, 256),
    )
    base = attach(g.build(ref, g.GRID["boundary_b3"], state, "no_d"), "cls").eval()
    with torch.no_grad():
        target = base(*x)[1]
    for arm in ARMS:
        model = build(ref, state, arm).eval()
        for k, v in base.state_dict().items():
            assert torch.equal(model.state_dict()[k], v), k
        model.train()
        y = model(*x)[1]
        assert y.shape == (1, 256, 256) and torch.isfinite(y).all()
        if arm == "encoder64":
            torch.testing.assert_close(y, target)
        if arm == "skip32":
            first = y.detach()
        if arm == "encoder32":
            torch.testing.assert_close(y, first)
        y.square().mean().backward()
        for p in [model.encoder.history[-1].weight, model.readout.out.weight] + (
            [model.down32[0].weight, model.up64[0].weight] if model.extra else []
        ):
            assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        with torch.no_grad():
            model.encoder.history[-1].weight.normal_(0, 0.01)
            a = model.encode(*x[-2:])
            z = model.encode(x[-2], torch.zeros_like(x[-1]))
            assert not torch.equal(a[2], z[2])
            for j in (0, 1):
                assert torch.equal(a[j], z[j]) == (arm == "skip32")
            other = build(ref, state, arm)
            other.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(other.eval()(*x)[1], model.eval()(*x)[1])
        print("PASS", arm, sum(p.numel() for p in model.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--arm", choices=ARMS, default="encoder32")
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
                if arm == "skip32":
                    target = pred
                elif arm == "encoder32":
                    torch.testing.assert_close(pred, target)
            print("PASS validation forward", arm)
            continue
        assert device == "cuda", "GPU required"
        path = g.ROOT / "firevibe-ts6-step3-val-v1" / str(seed) / arm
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
                    shared=g.sha(Path(__file__).with_name("step2.py")),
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
