"""Matched spread-only pairs. Use the frozen No D cache and the original Swin implementation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import d19_clean as g
from d19_clean import check, np, pd
import projected19 as prior
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve()
LEGACY = HERE.parents[2] / "legacy"
sys.path.insert(0, str(LEGACY))
ARMS = ("baseline", "gate_only")
SEED = 4211


class Spread(nn.Module):
    def __init__(self, kind, t, gated, size=256):
        super().__init__()
        from network import conv

        self.kind, self.t = kind, t
        if kind == "swin":
            from spatial_models.swinunetr.swinunetr import SwinUNETR

            width = 36
            self.base = SwinUNETR(
                image_size=(t, size, size),
                patch_size=(1, 2, 2),
                window_size=(t, 4, 4),
                in_channels=27,
                out_channels=2,
                depths=(2, 2, 2, 2),
                num_heads=(3,) * 4,
                feature_size=width,
                norm_name="batch",
                drop_rate=0.0,
                attn_drop_rate=0.0,
                drop_path_rate=0.0,
                attn_version="v1",
                normalize=True,
                use_checkpoint=False,
                spatial_dims=3,
            )
        else:
            check(kind == "unet", "Unknown backbone")
            width = 32
            self.full = conv(19, 32, 3)
            self.mid = conv(32, 64, 3)
            self.deep = conv(64, 128, 3)
            self.up128 = conv(192, 64, 2)
            self.up256 = conv(96, 32, 2)
            self.output = nn.Conv2d(32, 1, 1)
        # Append after every common layer so paired initializations are identical.
        self.history = None
        if gated:
            self.history = nn.Sequential(
                conv(3, 16, 3), nn.Conv3d(16, width, (t, 1, 1))
            )
            nn.init.zeros_(self.history[-1].weight)
            nn.init.zeros_(self.history[-1].bias)

    def forward(self, v, valid, u, b=None):
        check(u.shape[1:3] == (self.t, 19), "Wrong U-Net inputs")
        scale = None
        if self.history is not None:
            check(
                b is not None and b.shape == (*u.shape[:2], 3, *u.shape[-2:]),
                "Missing B3",
            )
            scale = 1 + self.history(b.transpose(1, 2)).tanh()
        if self.kind == "swin":
            # Daily VIIRS observations only. Never pass the AF/BA targets or predictions.
            x = torch.cat([v[:, 0], u], 2).transpose(1, 2).contiguous()
            if scale is None:
                raw = self.base(x)
            else:
                # enc0 feeds only decoder1. Share the history scale across input times.
                hook = self.base.encoder1.register_forward_hook(
                    lambda _, args, s: s * scale
                )
                try:
                    raw = self.base(x)
                finally:
                    hook.remove()
            return None, raw[:, 1].float().mean(1)

        def up(x):
            return F.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            )

        hi = self.full(u.transpose(1, 2))
        mid = self.mid(F.avg_pool3d(hi, (1, 2, 2)))
        deep = self.deep(F.avg_pool3d(mid, (1, 2, 2))).mean(2)
        skip = hi[:, :, -1]
        if scale is not None:
            skip = skip * scale.squeeze(2)
        half = self.up128(torch.cat([up(deep), mid[:, :, -1]], 1))
        return (
            None,
            self.output(self.up256(torch.cat([up(half), skip], 1)))[:, 0].float(),
        )


def build(kind, t, arm, size=256):
    torch.manual_seed(SEED)
    return Spread(kind, t, arm == "gate_only", size)


def probe(ref, w, kind, t):
    sets = g.datasets(ref, w, g.CACHE, g.GRID["boundary_b3"], "no_d", None)
    sample = sets[0][0]

    def tile(k):
        return torch.as_tensor(sample[k][..., :64, :64].copy()).unsqueeze(0)

    v, u, b = map(tile, ("v", "u", "boundary"))
    a = build(kind, t, "baseline", 64).eval()
    c = build(kind, t, "gate_only", 64).eval()
    for k, val in a.state_dict().items():
        check(torch.equal(val, c.state_dict()[k]), f"Unmatched initialization {k}")
    with torch.no_grad():
        z = a(v, None, u)[1]
        if kind == "unet":
            check(torch.equal(z, a(None, None, u)[1]), "Unexpected VIIRS dependency")
    out = c(v, None, u, b)[1]
    torch.testing.assert_close(z, out)
    check(out.shape == (1, 64, 64), "Wrong output")
    loss = ref.r.segmentation_loss(
        out, torch.zeros_like(out), torch.ones_like(out, dtype=torch.bool)
    )
    loss.backward()
    grad = c.history[-1].weight.grad
    check(
        grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0,
        "No gate gradient",
    )
    print(
        f"PASS TS{t} {kind} CPU 64x64: identity and gradient. Parameters",
        *[sum(p.numel() for p in m.parameters()) for m in (a, c)],
        flush=True,
    )


def step(r, model, batch, device, opt):
    x = r.move(batch, device)
    opt.zero_grad(set_to_none=True)
    _, pred = r.infer(model, x, "spread")
    loss = r.segmentation_loss(pred, x["new"], x["eligible"])
    check(torch.isfinite(loss), "Nonfinite loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.item()


def fit(ref, w, kind, t, arm, p, workers, device="cuda", epochs=20):
    r = ref.r
    spec = g.GRID["boundary_b3" if arm == "gate_only" else "no_gates"]
    sets = g.datasets(ref, w, g.CACHE, spec, "no_d", None)
    train, val, test = sets
    model = build(kind, t, arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    print(
        kind,
        t,
        arm,
        "parameters",
        sum(x.numel() for x in model.parameters()),
        flush=True,
    )
    last = p / "last.pt"
    history = []
    if last.exists():
        ck = r.load(last)
        check(ck["id"] == (kind, t, arm), "Checkpoint mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        del ck
        print("Resuming after", len(history), flush=True)
    with g.parallel_io(ref, sets, device, workers, 1):
        for epoch in range(len(history) + 1, epochs + 1):
            start = time.monotonic()
            model.train()
            total = 0.0
            for idx, batch in enumerate(r.loader(train, epoch), 1):
                total += step(r, model, batch, device, opt)
                if idx == 1 or idx % 250 == 0:
                    print(
                        f"TS{t} {arm} epoch {epoch} step {idx}/{len(train)}", flush=True
                    )
            iou, cut = r.evaluate(model, val, device, "spread", None)
            check(cut == 0.5 and np.isfinite(iou), "Unexpected validation result")
            row = dict(
                epoch=epoch,
                loss=total / len(train),
                macro_iou=iou,
                threshold=cut,
                seconds=round(time.monotonic() - start, 1),
            )
            if device == "cuda":
                row["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if iou > max((s["macro_iou"] for s in history), default=-1):
                r.save(dict(model=model.state_dict(), row=row), p / "best.pt")
            history.append(row)
            r.save(
                dict(
                    id=(kind, t, arm),
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), p / "history.csv")
            print(f"TS{t} {arm}", row, flush=True)
        best = r.load(p / "best.pt")
        check(
            best["row"] == max(history, key=lambda s: s["macro_iou"]),
            "Invalid selection",
        )
        model.load_state_dict(best["model"])
        f = r.evaluate(model, test, device, "spread", 0.5).rename(
            columns={"date": "target_date"}
        )
        f = g.validate(f, w[w.role == "test_ba"])
        g.atomic(f, p / "test.csv")
        ref.data.freeze(p / "selection.json", best["row"])
        print(
            "Completed",
            t,
            kind,
            arm,
            best["row"]["epoch"],
            prior.metrics(f),
            flush=True,
        )


def sources(t):
    g.configure(t)
    ref, cfg = g.preflight()
    w = g.load_windows(t, ref.d.dates)
    flags = prior.audit(w, t)
    check(w[w.role == "test_ba"].event.nunique() == 24, "Missing fires")
    check(
        [s.split()[-1] for s in ref.d.B_NAMES]
        == ["distance_km", "recent_distance_km", "new_record"],
        "B3 mismatch",
    )
    cfg.update(
        script=g.sha(HERE),
        engine=g.sha(Path(g.__file__)),
        windows=g.sha(g.SRC[t] / "spread_windows.csv"),
        epochs=20,
        lr=1e-4,
        threshold=0.5,
        ts=t,
        torch=str(torch.__version__),
    )
    return ref, w, flags, cfg


def report(p, w, flags, kind, t):
    rows, events = [], []
    for arm in ARMS:
        sub = p / arm
        sel = g.read(sub / "selection.json")
        h = g.frame(sub / "history.csv")
        check(
            len(h) == 20
            and h.threshold.eq(0.5).all()
            and sel["threshold"] == 0.5
            and sel["epoch"] == h.loc[h.macro_iou.idxmax(), "epoch"],
            "Wrong validation selection",
        )
        f = g.validate(g.frame(sub / "test.csv"), w[w.role == "test_ba"])
        x = f.merge(flags, on=g.KEY, how="left", validate="one_to_one")
        check(not x.selected_all_nan.isna().any(), "Unmatched windows")
        for cohort, z in [
            ("source_order", x),
            ("source_order_growth", x[x.tp + x.fn > 0]),
            ("lead_1day", x[x.lead_days == 1]),
            ("selected_finite", x[~x.selected_all_nan]),
        ]:
            key = dict(
                ts=t,
                backbone=kind,
                arm=arm,
                cohort=cohort,
                epoch=sel["epoch"],
                threshold=0.5,
            )
            rows.append(dict(**key, **prior.metrics(z)))
            for e, group in z.groupby("event"):
                events.append(dict(**key, event=e, **prior.metrics(group)))
    df = pd.DataFrame(rows)
    for name in ("macro_iou", "macro_f1"):
        base = df[df.arm == "baseline"].set_index("cohort")[name]
        df["delta_" + name + "_pp"] = 100 * (df[name] - df.cohort.map(base))
    g.atomic(pd.DataFrame(events), p / "events.csv")
    g.atomic(df, p / "comparison.csv")
    print(df.to_string(index=False), flush=True)
    print("Results", p / "comparison.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", choices=["swin", "unet"], default="swin")
    ap.add_argument("--ts", nargs="+", type=int, choices=[2, 4, 6], default=[6])
    ap.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    ap.add_argument("--workers", type=int, default=2)
    opt = ap.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--report", action="store_true")
    opt.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    check(args.workers >= 0, "Invalid worker count")
    kind = args.backbone
    for t in dict.fromkeys(args.ts):
        ref, w, flags, cfg = sources(t)
        p = g.ROOT / f"transfer-{kind}-b3-fixed05-v1" / f"ts{t}"
        print(
            kind,
            "TS",
            t,
            "train/val/test",
            g.COUNTS[t],
            "target pixels",
            int(w[w.role == "test_ba"].nan_zero_positives.sum()),
            flush=True,
        )
        if kind == "swin":
            cfg["swin"] = {
                q.name: g.sha(q)
                for q in sorted((LEGACY / "spatial_models/swinunetr").glob("*.py"))
            }
            check(
                "swinunetr.py" in cfg["swin"],
                "Run from the GitHub checkout with legacy/",
            )
        if args.check:
            probe(ref, w, kind, t)
            continue
        if args.report:
            report(p, w, flags, kind, t)
            continue
        check(torch.cuda.is_available(), "CUDA required")
        p.mkdir(exist_ok=True, parents=True)
        if args.worker:
            arm = args.worker
            sub = p / arm
            sub.mkdir(exist_ok=True)
            with (sub / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                ref.data.freeze(
                    sub / "settings.json", dict(**cfg, backbone=kind, arm=arm)
                )
                if not (sub / "selection.json").exists():
                    fit(ref, w, kind, t, arm, sub, args.workers)
                else:
                    print("Reuse", sub)
            continue

        def launch(arm):
            log = p / f"{arm}.log"
            print("Starting", t, kind, arm, log, flush=True)
            cmd = [
                sys.executable,
                "-u",
                str(HERE),
                "--ts",
                str(t),
                "--backbone",
                kind,
                "--worker",
                arm,
                "--workers",
                str(args.workers),
            ]
            with log.open("a") as out:
                status = subprocess.run(
                    cmd, stdout=out, stderr=subprocess.STDOUT
                ).returncode
            check(
                status == 0,
                f"{arm} failed. Inspect {log}. For OOM rerun with --jobs 1.",
            )
            print("Finished", t, kind, arm, flush=True)

        with (p / "schedule.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(launch, ARMS))
            report(p, w, flags, kind, t)


if __name__ == "__main__":
    main()
