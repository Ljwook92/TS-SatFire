"""Matched no-ViT control for projected19/TS6 boundary_b3. Run from this checkout.
python -u experiments/projected19/unet27_projected.py --ts 6 --check
python -u experiments/projected19/unet27_projected.py --ts 6 --workers 2
The optional --peaks adds the four cached thermal maxima to the 27 daily channels.
"""

import argparse
import fcntl
from pathlib import Path

import d19_clean as g
from d19_clean import check, pd
import projected19 as prior
import torch
from torch import nn
import torch.nn.functional as F

ARM = "boundary_b3"
SPEC = g.GRID[ARM]
HERE = Path(__file__).resolve()


class Direct(nn.Module):
    def __init__(self, r, t, peaks=False):
        super().__init__()
        self.t, self.peaks = t, peaks
        # Reproduce the original random initialization for all common tensors.
        # The template only needs a length. No FireViT or trained weights are loaded.
        torch.manual_seed(r.SEED)
        placeholder = nn.Identity()
        placeholder.length = t
        template = r.SpreadUNet(placeholder, temporal_mode="mean", fusion="sum")
        self.encoder = template.encoder
        self.up128, self.up256, self.output = (
            template.up128,
            template.up256,
            template.output,
        )
        first, last = self.encoder.full[0], self.up256[0]
        check(
            first.in_channels == 24 and last.in_channels == 98,
            "Unexpected reference U-Net",
        )
        # Keep the 19 environmental kernels. Initialize only the new satellite inputs.
        channels = 31 if peaks else 27
        extra = nn.Conv3d(channels, 32, 3, padding=1).weight.detach()[:, 19:]
        first.weight = nn.Parameter(
            torch.cat([first.weight.detach()[:, :19], extra], 1)
        )
        first.in_channels = channels
        # Remove the two AF/BA probability slots at the end of the decoder.
        last.weight = nn.Parameter(last.weight.detach()[:, :96].clone())
        last.in_channels = 96
        self.temporal_projection = nn.Conv2d(128, 128, 1, bias=False)
        nn.init.eye_(self.temporal_projection.weight[:, :, 0, 0])

    def forward(self, v, valid, u, b=None):
        check(
            u.shape[1:3] == (self.t, 19) and v.shape[1:4] == (2, self.t, 8),
            "Wrong satellite/environment layout",
        )
        if hasattr(self.encoder, "history"):
            check(b is not None and b.shape[1:3] == (self.t, 3), "B3 missing")
        parts = [u, v[:, 0]]
        if self.peaks:
            parts.append(v[:, 1, :, [3, 4, 6, 7]])
        enc = self.encoder
        hi = enc.full(torch.cat(parts, 2).transpose(1, 2))
        mid = enc.mid(F.avg_pool3d(hi, (1, 2, 2)))
        deep = enc.deep(F.avg_pool3d(mid, (1, 2, 2)))
        bottleneck = self.temporal_projection(deep.mean(2))
        skip = hi[:, :, -1]
        if hasattr(enc, "history"):
            gate = enc.history(b.transpose(1, 2)).squeeze(2)
            skip = skip * (1 + gate.tanh())

        def up(x):
            return F.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=False
            )

        half = self.up128(torch.cat([up(bottleneck), mid[:, :, -1]], 1))
        high = self.up256(torch.cat([up(half), skip], 1))
        return None, self.output(high)[:, 0]


def terms(r, net, x):
    _, pred = net(x["v"], x["valid"], x["u"], x.get("boundary"))
    return (
        r.segmentation_loss(pred, x["new"], x["eligible"]),
        r.boundary_loss(pred, x["owner"], x["new"]),
    )


def probe(ref, w, peaks):
    r = ref.r
    net = Direct(r, g.TS, peaks).eval()
    check(
        not hasattr(net, "vit") and not hasattr(net, "projection"),
        "Unexpected ViT path",
    )
    torch.testing.assert_close(
        net.temporal_projection.weight[:, :, 0, 0], torch.eye(128)
    )
    data = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)[0]
    x = next(iter(r.loader(data)))
    seg, edge = terms(r, net, x)
    check(torch.isfinite(seg + edge), "Nonfinite loss")
    (seg + edge).backward()
    for layer in (
        net.encoder.history[-1],
        net.temporal_projection,
        net.encoder.full[0],
    ):
        grad = layer.weight.grad
        check(
            grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0,
            "Missing gradient",
        )
    check(net.encoder.full[0].weight.grad[:, 19:].abs().sum() > 0, "Disconnected VIIRS")
    print(
        "PASS 256x256 CPU forward/backward | parameters",
        sum(p.numel() for p in net.parameters()),
        "spread",
        seg.item(),
        "boundary",
        edge.item(),
        flush=True,
    )


def train(ref, w, dest, peaks, workers, device="cuda", epochs=20):
    r = ref.r
    sets = g.datasets(ref, w, g.CACHE, SPEC, "no_d", None)
    model = Direct(r, g.TS, peaks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    history = []
    last = dest / "last.pt"
    if last.exists():
        ck = r.load(last)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        print("Resuming after", len(history), flush=True)
    with g.parallel_io(ref, sets, device, workers, 1):
        for epoch in range(len(history) + 1, epochs + 1):
            model.train()
            totals = torch.zeros(2, device=device)
            for i, batch in enumerate(r.loader(sets[0], epoch), 1):
                x = r.move(batch, device)
                opt.zero_grad(set_to_none=True)
                seg, edge = terms(r, model, x)
                loss = seg + edge
                check(torch.isfinite(loss), "Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                totals += torch.stack([seg.detach(), edge.detach()])
                if i == 1 or i % 250 == 0:
                    print(f"TS{g.TS} epoch {epoch} step {i}/{len(sets[0])}", flush=True)
            a, b = (totals / len(sets[0])).tolist()
            score, cut = r.evaluate(model, sets[1], device, "spread", None)
            check(cut == 0.5 and g.np.isfinite(score), "Invalid validation")
            row = dict(
                epoch=epoch,
                loss=a + b,
                spread_loss=a,
                boundary_loss=b,
                macro_iou=score,
                threshold=cut,
            )
            if score > max((h["macro_iou"] for h in history), default=-1):
                r.save(dict(model=model.state_dict(), row=row), dest / "best.pt")
            history.append(row)
            r.save(
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), dest / "history.csv")
            print(f"TS{g.TS} direct", row, flush=True)
        best = r.load(dest / "best.pt")
        check(best["row"] == max(history, key=lambda h: h["macro_iou"]), "Wrong epoch")
        model.load_state_dict(best["model"])
        test = r.evaluate(model, sets[2], device, "spread", 0.5).rename(
            columns={"date": "target_date"}
        )
    result = g.validate(test, w[w.role == "test_ba"])
    ref.data.freeze(dest / "selection.json", best["row"])
    g.atomic(result, dest / "test.csv")


def report(dest, w, original, channels):
    direct = g.validate(g.frame(dest / "test.csv"), w[w.role == "test_ba"])
    rows = []
    for name, frame, epoch in [
        (f"direct{channels}", direct, g.read(dest / "selection.json")["epoch"]),
        ("vit8_u19", original[0], original[1]["epoch"]),
    ]:
        for cohort, sub in [
            ("source_order", frame),
            ("source_order_growth", frame[frame.tp + frame.fn > 0]),
        ]:
            rows.append(
                dict(
                    ts=g.TS,
                    arm=name,
                    epoch=epoch,
                    threshold=0.5,
                    cohort=cohort,
                    **prior.metrics(sub),
                )
            )
    table = pd.DataFrame(rows)
    base = table[table.arm != "vit8_u19"].set_index("cohort")
    for k in ("macro_iou", "macro_f1"):
        table["delta_" + k + "_pp"] = 100 * (table[k] - table.cohort.map(base[k]))
    g.atomic(table, dest / "comparison.csv")
    print(table.to_string(index=False), flush=True)
    print("Results", dest / "comparison.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ts", type=int, choices=prior.LENGTHS, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--peaks", action="store_true", help="Also supply the four thermal maxima"
    )
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    check(args.workers >= 0, "Negative worker count")
    t = args.ts
    g.configure(t)
    ref, cfg = g.preflight()
    w = g.load_windows(t, ref.d.dates)
    prior.audit(w, t)
    old = prior.path(t, ARM)
    settings = g.read(old / "settings.json")
    check(
        all(settings[k] == cfg[k] for k in ("seed", "cache", "stats", "code"))
        and settings["boundary_loss"]
        and settings["eligible_mask"]
        and settings["history"] == 3
        and settings["architecture"] == ARM
        and settings["temporal"] == prior.TEMP,
        "Incompatible ViT reference",
    )
    original = prior.load_result(w, ARM)
    channels = 31 if args.peaks else 27
    dest = g.ROOT / f"unet{channels}-b3-loss-projected-fixed05-v1" / f"ts{t}"
    print(
        "TS",
        t,
        g.COUNTS[t],
        "direct channels",
        channels,
        "ViT reference",
        original[1]["epoch"],
        prior.metrics(original[0]),
        "output",
        dest,
        flush=True,
    )
    if args.check:
        probe(ref, w, args.peaks)
        return
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref.data.freeze(
            dest / "settings.json",
            dict(
                **cfg,
                ts=t,
                script=g.sha(HERE),
                engine=g.sha(Path(g.__file__)),
                projected=g.sha(Path(prior.__file__)),
                reference_test=g.sha(old / "test.csv"),
                inputs=channels,
                temporal=prior.TEMP,
                epochs=20,
                lr=1e-4,
                threshold=0.5,
                history=3,
                boundary_loss=True,
                eligible_mask=True,
                vit=False,
                detection_loss=False,
            ),
        )
        if not (dest / "test.csv").exists():
            check(torch.cuda.is_available(), "CUDA required for training")
            train(ref, w, dest, args.peaks, args.workers)
        report(dest, w, original, channels)


if __name__ == "__main__":
    main()
