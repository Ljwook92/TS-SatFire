"""Original 27-channel U-Net control with temporal mean and no history gate."""

import time
import d19_clean as g
from d19_clean import check, np, pd
import torch
from torch import nn
import torch.nn.functional as F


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


def loss_terms(r, net, x):
    _, pred = net(x["v"], x["valid"], x["u"], x.get("boundary"))
    return (
        r.segmentation_loss(pred, x["new"], x["eligible"]),
        r.boundary_loss(pred, x["owner"], x["new"]),
    )


def train_unet(ref, sets, w, p, workers, epochs, device):
    model = Direct(ref.r, g.TS)
    model.temporal_projection = nn.Identity()
    del model.encoder.history
    check(sum(v.numel() for v in model.parameters()) == 439041, "Wrong U-Net")
    model = model.to(device)
    arm = "direct27"
    ident = (arm, "mean_no_gate_loss", g.TS)
    r = ref.r
    train, val, test = sets
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    last = p / "last.pt"
    history = []
    if last.exists():
        ck = r.load(last)
        check(ck["id"] == ident, "Checkpoint mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        # Best weights are stored in the same atomic checkpoint as the optimizer.
        best = ck["best"]
        del ck
        print("Resuming after epoch", len(history), flush=True)
    with g.parallel_io(ref, sets, device, workers, 1):
        for epoch in range(len(history) + 1, epochs + 1):
            start = time.monotonic()
            model.train()
            totals = torch.zeros(2, device=device)
            for step, batch in enumerate(r.loader(train, epoch), 1):
                x = r.move(batch, device)
                opt.zero_grad(set_to_none=True)
                terms = torch.stack(loss_terms(r, model, x))
                loss = terms.sum()
                check(torch.isfinite(loss), "Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                totals += terms.detach()
                if step == 1 or step % 250 == 0:
                    print(
                        f"TS{g.TS} {arm} epoch {epoch} step {step}/{len(train)}",
                        flush=True,
                    )
            score, cut = r.evaluate(model, val, device, "spread", None)
            check(cut == 0.5 and np.isfinite(score), "Validation failed")
            seg, edge = (totals / len(train)).tolist()
            row = dict(
                epoch=epoch,
                macro_iou=float(score),
                threshold=float(cut),
                loss=seg + edge,
                spread_loss=seg,
                boundary_loss=edge,
                seconds=round(time.monotonic() - start, 1),
            )
            if device == "cuda":
                row["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            if not history or score > best["row"]["macro_iou"]:
                best = dict(
                    model={
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                    row=row,
                    id=ident,
                )
            history.append(row)
            r.save(
                dict(
                    id=ident,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=history,
                    best=best,
                ),
                last,
            )
            g.atomic(pd.DataFrame(history), p / "history.csv")
            print(f"TS{g.TS}", arm, row, flush=True)
        check(
            best["row"] == max(history, key=lambda v: v["macro_iou"]),
            "Selection mismatch",
        )
        g.atomic(pd.DataFrame(history), p / "history.csv")
        r.save(best, p / "best.pt")
        model.load_state_dict(best["model"])
        f = r.evaluate(model, test, device, "spread", 0.5).rename(
            columns={"date": "target_date"}
        )
        f = g.validate(f, w[w.role == "test_ba"])
        ref.data.freeze(p / "selection.json", dict(best["row"], temporal="mean"))
        g.atomic(f, p / "test.csv")
