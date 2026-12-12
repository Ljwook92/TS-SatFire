"""The same AF-refined ViT and boundary-gated U-Net for all input lengths."""

import torch
from torch import nn
from torch.nn import functional as F


class SpaceTimeBlock(nn.Module):
    def __init__(self, width, offset):
        super().__init__()
        self.offset = offset
        self.space = nn.MultiheadAttention(width, 4, batch_first=True)
        self.time = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )

    @staticmethod
    def attend(attn, norm, x, valid):
        # Keep one dummy key for completely missing windows; discard missing outputs.
        keys = valid.clone()
        keys[:, 0] |= ~valid.any(1)
        z = norm(x)
        out = attn(z, z, z, key_padding_mask=~keys, need_weights=False)[0]
        return (x + out) * valid.unsqueeze(-1)

    def forward(self, x, mask):
        b, t, h, w, c = x.shape
        # Offset windows by padding instead of wrapping opposite map edges.
        p = self.offset
        if p:
            x = F.pad(x, (0, 0, p, p, p, p))
            mask = F.pad(mask, (p, p, p, p))
        H, W = x.shape[2:4]
        z = (
            x.reshape(b, t, H // 8, 8, W // 8, 8, c)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(-1, 64, c)
        )
        m = (
            mask.reshape(b, t, H // 8, 8, W // 8, 8)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(-1, 64)
        )
        z = self.attend(self.space, self.norm[0], z, m)
        x = (
            z.reshape(b, t, H // 8, W // 8, 8, 8, c)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(b, t, H, W, c)
        )
        if p:
            x = x[:, :, p : p + h, p : p + w]
            mask = mask[:, :, p : p + h, p : p + w]
        z = x.permute(0, 2, 3, 1, 4).reshape(-1, t, c)
        m = mask.permute(0, 2, 3, 1).reshape(-1, t)
        z = self.attend(self.time, self.norm[1], z, m)
        z = (z + self.ff(self.norm[2](z))) * m.unsqueeze(-1)
        return z.reshape(b, h, w, t, c).permute(0, 3, 1, 2, 4)


class ConvRefinement(nn.Module):
    def __init__(self):
        super().__init__()
        rates = (1, 1, 1)

        def branch(kernel, rate=1):
            return nn.Sequential(
                nn.Conv2d(
                    32,
                    16,
                    kernel,
                    padding=(kernel // 2) * rate,
                    dilation=rate,
                    bias=False,
                ),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )

        self.branches = nn.ModuleList([branch(1)] + [branch(3, rate) for rate in rates])
        self.context = branch(1)
        self.project = nn.Conv2d(16 * (2 + len(rates)), 32, 1)
        # Start the residual AF branch at zero.
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, z, valid):
        x = z.flatten(0, 1).permute(0, 3, 1, 2)
        mask = valid.flatten(0, 1).unsqueeze(1)
        avg = (x * mask).sum((2, 3), keepdim=True) / mask.sum(
            (2, 3), keepdim=True
        ).clamp_min(1)
        features = [branch(x) for branch in self.branches]
        features.append(self.context(avg).expand(-1, -1, *x.shape[-2:]))
        residual = self.project(torch.cat(features, dim=1)) * mask
        return z + residual.permute(0, 2, 3, 1).reshape_as(z)


class FireViT(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.length = length
        self.patch = nn.Conv2d(13, 32, 4, stride=4)
        self.position = nn.Parameter(torch.empty(1, 1, 64, 64, 32))
        self.day = nn.Parameter(torch.empty(1, length, 1, 1, 32))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.day, std=0.02)
        self.blocks = nn.ModuleList([SpaceTimeBlock(32, shift) for shift in (0, 4)])
        self.refine = ConvRefinement()
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(45, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 1)
                )
                for _ in range(2)
            ]
        )

    def forward(self, v, valid, all_slots=False):
        b, s, t, c, h, w = v.shape
        assert (s, t, c, h, w) == (2, self.length, 13, 256, 256)
        mask = (
            F.max_pool2d(valid.float().reshape(-1, 1, h, w), 4).reshape(
                b * s, t, 64, 64
            )
            > 0
        )
        z = (
            self.patch(v.reshape(-1, c, h, w))
            .permute(0, 2, 3, 1)
            .reshape(b * s, t, 64, 64, 32)
        )
        z = (z + self.position + self.day) * mask.unsqueeze(-1)
        for block in self.blocks:
            z = block(z, mask)
        z = z.reshape(b, 2, t, 64, 64, 32)
        # AF refinement only. BA keeps its original branch.
        days = slice(None) if all_slots else slice(-1, None)
        af = self.refine(z[:, 0, days], mask.reshape(b, 2, t, 64, 64)[:, 0, days])
        features = torch.stack([af, z[:, 1, days]], dim=1)
        n = features.shape[2]
        low = features.permute(0, 1, 2, 5, 3, 4).reshape(b * 2 * n, 32, 64, 64)
        hi = F.interpolate(
            low, size=(h, w), mode="bilinear", align_corners=False
        ).reshape(b, 2, n, 32, h, w)
        joined = torch.cat([hi, v[:, :, days]], 3)
        logits = torch.stack(
            [
                head(joined[:, j].reshape(b * n, 45, h, w)).reshape(b, n, h, w)
                for j, head in enumerate(self.heads)
            ],
            1,
        )
        last = features[:, :, -1].permute(0, 1, 4, 2, 3).reshape(b, 64, 64, 64)
        return (logits if all_slots else logits[:, :, -1]), last


def conv(cin, cout, dim):
    layer = nn.Conv3d if dim == 3 else nn.Conv2d
    return nn.Sequential(
        layer(cin, cout, 3, padding=1), nn.GroupNorm(2, cout), nn.SiLU()
    )


class Encoder(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.full = conv(24, 32, 3)
        self.mid = conv(32, 64, 3)
        self.deep = conv(64, 128, 3)
        self.history = nn.Sequential(conv(3, 16, 3), nn.Conv3d(16, 32, (length, 1, 1)))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)

    def forward(self, u):
        seq = u.transpose(1, 2)
        full = self.full(seq)
        mid = self.mid(F.avg_pool3d(full, (1, 2, 2)))
        deep = self.deep(F.avg_pool3d(mid, (1, 2, 2)))
        H = self.history(seq[:, -self.history[0][0].in_channels :]).squeeze(2)
        S = full[:, :, -1]
        return (
            deep,
            mid[:, :, -1],
            S if getattr(self, "disable_gate", False) else S * (1 + H.tanh()),
        )


TEMPORAL_MODES = ("mean", "mean_last", "mean_last_previous")


FUSION_MODES = ("sum", "spatial_gate")


class SpreadUNet(nn.Module):
    def __init__(self, vit, temporal_mode="mean", fusion="sum"):
        super().__init__()
        if temporal_mode not in TEMPORAL_MODES:
            raise ValueError(f"Unknown temporal mode {temporal_mode}")
        if temporal_mode == "mean_last_previous" and vit.length < 2:
            raise ValueError("Previous-day features need at least two days")
        if fusion not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode {fusion}")
        self.fusion = fusion
        self.temporal_mode = temporal_mode
        self.vit = vit
        self.encoder = Encoder(vit.length)
        self.projection = nn.Conv2d(64, 128, 1)
        self.up128 = conv(192, 64, 2)
        self.up256 = conv(98, 32, 2)
        self.output = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.projection.weight, std=0.001)
        nn.init.zeros_(self.projection.bias)
        # Create this layer last to preserve the initialization of every shared weight.
        if temporal_mode != "mean":
            channels = 256 if temporal_mode == "mean_last" else 384
            self.temporal_projection = nn.Conv2d(channels, 128, 1, bias=False)
            nn.init.zeros_(self.temporal_projection.weight)
            nn.init.eye_(self.temporal_projection.weight[:, :128, 0, 0])

        # V3. Initialize after every shared layer. A zero logit gives both branches weight 1.
        if fusion == "spatial_gate":
            self.fusion_gate = nn.Conv2d(256, 1, 1)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)

    def fuse(self, deep, vit_features):
        if self.fusion == "sum":
            return deep + vit_features
        vit_weight = (
            2 * self.fusion_gate(torch.cat([deep, vit_features], dim=1)).sigmoid()
        )
        return (2 - vit_weight) * deep + vit_weight * vit_features

    def aggregate_time(self, deep):
        mean = deep.mean(2)
        if self.temporal_mode == "mean":
            return mean
        maps = [mean, deep[:, :, -1]]
        if self.temporal_mode == "mean_last_previous":
            maps.append(deep[:, :, -2])
        return self.temporal_projection(torch.cat(maps, dim=1))

    def forward(self, v, valid, u):
        if (
            u.shape[:3]
            != (v.shape[0], self.vit.length, self.encoder.full[0].in_channels)
            or v.shape[2] != self.vit.length
        ):
            raise ValueError("Unaligned AF/BA and spread inputs")
        aux, features = self.vit(v, valid)
        deep, mid, gated = self.encoder(u)
        deep = self.aggregate_time(deep)
        merged = (
            deep
            if getattr(self, "disable_features", False)
            else self.fuse(deep, self.projection(features))
        )

        def up(z):
            return F.interpolate(
                z, scale_factor=2, mode="bilinear", align_corners=False
            )

        half = self.up128(torch.cat([up(merged), mid], 1))
        prob = (
            torch.zeros_like(aux)
            if getattr(self, "disable_prob", False)
            else aux.sigmoid()
        )
        full = self.up256(torch.cat([up(half), gated, prob], 1))
        return aux, self.output(full)[:, 0]


def segmentation_loss(logit, target, known):
    if not known.any():
        return logit.sum() * 0
    z = logit[known]
    y = target[known].float()
    p = z.sigmoid()
    dice = (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(z, y) + 1 - dice


def detection_loss(logits, batch):
    losses = [
        segmentation_loss(logits[:, j], batch["y"][:, j], batch["known"][:, j])
        for j in (0, 1)
        if batch["known"][:, j].any()
    ]
    return torch.stack(losses).mean() if losses else logits.sum() * 0


def boundary_loss(scores, owner, truth):
    keep = owner >= 0
    if not keep.any():
        return scores.sum() * 0
    y, logit = truth[keep].float(), scores[keep]
    pixel = F.binary_cross_entropy_with_logits(
        logit, y, pos_weight=logit.new_tensor(5.0)
    )
    p = logit.sigmoid()
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    batch_index = torch.arange(owner.shape[0], device=owner.device)[:, None, None]
    group = (owner.long() + batch_index * (256 * 256 * 4))[keep]
    labels, idx = torch.unique(group, return_inverse=True)

    def counts(v):
        return v.new_zeros(len(labels)).scatter_add(0, idx, v)

    extent = F.smooth_l1_loss(counts(p).log1p(), counts(y).log1p())
    return pixel + dice + 0.5 * extent
