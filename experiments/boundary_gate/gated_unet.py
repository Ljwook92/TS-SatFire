"""TS4 full-width version of the additive and gated 256-resolution skip pilot."""
import torch
from torch import nn
from torch.nn import functional as F

HISTORY = (0, 1, 20)  # distance_km, recent_distance_km, new_record
ENV = tuple(i for i in range(21) if i not in HISTORY)


def conv(inputs, outputs, dimensions):
    layer = nn.Conv3d if dimensions == 3 else nn.Conv2d
    return nn.Sequential(layer(inputs, outputs, 3, padding=1),
                         nn.GroupNorm(2, outputs), nn.SiLU())


class BoundaryUNet(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        self.full = conv(len(ENV), 16, 3)
        self.mid = conv(16, 32, 3)
        self.deep = conv(32, 64, 3)
        self.history = nn.Sequential(conv(3, 8, 3), nn.Conv3d(8, 16, (4, 1, 1)))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)
        self.up128 = conv(64 + 32, 32, 2)
        self.up256 = conv(32 + 16 + 2, 16, 2)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        seq = x[:, :84].reshape(len(x), 4, 21, *x.shape[-2:]).transpose(1, 2)
        full = self.full(seq[:, ENV])
        mid = self.mid(F.avg_pool3d(full, (1, 2, 2)))
        deep = self.deep(F.avg_pool3d(mid, (1, 2, 2)))
        h = self.history(seq[:, HISTORY]).squeeze(2).tanh()
        skip = full[:, :, -1]
        skip = skip * (1 + h) if self.gated else skip + h
        low = F.interpolate(deep.mean(2), size=mid.shape[-2:], mode='bilinear', align_corners=False)
        decoded = self.up128(torch.cat((low, mid[:, :, -1]), dim=1))
        decoded = F.interpolate(decoded, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.out(self.up256(torch.cat((decoded, skip, x[:, -2:]), dim=1)))[:, 0]
