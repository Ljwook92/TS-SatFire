"""Controlled comparison of additive and boundary-conditioned wildfire decoders."""

import torch
from torch import nn
from torch.nn import functional as F


class BoundaryFusionDecoder(nn.Module):
    """Predict next-day growth logits on the original grid.

    Pass AF/BA probabilities on the native grid, environmental predictors, and
    historical boundary features available at issuance. Optionally pass the
    last input day's pre-head ViT features on their coarser grid. If AF and BA
    were encoded from different input views, concatenate their feature maps.
    """

    def __init__(self, env_channels, history_channels, latent_channels=0, width=24):
        super().__init__()
        self.latent_projection = (
            nn.Conv2d(latent_channels, width, 1) if latent_channels else None
        )
        image_channels = 2 + (width if latent_channels else 0)
        self.image = nn.Conv2d(image_channels, width, 3, padding=1)
        self.environment = nn.Conv2d(env_channels, width, 1)
        self.history = nn.Conv2d(history_channels, width, 3, padding=1)
        self.out = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(width, 16, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, af_ba, environment, history, *, gated, latent=None):
        if (latent is None) != (self.latent_projection is None):
            raise ValueError("Latent inputs must match the configured channel count")
        if latent is not None:
            aligned = F.interpolate(
                self.latent_projection(latent),
                size=af_ba.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            af_ba = torch.cat((af_ba, aligned), dim=1)
        visual = self.image(af_ba)
        boundary = self.history(history)
        if gated:
            visual = visual * (1 + torch.tanh(boundary))
        return self.out(visual + boundary + self.environment(environment))[:, 0]
