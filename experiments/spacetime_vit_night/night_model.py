"""The project's factorized ViT with one full-resolution output for each time slot."""
import torch
from torch import nn
from torch.nn import functional as F
from model import SpaceTimeBlock


class NightViT(nn.Module):
    def __init__(self, width=32, ts=4, keep_channels=None, input_channels=15):
        super().__init__()
        # 13 features, a daytime validity flag and a night-pair validity flag.
        self.keep_channels = keep_channels
        channels = input_channels if keep_channels is None else len(keep_channels)
        if keep_channels is not None and tuple(keep_channels[-2:]) != (13,14):
            raise ValueError('Day and night validity flags must be the last two channels')
        self.patch = nn.Conv2d(channels, width, 4, stride=4)
        self.position = nn.Parameter(torch.empty(1,1,64,64,width))
        self.day = nn.Parameter(torch.empty(1,ts,1,1,width))
        nn.init.trunc_normal_(self.position, std=.02)
        nn.init.trunc_normal_(self.day, std=.02)
        self.blocks = nn.ModuleList(SpaceTimeBlock(width, shift) for shift in (0,4))
        self.heads = nn.ModuleList(nn.Sequential(nn.Conv2d(width+channels,16,3,padding=1),
                                  nn.GELU(),nn.Conv2d(16,1,1)) for _ in range(2))

    def refine_patches(self, z, valid):
        return z

    def decoder_features(self, x):
        if self.keep_channels is not None:
            x = x[:,:,self.keep_channels]
        batch, times, channels, h, w = x.shape
        assert (times, channels, h, w) == (self.day.size(1),self.patch.in_channels,256,256)
        flat = x.flatten(0,1)
        valid = F.max_pool2d(flat[:, -2:].amax(1,keepdim=True), 4).reshape(batch,times,64,64)>0
        z = self.patch(flat).permute(0,2,3,1).reshape(batch,times,64,64,-1)
        z = (z+self.position+self.day)*valid.unsqueeze(-1)
        for block in self.blocks:
            z = block(z, valid)
        z = self.refine_patches(z, valid)
        z = F.interpolate(z.flatten(0,1).permute(0,3,1,2), size=(h,w),
                          mode='bilinear', align_corners=False)
        return torch.cat([z, flat], 1)

    def forward(self, x, task):
        batch, times, _, h, w = x.shape
        return self.heads[task](self.decoder_features(x)).reshape(batch, times, h, w)
