import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t, dim):
    """Sinusoidal embedding of the step t (same idea than positions in a transformer)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)                                   # residual connection


class UNet(nn.Module):
    """Small U-Net : 32 -> 16 -> 8 -> 16 -> 32.

    Input : x_t of shape (B, C, 32, 32) and t of shape (B,).
    Output : the predicted noise, shape (B, C, 32, 32).
    """

    def __init__(self, in_ch=1, ch=32):
        super().__init__()
        self.ch, t_dim = ch, 4 * ch
        self.t_mlp = nn.Sequential(nn.Linear(ch, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inc = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.d1 = ResBlock(ch, ch, t_dim)
        self.down1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)
        self.d2 = ResBlock(ch, 2 * ch, t_dim)
        self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)
        self.d3 = ResBlock(2 * ch, 2 * ch, t_dim)
        self.mid = ResBlock(2 * ch, 2 * ch, t_dim)
        self.u3 = ResBlock(4 * ch, 2 * ch, t_dim)
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(2 * ch, 2 * ch, 3, padding=1))
        self.u2 = ResBlock(4 * ch, ch, t_dim)
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(ch, ch, 3, padding=1))
        self.u1 = ResBlock(2 * ch, ch, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))

    def forward(self, x, t):
        temb = self.t_mlp(time_embedding(t, self.ch))
        h1 = self.d1(self.inc(x), temb)                                # (B, ch, 32, 32)
        h2 = self.d2(self.down1(h1), temb)                             # (B, 2ch, 16, 16)
        h3 = self.d3(self.down2(h2), temb)                             # (B, 2ch, 8, 8)
        u = self.u3(torch.cat([self.mid(h3, temb), h3], dim=1), temb)  # skip connection, concat on channels
        u = self.u2(torch.cat([self.up2(u), h2], dim=1), temb)
        u = self.u1(torch.cat([self.up1(u), h1], dim=1), temb)
        return self.out(u)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
