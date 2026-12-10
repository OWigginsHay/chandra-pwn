"""U-Net that corrects a simple in-between baseline.

Input: per-pixel features of the two endpoints, the target's coverage and pointing, and t (see
features()). Output: 8 channels Δ, the change to the baseline's log brightness per energy band.
The last layer starts at zero, so an untrained network reproduces the baseline exactly and
training can only move away from it where the photons support that.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NB = 8
DELTA_MAX = 5.0  # |Δ| <= 5 in natural log: brightening or fading by up to about 150x


def gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [B, C, H, W] with zero padding (exposure is blurred the same way,
    so rates near crop edges stay unbiased)."""
    if sigma <= 0:
        return x
    k = gauss_kernel(sigma, x.device)
    C = x.shape[1]
    r = (k.numel() - 1) // 2
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), padding=(0, r), groups=C)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), padding=(r, 0), groups=C)


def features(b: dict, sigma: float = 3.0):
    """Model inputs and the baseline from a batch.

    b has, for e in 'i', 'k', 'j': c_e [B,8,H,W] counts, x_e [B,H,W] exposure seconds (0 = not covered),
    o_e [B,H,W] off-axis arcmin, live_e [B] live time; and t [B], span [B] years.
    Returns (inputs [B,Cin,H,W], log_base [B,8,H,W], usable [B,H,W] bool: an endpoint has data).
    """
    t = b["t"].view(-1, 1, 1, 1)
    sm = {}
    for e in ("i", "j"):
        c = blur(b[f"c_{e}"], sigma)
        x = blur(b[f"x_{e}"].unsqueeze(1), sigma)
        ok = x >= 0.3 * b[f"live_{e}"].view(-1, 1, 1, 1)
        sm[e] = (c, x, ok)
    (ci, xi, oki), (cj, xj, okj) = sm["i"], sm["j"]
    # Floor: 5% of each band's mean rate in the crop, so nothing is predicted as exactly zero.
    floor = 0.05 * (ci.sum((2, 3)) + cj.sum((2, 3))) / (xi.sum((2, 3)) + xj.sum((2, 3))).clamp_min(1e-6)
    floor = floor.view(-1, NB, 1, 1).clamp_min(1e-12)
    ri = torch.where(oki, ci / xi.clamp_min(1e-6), torch.zeros_like(ci)) + floor
    rj = torch.where(okj, cj / xj.clamp_min(1e-6), torch.zeros_like(cj)) + floor
    both, onlyi, onlyj = oki & okj, oki & ~okj, okj & ~oki
    base = torch.where(both, (1 - t) * ri + t * rj, torch.where(onlyi, ri, torch.where(onlyj, rj, floor)))
    usable = (oki | okj).squeeze(1)
    # Brightness scale of the crop, so faint and bright fields look alike to the network.
    scale = (base * usable.unsqueeze(1)).sum((2, 3), keepdim=True) / usable.sum((1, 2)).view(-1, 1, 1, 1).clamp_min(1)
    scale = scale.clamp_min(1e-12)
    lb = torch.log(base)
    feats = [
        torch.log(ri / scale) * oki, torch.log(rj / scale) * okj, lb - torch.log(scale),
        oki.float(), okj.float(), (b["x_k"] > 0).float().unsqueeze(1),
        (b["x_i"] / b["live_i"].view(-1, 1, 1)).unsqueeze(1), (b["x_j"] / b["live_j"].view(-1, 1, 1)).unsqueeze(1),
        (b["x_k"] / b["live_k"].view(-1, 1, 1)).unsqueeze(1),
        b["o_i"].unsqueeze(1) / 5, b["o_j"].unsqueeze(1) / 5, b["o_k"].unsqueeze(1) / 5,
        # Raw photon detail (all bands), square-rooted, relative to the crop's typical count.
        (2 * torch.sqrt(b["c_i"].sum(1, keepdim=True) + 0.375)) / (1 + torch.sqrt(b["c_i"].sum(1, keepdim=True).mean((2, 3), keepdim=True))),
        (2 * torch.sqrt(b["c_j"].sum(1, keepdim=True) + 0.375)) / (1 + torch.sqrt(b["c_j"].sum(1, keepdim=True).mean((2, 3), keepdim=True))),
    ]
    H, W = lb.shape[-2:]
    scal = torch.stack([b["t"], torch.log10(b["span"].clamp_min(1e-3)) / 2,
                        torch.log10((b["c_i"].sum((1, 2, 3)) + b["c_j"].sum((1, 2, 3)) + 1) / (H * W)) / 2], 1)
    feats.append(scal.view(-1, 3, 1, 1).expand(-1, 3, H, W))
    x = torch.cat(feats, 1)
    return torch.nan_to_num(x, 0.0, 10.0, -10.0), lb, usable


IN_CH = NB * 3 + 3 + 3 + 3 + 2 + 3


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class UNet(nn.Module):
    def __init__(self, cin: int = IN_CH, widths=(48, 96, 192, 256)):
        super().__init__()
        self.inp = nn.Conv2d(cin, widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        ch = widths[0]
        skips = []
        for w in widths:
            self.down.append(Block(ch, w))
            skips.append(w)
            ch = w
        self.mid = Block(ch, ch)
        self.up = nn.ModuleList()
        for w in reversed(widths):
            self.up.append(Block(ch + w, w))
            ch = w
        self.out = nn.Conv2d(ch, NB, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.inp(x)
        hs = []
        for i, blk in enumerate(self.down):
            h = blk(h)
            hs.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid(h)
        for i, blk in enumerate(self.up):
            s = hs.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = blk(torch.cat([h, s], 1))
        return DELTA_MAX * torch.tanh(self.out(h) / DELTA_MAX)


def poisson_nll(log_rate: torch.Tensor, counts: torch.Tensor, expo: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum over masked pixels and bands of mu - C log mu, with mu = rate x exposure (log C! left out)."""
    log_mu = log_rate + torch.log(expo.clamp_min(1e-9)).unsqueeze(1)
    nll = torch.exp(log_mu) - counts * log_mu
    return (nll * mask.unsqueeze(1)).sum()
