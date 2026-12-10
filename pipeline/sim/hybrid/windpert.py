"""Perturbed pulsar wind (bead experiment, 2026-12-09; guess, not a measured property of pulsar winds).

The wind's energy flux gets a smooth random pattern on the sky of directions that drifts in time:
    delta(rhat, t) = amp * sum_i c_i cos(k_i . rhat + phi_i + w_i t) / norm,   |k_i| in [1, kmax], |w_i| <= 1 / tcorr
Inside each solver's wind sphere the injected conserved state becomes U0 (1 + delta): density, momentum, energy and
tracers scale with (1 + delta); the field with sqrt(1 + delta), so the magnetisation sigma is unchanged. Only the
cells of the wind sphere are touched, so the cost is negligible.
"""
from __future__ import annotations

import numpy as np
import torch


class WindPert:
    def __init__(self, levels, amp=0.2, kmax=6.0, tcorr=0.3, modes=16, seed=0):
        """levels: [(MHDFast with a wind, half-width of its box), ...]."""
        rng = np.random.default_rng(seed)
        k = rng.normal(size=(modes, 3))
        k = k / np.linalg.norm(k, axis=1, keepdims=True) * rng.uniform(1.0, kmax, (modes, 1))
        self.k = torch.tensor(k, dtype=torch.float32)
        self.phi = torch.tensor(rng.uniform(0, 2 * np.pi, modes), dtype=torch.float32)
        self.w = torch.tensor(rng.uniform(-1, 1, modes) / tcorr, dtype=torch.float32)
        self.c = torch.tensor(rng.normal(size=modes), dtype=torch.float32)
        self.norm = float(np.sqrt(0.5 * (self.c ** 2).sum()))  # std of the sum of cosines with random phases
        self.amp = amp
        self.parts = []
        for f, half in levels:
            n, dev = f.nx, f.U.device
            r_inj = f.r_inj
            wo, n = f.wo, f.wn  # the wind template is a cube of wn^3 cells from cell wo (mhd_cuda)
            c = (torch.arange(wo, wo + n, device=dev, dtype=torch.float32) + 0.5) * (2 * half / f.nx) - half
            z, y, x = torch.meshgrid(c, c, c, indexing="ij")
            r = torch.sqrt(x * x + y * y + z * z)
            idx = torch.nonzero((r < 1.05 * r_inj).flatten()).flatten()
            rh = torch.stack([x.flatten()[idx], y.flatten()[idx], z.flatten()[idx]], -1) / r.flatten()[idx, None].clamp(min=1e-6)
            U0 = f.Uw.reshape(f.Uw.shape[0], -1)[:, idx].clone()
            self.parts.append((f, idx, rh, U0))

    def update(self, t, lum=1.0):
        """lum: wind power / its starting value (pulsar spin-down, snr.py); sigma and the Lorentz factor are kept."""
        for f, idx, rh, U0 in self.parts:
            dev = rh.device
            ph = rh @ self.k.to(dev).T + self.phi.to(dev) + self.w.to(dev) * float(t)  # (cells, modes)
            d = self.amp * (torch.cos(ph) * self.c.to(dev)).sum(-1) / self.norm
            fac = (1 + d).clamp(min=0.2) * lum
            Uw = f.Uw.view(f.Uw.shape[0], -1)
            new = U0 * fac
            new[5:8] = U0[5:8] * fac.sqrt()
            new[8] = U0[8]
            Uw[:, idx] = new
