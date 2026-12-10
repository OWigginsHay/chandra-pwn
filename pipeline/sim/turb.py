"""Turbulent nebular field from the MHD library (pipeline/sim/mhd3d.py), wrapped round a spin axis.

The library box has its mean field along x. A nebula's ordered field is toroidal (wound up by the
pulsar's rotation), so the box's x axis is laid along the azimuth phi round the spin axis, y along the
cylindrical radius and z along the axis. Each point of the nebula reads the box at
    ix = m N phi / 2 pi,   iy = N varpi / L,   iz = N z / L      (periodic, N cells per side)
with m whole boxes round the axis so the pattern joins up. L is the box side in sky pixels.

Synchrotron emissivity at fixed photon energy is j ~ K |B_perp|^Gamma, Gamma the photon index
(PHYSICS.md section 2). B_perp is the field across the line of sight (sky z), after the box field is
turned into sky axes: B = Bx phi_hat + By varpi_hat + Bz axis.

Time: the box runs at u_rms (code units, box side 2 pi). A nebula with turbulent speed v_t (pixels/yr)
and box side L (pixels) advances the box by dt_box = dt_yr v_t / u_rms * 2 pi / L. The library is a
finite stretch, so time plays forward and back (ping-pong) if a set runs longer.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[2] / "data" / "sim_lib"


@lru_cache(maxsize=None)
def library():
    out = []
    for js in sorted(LIB.glob("mhd-*.json")):
        meta = json.loads(js.read_text())
        npy = js.with_suffix(".npy")
        if npy.exists():
            out.append((meta, npy))
    return out


def available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return len(library()) > 0


class Turb:
    def __init__(self, rng, a3, e1, e2, L_px: float, R_wrap: float, v_t_px_yr: float, prefer_b0: float, t_ref=2012.0):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lib = library()
        b0s = np.array([m["b0"] for m, _ in lib])
        # Prefer the library field closest to the wanted ordered-field strength, but not always.
        w = np.exp(-np.abs(np.log(b0s / prefer_b0)) / 0.4)
        k = int(rng.choice(len(lib), p=w / w.sum()))
        self.meta, path = lib[k]
        self.S = np.load(path, mmap_mode="r")  # (T, 3, N, N, N) float16
        self.N = self.meta["n"]
        self.T = self.S.shape[0]
        self.dt = self.meta["dt_snap"]
        self.a3, self.e1, self.e2 = (torch.tensor(np.asarray(v, np.float32), device=self.dev) for v in (a3, e1, e2))
        self.L = float(L_px)
        # Few whole boxes round the axis, so the pattern does not visibly repeat. The box is then
        # stretched ~2-3x along phi at R_wrap: field lines wound round the axis, as in a toroidal field.
        self.m = max(1, int(round(2 * np.pi * R_wrap / self.L / 2.5)))
        self.rate = v_t_px_yr / self.meta["u_rms"] * 2 * np.pi / self.L  # box time per year
        self.t0 = rng.uniform(0, (self.T - 1) * self.dt)
        self.t_ref = t_ref
        self.offset = rng.uniform(0, self.N, 3).astype(np.float32)  # random place in the box
        self._cache = {}
        self._mean = {}
        # Mean |B_perp|^2 for normalising (isotropic estimate from the first frame).
        B = np.asarray(self.S[0], np.float32)
        self.B2 = float((B ** 2).sum(0).mean()) * 2 / 3

    def box_time(self, t):
        s = self.t0 + (t - self.t_ref) * self.rate
        span = (self.T - 1) * self.dt
        s = np.mod(s, 2 * span)
        return 2 * span - s if s > span else s

    def _frame(self, i):
        torch = self.torch
        if i not in self._cache:
            if len(self._cache) > 3:
                self._cache.pop(next(iter(self._cache)))
            v = torch.from_numpy(np.asarray(self.S[i], np.float32)).to(self.dev)
            # Pad one cell on the high side of each axis so wrapped coordinates interpolate across the seam.
            v = torch.cat([v, v[:, :1]], 1)
            v = torch.cat([v, v[:, :, :1]], 2)
            v = torch.cat([v, v[:, :, :, :1]], 3)
            self._cache[i] = v[None]  # (1, 3, N+1, N+1, N+1), axes (box x, box y, box z)
            self._mean[i] = v[:, :-1, :-1, :-1].mean((1, 2, 3))  # ordered (mean) field of this frame
        return self._cache[i]

    def bperp2(self, P, t):
        """|B_perp|^2 / <|B_perp|^2> at sky points P (torch (..., 3), pixels from the pulsar) at year t."""
        torch = self.torch
        F = torch.nn.functional
        shp = P.shape[:-1]
        P = P.reshape(-1, 3)
        za = P @ self.a3
        w = P - za[:, None] * self.a3
        x1, x2 = w @ self.e1, w @ self.e2
        vp = torch.sqrt(x1 * x1 + x2 * x2).clamp(min=1e-6)
        phi = torch.atan2(x2, x1)
        N = self.N
        # Texture bombing, so the periodic box never shows. Space (varpi, z) is cut into tiles one box side L
        # across; each tile reads the box at its own random offset, and tiles further from the axis get more
        # boxes round it (m ~ varpi), so eddies keep their ~2.5x azimuthal stretch at every radius. Four
        # tilings shifted by half a tile blend with weights sin^2 x sin^2 that sum to 1 and vanish on each
        # tiling's own seams. Independent fields add in variance, so the sum is divided by sqrt(sum w^2).
        uy = vp / self.L
        uz = za / self.L
        s = self.box_time(t) / self.dt
        i0 = int(np.clip(np.floor(s), 0, self.T - 1))
        i1 = min(i0 + 1, self.T - 1)
        f = float(s - i0)
        out = None
        wsq = None
        for sy in (0.0, 0.5):
            for sz in (0.0, 0.5):
                ty, tz = torch.floor(uy + sy), torch.floor(uz + sz)
                wk = torch.sin(np.pi * (uy + sy)) ** 2 * torch.sin(np.pi * (uz + sz)) ** 2
                h = ty * 12.9898 + tz * 78.233 + (2 * sy + sz) * 37.719
                o = torch.stack([torch.frac(torch.sin(h + c) * 43758.5453).abs() for c in (0.0, 1.3, 2.7)], -1) * N
                m = torch.clamp(torch.round(2 * np.pi * (ty + 0.5 - sy) / 2.5), min=1)  # tile centre varpi = (ty + 1/2 - sy) L
                ix = torch.remainder(m * N * phi / (2 * np.pi) + o[:, 0] + self.offset[0], N)
                iy = torch.remainder(N * (uy + sy) + o[:, 1] + self.offset[1], N)
                iz = torch.remainder(N * (uz + sz) + o[:, 2] + self.offset[2], N)
                # grid_sample: last grid dim is (W, H, D) = (box z, box y, box x); align_corners maps 0..N to -1..1.
                g = torch.stack([iz, iy, ix], -1) / N * 2 - 1
                for i, wt in ((i0, 1 - f), (i1, f)):
                    if wt <= 0:
                        continue
                    B = F.grid_sample(self._frame(i), g.view(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border",
                                      align_corners=True).view(3, -1) * (wt * wk)
                    out = B if out is None else out + B
                wsq = wk * wk if wsq is None else wsq + wk * wk
        # Only the turbulent part adds in variance; the ordered mean field is the same in every tile.
        mean = sum(self._mean[i] * wt for i, wt in ((i0, 1 - f), (i1, f)) if wt > 0)[:, None]
        out = mean + (out - mean) / torch.sqrt(wsq.clamp(min=1e-6))
        # Box axes to sky: x -> phi_hat, y -> varpi_hat, z -> spin axis.
        cph, sph = x1 / vp, x2 / vp
        ph_hat = -sph[:, None] * self.e1 + cph[:, None] * self.e2
        vp_hat = cph[:, None] * self.e1 + sph[:, None] * self.e2
        Bs = out[0][:, None] * ph_hat + out[1][:, None] * vp_hat + out[2][:, None] * self.a3
        b2 = (Bs[:, 0] ** 2 + Bs[:, 1] ** 2) / self.B2
        return b2.view(shp)
