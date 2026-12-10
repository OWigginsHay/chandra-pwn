"""Sky models whose brightness is known at any moment.

Both models draw every random choice when they are created, so rate(t) is a fixed, smooth function
of time. That gives exact truth at any in-between date.

Units: positions in Chandra pixels (0.492") from the field centre. rate(t) returns detected photons
per second per pixel in the 8 bands, for an on-axis observation at launch (no soft-response loss,
no blur). observe.py adds the instrument. t is a decimal year.

PWN       pulsar wind nebula (Vela-like or Crab-like): pulsar, equatorial rings or torus seen at an
          angle, wisps moving outward, two jets along the spin axis that whip (travelling kinks,
          precession, wind bending), knots moving down the jets, a halo, an external wind that
          pushes outer material, and an optional wall where jets and nebula pile up and brighten.
Remnant   young supernova remnant (Cas A, Kepler or Tycho-like): forward shock rim that expands and
          flattens and brightens against a wall, ejecta knots that move out, brighten when heated,
          then fade while their temperature changes, diffuse interior, optional ejecta jet and
          central point source.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from pipeline.sim import turb as _turb
from pipeline.sim.spectra import Tables

PIX = 0.492
C_KMS = 299792.458
T_REF = 2012.0  # reference year for positions
# Where Canvas.render runs: "cpu" (numpy/scipy) or a torch device such as "cuda". The GPU path gives
# the same image to float32 precision and is for fast movies and big batches in one process.
DEVICE = os.environ.get("SIM_DEVICE", "cpu")


def px_per_yr(v_kms: float, d_pc: float) -> float:
    """Apparent speed on the sky in pixels per year."""
    return v_kms / (4.74 * d_pc) / PIX


class Wiggle:
    """Smooth random function of time with zero mean and unit spread: a few slow sine waves."""

    def __init__(self, rng, pmin: float, pmax: float, n: int = 4):
        self.p = np.exp(rng.uniform(np.log(pmin), np.log(pmax), n))
        self.ph = rng.uniform(0, 2 * np.pi, n)
        self.a = rng.normal(size=n)
        self.a /= np.sqrt((self.a ** 2).sum() / 2)

    def __call__(self, t):
        t = np.asarray(t, float)
        return (self.a * np.sin(2 * np.pi * t[..., None] / self.p + self.ph)).sum(-1)


def turbulence(rng, G: int, slope: float = 11 / 3, kmin: float = 2.0, kmax: float | None = None) -> np.ndarray:
    """Gaussian random field on a G^3 grid with power spectrum P(k) ~ k^-slope (Kolmogorov: 11/3),
    from wavenumber kmin (cycles per box) up to kmax. Zero mean, unit spread. float32."""
    from scipy import fft
    k = fft.fftfreq(G) * G
    kz = fft.rfftfreq(G) * G
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    amp = np.where(kk >= kmin, np.maximum(kk, 1e-9) ** (-slope / 2), 0.0)
    if kmax is not None:
        amp *= np.exp(-(kk / kmax) ** 2)
    noise = rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)
    f = fft.irfftn(noise * amp, s=(G, G, G), workers=-1).astype(np.float32)
    return (f - f.mean()) / max(float(f.std()), 1e-12)


class Bursts:
    """Flickering as a sum of flares, for k independent spots.

    Reconnection releases energy in bursts: a fast rise, then a slower decay. Plasmoid sizes follow a
    power law, f(w) ~ w^-2 (Uzdensky et al. 2010; Sironi et al. 2016), so flare sizes do too: many
    small ones and a few big ones that dominate. Bigger plasmoids are larger, so their flares last
    longer (duration ~ sqrt(size) here). Output has mean ~1 with a steady floor `base`. Fully set by
    the seed, so the light curve at any time t is the same however you reach it.
    """

    def __init__(self, rng, k: int, rate, tau, base: float = 0.3, rise: float = 0.15,
                 t0: float = 1985.0, t1: float = 2040.0, cap: float = 8.0):
        rate = np.broadcast_to(np.asarray(rate, float), (k,))
        tau = np.broadcast_to(np.asarray(tau, float), (k,))
        n = rng.poisson(rate * (t1 - t0))
        M = max(int(n.max()), 1)
        self.tk = np.full((k, M), np.inf)
        self.amp = np.zeros((k, M))
        self.tau = np.ones((k, M))
        for i in range(k):
            a = np.minimum((1 - rng.random(n[i])) ** -1.0, cap)  # pdf ~ a^-2 above 1
            self.tk[i, :n[i]] = rng.uniform(t0, t1, n[i])
            self.amp[i, :n[i]] = a
            self.tau[i, :n[i]] = tau[i] * np.sqrt(a)
        self.norm = np.maximum((self.amp * self.tau * (1 + rise)).sum(1) / (t1 - t0), 1e-12)
        self.base, self.rise = base, rise

    def __call__(self, t):
        t = np.broadcast_to(np.asarray(t, float), self.norm.shape)[:, None]
        x = t - self.tk
        g = np.where(x >= 0, np.exp(-np.maximum(x, 0) / self.tau), np.exp(np.minimum(x, 0) / (self.rise * self.tau)))
        return self.base + (1 - self.base) * (self.amp * g).sum(1) / self.norm


def doppler_time(beta, cos_t):
    """How much faster a source moving at beta (cos_t toward us) appears to vary: 1 / (G (1 - beta cos_t))."""
    beta = np.asarray(beta, float)
    return np.sqrt(1 - beta ** 2) / (1 - beta * np.asarray(cos_t, float))


class Canvas:
    """Collects weighted points with a blur width and band shares, then draws them.

    Points are grouped by blur width in half-octave steps; each group is spread onto the grid
    (bilinear) and blurred once for all 8 bands."""

    def __init__(self, n: int):
        self.n = n
        self.groups: dict[int, list] = {}

    def add(self, x, y, w, sigma, spec):
        x, y, w = (np.atleast_1d(np.asarray(a, float)).ravel() for a in (x, y, w))
        sigma = np.broadcast_to(np.asarray(sigma, float), x.shape)
        spec = np.asarray(spec, float)
        spec = np.broadcast_to(spec, x.shape + (8,)) if spec.ndim == 1 else spec.reshape(-1, 8)
        k = np.isfinite(x) & np.isfinite(y) & (w > 0)
        if not k.any():
            return
        b = np.clip(np.round(2 * np.log2(np.maximum(sigma[k], 0.5) / 0.5)), 0, 14).astype(int)
        for g in np.unique(b):
            m = b == g
            self.groups.setdefault(int(g), []).append((x[k][m], y[k][m], w[k][m], spec[k][m]))

    def _levels(self):
        """Per blur group: blur width sg, grid factor k (wide blurs are drawn on an n/k grid)."""
        n = self.n
        for g, parts in self.groups.items():
            x = np.concatenate([p[0] for p in parts]) + n / 2 - 0.5
            y = np.concatenate([p[1] for p in parts]) + n / 2 - 0.5
            ws = np.concatenate([p[2] for p in parts])[:, None] * np.concatenate([p[3] for p in parts])
            sg = 0.5 * 2 ** (g / 2)
            k = 1
            while sg / (2 * k) >= 3 and k < 8 and n % (2 * k) == 0:
                k *= 2
            yield g, sg, k, x, y, ws

    def render(self) -> np.ndarray:
        if DEVICE != "cpu":
            return self.render_torch(DEVICE).cpu().numpy().astype(np.float64)
        n = self.n
        out = np.zeros((8, n, n), np.float64)
        coarse = {}  # k -> summed coarse image; upscaled once per k (the upscale is linear)
        for g, parts in self.groups.items():
            x = np.concatenate([p[0] for p in parts]) + n / 2 - 0.5
            y = np.concatenate([p[1] for p in parts]) + n / 2 - 0.5
            w = np.concatenate([p[2] for p in parts])
            s = np.concatenate([p[3] for p in parts])
            sg = 0.5 * 2 ** (g / 2)
            # Wide blurs lose nothing on a coarser grid: draw at n/k, blur, then scale back up.
            k = 1
            while sg / (2 * k) >= 3 and k < 8 and n % (2 * k) == 0:
                k *= 2
            if k == 1:
                img = _splat(x, y, w[:, None] * s, n)
                out += gaussian_filter(img, (0, sg, sg), mode="constant", truncate=3.5) if g > 0 else img
            else:
                m = n // k
                img = _splat((x - (k - 1) / 2) / k, (y - (k - 1) / 2) / k, w[:, None] * s, m)
                sc = np.sqrt(max((sg / k) ** 2 - 0.25, 0.25))  # the coarse cells already spread ~k/2
                img = gaussian_filter(img, (0, sc, sc), mode="constant", truncate=3.5)
                coarse[k] = coarse.get(k, 0) + img
        for k, img in coarse.items():
            out += zoom(img.astype(np.float32), (1, k, k), order=1, grid_mode=True, mode="grid-constant") / k ** 2
        return out

    def render_torch(self, device="cuda"):
        """Same image as render(), on a torch device; returns a float32 tensor [8, n, n] on that device."""
        import torch
        import torch.nn.functional as F
        n = self.n
        out = torch.zeros(8, n, n, device=device)
        coarse = {}
        for g, sg, k, x, y, ws in self._levels():
            m = n // k
            if k > 1:
                x, y = (x - (k - 1) / 2) / k, (y - (k - 1) / 2) / k
            xyw = np.empty((len(x), 10), np.float32)
            xyw[:, 0], xyw[:, 1], xyw[:, 2:] = x, y, ws
            img = _splat_torch(torch.from_numpy(xyw).to(device, non_blocking=True), m)
            sc = sg if k == 1 else np.sqrt(max((sg / k) ** 2 - 0.25, 0.25))
            if g > 0 or k > 1:
                img = _blur_torch(img, sc)
            if k == 1:
                out += img
            else:
                coarse[k] = coarse.get(k, 0) + img
        for k, img in coarse.items():
            up = F.interpolate(F.pad(img[None], (1, 1, 1, 1)), scale_factor=k, mode="bilinear", align_corners=False)[0]
            out += up[:, k:-k, k:-k] / k ** 2  # zero border: matches scipy's grid-constant edge
        return out


def _splat_torch(xyw, n):
    """xyw [P, 10] = x, y, 8 band weights. Out-of-grid corners get zero weight (no masking: no GPU sync)."""
    import torch
    x, y, ws = xyw[:, 0], xyw[:, 1], xyw[:, 2:]
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    xs = torch.cat([x0, x0 + 1, x0, x0 + 1])
    ys = torch.cat([y0, y0, y0 + 1, y0 + 1])
    f = torch.cat([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    ok = (xs >= 0) & (xs < n) & (ys >= 0) & (ys < n)
    idx = (ys.clamp(0, n - 1) * n + xs.clamp(0, n - 1))
    w = ws.repeat(4, 1) * (f * ok)[:, None]
    img = torch.zeros(n * n, 8, device=xyw.device)
    img.index_add_(0, idx, w)
    return img.T.reshape(8, n, n)


def _blur_torch(img, sg):
    """Separable Gaussian blur of [8, n, n], zero outside, kernel cut at 3.5 sigma (as scipy)."""
    import torch
    import torch.nn.functional as F
    r = int(3.5 * sg + 0.5)
    t = torch.arange(-r, r + 1, device=img.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (t / sg) ** 2)
    kern /= kern.sum()
    a = img[:, None]
    a = F.conv2d(a, kern.view(1, 1, 1, -1), padding=(0, r))
    a = F.conv2d(a, kern.view(1, 1, -1, 1), padding=(r, 0))
    return a[:, 0]


def _splat(x, y, ws, n):
    """Bilinear spread of points with per-band weights ws [P, 8] onto an [8, n, n] grid.

    One bincount per band over all four corners at once, each written straight into its band."""
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    xs = np.concatenate([x0, x0 + 1, x0, x0 + 1])
    ys = np.concatenate([y0, y0, y0 + 1, y0 + 1])
    f = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    ok = (xs >= 0) & (xs < n) & (ys >= 0) & (ys < n)
    idx = (ys * n + xs)[ok]
    f = f[ok]
    corner = np.flatnonzero(ok) % len(x)
    img = np.empty((8, n * n))
    for b in range(8):
        img[b] = np.bincount(idx, ws[corner, b] * f, minlength=n * n)
    return img.reshape(8, n, n)


def _unit(a):
    return np.array([np.cos(a), np.sin(a)])


class Wall:
    """A flat boundary in the field: n . x = d. Material beyond it is held back and piles up."""

    def __init__(self, normal_angle: float, d: float):
        self.nv = _unit(normal_angle)
        self.tv = np.array([-self.nv[1], self.nv[0]])
        self.d = d

    def depth(self, x, y):
        """How far past the wall, pixels (negative = in front of it)."""
        return x * self.nv[0] + y * self.nv[1] - self.d


class PWN:
    def __init__(self, rng: np.random.Generator, n: int, kind: str = "vela"):
        self.n, self.kind = n, kind
        U = rng.uniform
        # Archetype (see the class docstring of the module):
        #   torus_jet  young nebula inside its remnant, roughly centred on the pulsar (Vela, Crab)
        #   confined   one side runs into nearby dense gas a short way out: that jet is stopped,
        #              turned back and spread into fingers, heating gas clumps where it hits, while
        #              the other jet runs long and turns diffuse (PSR B1509-58 / MSH 15-52, RCW 89)
        #   crushed    the remnant's reverse shock has pushed the nebula off to one side, leaving a
        #              big faint relic joined to the pulsar by a trail (Vela X, G327.1-1.1)
        self.arch = {"vela": "torus_jet", "crab": "torus_jet", "b1509": "confined"}.get(kind)
        if self.arch is None:
            self.arch = str(rng.choice(["torus_jet", "torus_jet", "confined", "crushed"]))
        tmpl = kind if kind in ("vela", "crab") else ("crab" if kind == "b1509" else str(rng.choice(["vela", "crab"])))
        vela = tmpl == "vela"
        if kind in ("vela", "crab"):
            self.d = U(250, 350) if vela else U(1800, 2400)
            self.nh = U(0.01, 0.06) if vela else U(0.25, 0.45)
            self.rate_total = np.exp(U(np.log(3), np.log(20))) if vela else np.exp(U(np.log(600), np.log(3000)))
            self.size_scale = 1.0 if vela else 2000 / self.d
        elif kind == "b1509":
            self.d = U(4500, 6000)
            self.nh = U(0.8, 1.2)
            self.rate_total = np.exp(U(np.log(15), np.log(80)))
            self.size_scale = 2000 / self.d * U(2.5, 4.0)  # a very powerful pulsar: a big nebula
        else:
            self.d = float(np.exp(U(np.log(250), np.log(6000))))
            self.nh = 0.01 + U(0.1, 0.5) * self.d / 1000
            self.rate_total = float(np.exp(U(np.log(1), np.log(500))))
            self.size_scale = (300 if vela else 2000) / self.d * U(0.6, 1.6)
        self.tab = Tables(self.nh)
        half = 0.46 * n
        # Spin axis: position angle on the sky and inclination to the line of sight.
        self.psi = U(0, 2 * np.pi)
        # Named targets keep their measured inclination (torus fits, Ng & Romani 2004: Crab 63 deg,
        # Vela 64 deg); generic nebulae take any.
        self.inc = np.radians(U(58, 68) if kind in ("crab", "vela") else U(30, 80))
        a3 = np.array([np.sin(self.inc) * np.cos(self.psi), np.sin(self.inc) * np.sin(self.psi), np.cos(self.inc)])
        e1 = np.array([-np.sin(self.psi), np.cos(self.psi), 0.0])
        e2 = np.cross(a3, e1)
        self.a3, self.e1, self.e2 = a3, e1, e2
        # Magnetic tilt alpha (angle between magnetic and spin axes). The striped wind, where opposite
        # fields meet and annihilate, fills only latitudes within +-alpha of the equator, so that is
        # where the energy is released: torus thickness (and the stacked rings' offset) scale with
        # alpha. The poles keep a one-way field that is pinched into jets: stronger jets at small alpha.
        self.alpha = np.radians(U(10, 80))
        sa = np.sin(self.alpha)

        def tube():
            return float(np.clip((0.05 + 0.12 * sa) * U(0.85, 1.15), 0.05, 0.18))
        # Rings and tori: glowing, transparent tubes of shocked wind around the spin axis. Two layouts
        # (torus fits of Ng & Romani 2004, astro-ph/0310155):
        #   plane    Crab-like: inner ring r~16" and torus r~41", nearly co-planar, ratio ~2.6.
        #   stacked  Vela-like: two equal rings r~21", offset above and below the equator
        #            (projected separation ~12", so offset ~0.3 r along the axis).
        # Tube cross-section is Gaussian, sigma ~0.14-0.19 r. Post-shock flow beta ~0.45-0.55, so
        # Doppler boosting makes the near half 5-20x brighter than the far half, which fades into
        # the background. The far half is dimmer, not absorbed: the gas is transparent in X-rays.
        # Inside the termination shock the wind has not been shocked yet and gives no light.
        # Generic nebulae get a physical history (pipeline/sim/evolve.py, Olmi & Bucciantini 2023): supernova
        # energy, ejecta mass, gas density, pulsar spin-down and age. A young nebula's termination shock
        # then follows from its age and power instead of a size drawn per template. Crushed ones are past
        # the reverse shock's arrival; their size stays drawn (no closed form after that).
        self.evo = None
        if kind == "pwn":
            from pipeline.sim import evolve as _ev
            self.evo = _ev.sample(np.random.default_rng(int(rng.integers(2 ** 62))),
                                  "old" if self.arch == "crushed" else "young")
        ring = (U(15, 25) if vela else U(30, 45)) / PIX * self.size_scale
        if kind == "crab":
            # Measured: the Crab's outer torus has r = 41.33" (Ng & Romani 2004, Table 1) at d = 2 kpc. Keep the
            # draw above (so later draws stay put) for a +-5% spread.
            ring = 41.33 * (1 + 0.05 * (ring * PIX / self.size_scale - 37.5) / 7.5) / PIX * self.size_scale
        if self.evo is not None and "R_ts_pc" in self.evo:
            ring = 2.6 * self.evo["R_ts_pc"] / (PIX / 206265 * self.d)  # torus at ~2.6 R_ts (Crab)
            self.size_scale = ring / (37.5 / PIX)  # jets scale with the torus, as for the templates
        # Cap at 0.4 of the half-field (was 0.25, which held every Crab at 29" against the real 41"; data/ml/
        # journey/torus-profile-real-vs-sim.png).
        ring = float(np.clip(ring, 6.0, 0.4 * half))
        # Vela-type double rings: two identical rings offset symmetrically along the spin axis (Helfand,
        # Gotthelf & Halpern 2001; fit by Ng & Romani 2004: r = 21.25", projected separation 11.6", so
        # offset ~0.3 r). Ng & Romani suggest the rings come from pair plasma of each magnetic pole and
        # merge into one thicker equatorial torus as the tilt alpha approaches 90 deg.
        # The pole-per-ring reading is Ng & Romani's interpretation, not a fit result, and relativistic
        # MHD runs give two Doppler-bright arcs at high obliquity too, so the offset is not tied to alpha.
        p_stack = 0.75 if vela else (0.0 if kind == "crab" else 0.2)  # the Crab fits the plane layout
        self.layout = "stacked" if rng.random() < p_stack else "plane"
        if self.layout == "stacked":
            h = U(0.2, 0.4) * ring
            w1 = U(0.4, 0.6)
            self.tori = [dict(R=ring, a=tube() * ring, h=h, wt=w1),
                         dict(R=ring * U(0.9, 1.15), a=tube() * ring, h=-h * U(0.8, 1.2), wt=1 - w1)]
            self.R_ts = ring * U(0.5, 0.8)
        else:
            self.R_ts = ring / U(2.2, 3.0)
            # Inner ring share: measured on the real Crab stack, the inner ring stands 1.24x above the torus
            # in a jets-masked profile; the old share (0.1-0.3) gave 1.5-2.0x, 0.4 of it gives 1.26-1.33x
            # (pipeline/sim/torus_metrics.py, PHYSICS.md 16).
            w1 = U(0.1, 0.3) * 0.4
            self.tori = [dict(R=self.R_ts, a=tube() * self.R_ts, h=0.0, wt=w1),
                         dict(R=ring, a=tube() * ring, h=0.0, wt=1 - w1)]
        for tr in self.tori:
            m = int(np.clip(30 * tr["R"] * max(tr["a"], 1), 8000, 150000))
            tr["phi"] = U(0, 2 * np.pi, m)
            tr["dr"], tr["dz"] = rng.normal(0, tr["a"], m), rng.normal(0, tr["a"], m)
            tr["sig"] = max(1.0, 0.5 * tr["a"])
            tr["ph0"] = U(0, 2 * np.pi)
            # Real rings are not clean tubes: radius, height and thickness wander around the ring,
            # brightness is clumpy on small scales, and some stretches are missing. All of this is
            # fixed in the gas and drifts slowly.
            mm = np.arange(1, 9)
            # Coherent change of a whole arc: Vela's outer arc moved ~2" and dimmed 19% in 7 months
            # while staying smooth (Pavlov et al. 2001, ApJ 556 L41). The bright ridge is a pattern
            # (where the flow is compressed and Doppler-boosted), so it can drift at ~0.02c while the
            # plasma streams through it at ~0.4c.
            # Radius wobble: Vela's outer arc moved ~2" (~0.1 R) in months; the Crab torus shows no such
            # shifts, and the real Crab's month-scale change is at the instrument floor, so <1% of R.
            tr["coh"] = (Wiggle(rng, 0.3, 2.5, 3), Wiggle(rng, 0.3, 2.5, 3),
                         U(0.1, 0.25) if vela else U(0.03, 0.1), U(0.03, 0.08) if vela else U(0.002, 0.008))
            tr["shp"] = dict(r=rng.normal(0, 1, 8) * U(0.02, 0.07) / mm ** 0.7,
                             w=rng.normal(0, 1, 8) * U(0.15, 0.4) / mm ** 0.5,
                             z=rng.normal(0, 1, 8) * U(0.02, 0.06) / mm ** 0.7,
                             ph=U(0, 2 * np.pi, (3, 8)), drift=Wiggle(rng, 3.0, 20.0, 3),
                             fine=rng.normal(0, 1, 22) * U(0.06, 0.16) * (0.5 if vela else 1.0) / np.sqrt(np.arange(9, 31) / 9),
                             fph=U(0, 2 * np.pi, 22),
                             gaps=[(U(0, 2 * np.pi), U(0.1, 0.5), U(0.3, 0.8) if vela else U(0.5, 0.97))
                                   for _ in range(int(rng.integers(0, 2 if vela else 4)))])
            if kind == "crab":
                tr["shp"]["gaps"] = []  # the real Crab torus is continuous (along-ring clumpiness 4.7%, PHYSICS.md 16)
        # Beads: the inner ring of the Crab is a chain of about two dozen compact knots that flicker
        # over weeks to months but stay in place (Weisskopf et al. 2000; Hester et al. 2002). Giant
        # plasmoids from reconnection where the wind is shocked explain them: chains merge until
        # about pi / beta_rec remain (beta_rec ~0.05-0.15, so ~20-60), each flickering on about the
        # light-crossing time of the shock (Cerutti & Giacinti 2021, 2111.04337). Only strongly
        # magnetised nebulae show separate beads; weaker ones look like a smooth ring. Vela has a few.
        lc_yr = self.R_ts * PIX / 206265 * self.d / 0.3066  # light-crossing time of the shock, years
        self.lc_yr = lc_yr
        # Coherent wind pulses (PHYSICS.md section 6): a change in the wind reaches the whole ring at
        # once in the pulsar's frame, so we see it sweep from the near edge round both sides to the
        # far edge, delayed by (z_near - z) / c. Weeks-long, a few per decade, modest.
        pt = np.cumsum(rng.exponential(1 / U(0.2, 1.0), 40)) + 1995
        pt = pt[pt < 2035]
        self.pulses = (pt, np.minimum((1 - rng.random(len(pt))) ** -1.0, 4) * U(0.05, 0.15),
                       U(0.02, 0.1, len(pt)))
        # Rarely the engine itself steps up (PSR B0540-69: spin-down rate +36%, nebula +32% over
        # years, pulsar steady; Ge et al. 2019). The nebula answers over its flow time.
        self.engine = (U(2000, 2025), U(0.1, 0.4)) if rng.random() < 0.15 else None
        bead_rings = [self.tori[0]] if self.layout == "plane" else list(self.tori)
        has_beads = rng.random() < (0.25 if vela else 0.85)  # calibrated: real Vela rings look even
        for tr in bead_rings:
            if not has_beads:
                break
            K = int(np.pi / U(0.08, 0.2)) if not vela else int(rng.integers(2, 9))
            ph = 2 * np.pi * (np.arange(K) + U(-0.3, 0.3, K)) / K + U(0, 2 * np.pi)
            tr["beads"] = dict(phi=ph, drift=rng.normal(0, 0.02, K), len=2 * np.pi * tr["R"] / K * U(0.3, 0.8, K),
                               amp=rng.lognormal(0, 0.5, K), sig=U(0.6, 1.2),
                               P=np.exp(U(np.log(0.3 * lc_yr + 0.02), np.log(3 * lc_yr + 0.05), (K, 3))),
                               ph=U(0, 2 * np.pi, (K, 3)), a=rng.normal(0, 1, (K, 3)),
                               burst=Bursts(rng, K, rate=U(1.0, 3.0) / (lc_yr + 0.02), tau=U(0.2, 0.8) * lc_yr + 0.01,
                                            base=U(0.35, 0.6)),
                               jit=rng.normal(0, 1.3, (K, 2)))
        self.R1 = min(tr["R"] for tr in self.tori)
        self.R2 = max(tr["R"] + 2 * tr["a"] for tr in self.tori)
        self.flow_beta = U(0.35, 0.6)
        # Ring photon index: Crab torus ~1.8-2.0 (Mori et al. 2004), Vela inner nebula ~1.3-1.6.
        self.g_r = U(1.3, 1.6) if vela else U(1.85, 2.0)
        # Synchrotron cooling: t_cool ~ 100 yr (B/100 uG)^-1.5 (E/1 keV)^-0.5, so the highest-energy
        # electrons die first as they flow out. The spectrum steepens with distance and the nebula
        # looks smaller in hard X-rays than soft (NuSTAR sees the Crab shrink with energy).
        self.cool_ring = U(0.2, 0.5)  # legacy, unused: cooling now comes from _dgam (PHYSICS.md section 4)
        # First-principles cooling. Spin-down power Edot (erg/s) sets the shock radius by pressure
        # balance, Edot / (4 pi c r_ts^2) = P, and the nebular field by equipartition, B^2 / 8pi = P / 2.
        # The field and the flow time to radius r set the energy E_b above which electrons have
        # already lost their energy. See PHYSICS.md sections 1, 3 and 4.
        self.Edot = {"vela": 6.9e36, "crab": 4.6e38, "b1509": 1.8e37}.get(kind) or float(10 ** U(35.5, 38.5))
        if self.evo is not None:
            self.Edot = self.evo["Edot"]
        self.pc_px = PIX / 206265 * self.d
        r_cm = max(self.R_ts * self.pc_px, 1e-4) * 3.086e18
        self.B_eq = float(np.sqrt(4 * np.pi * self.Edot / (4 * np.pi * 2.998e10 * r_cm ** 2)))
        self.B_neb = self.B_eq * U(0.25, 0.65)  # low-sigma flow: field below equipartition
        self.t1_syn = 55.0 * (self.B_neb / 1e-4) ** -1.5  # years, synchrotron loss time of 1 keV emitters
        # Flow speed (c) where Kennel-Coroniti deceleration gives way to mixing. Vela's compact nebula
        # sits inside a remnant whose reverse shock has already crushed the old nebula (Vela X), so its
        # outer flow stalls and electrons linger: slower floor than the freely expanding Crab.
        self.v_floor = U(0.005, 0.03) if vela else U(0.03, 0.12)
        # Injection index of the diffuse nebula: Crab inner nebula ~1.9 (Mori et al. 2004), Vela ~1.5.
        self.halo_g0, self.halo_dg = (U(1.4, 1.6), U(0.1, 0.35)) if vela else (U(1.75, 1.95), U(0.4, 0.8))
        self.ring_mod = [(m, U(0.1, 0.35) * (0.5 if vela else 1.0) / m ** 0.5, Wiggle(rng, 0.3, 4.0, 3), U(0, 2 * np.pi)) for m in range(1, 9)]
        # Inner knot (Crab-like): small, flickering spot just off the pulsar on the jet side.
        self.inner_knot = rng.random() < (0.3 if vela else 0.8)
        self.knot_off = U(0.4, 1.5) / PIX
        self.knot_var = Wiggle(rng, 0.1, 1.0, 3)
        self.knot_burst = Bursts(rng, 1, rate=U(2, 8), tau=U(0.03, 0.2), base=U(0.5, 0.75))
        # Wisps: arcs born at the termination shock that run outward and fade.
        self.wisp_v = px_per_yr(U(0.2, 0.5) * C_KMS, self.d)
        per = U(0.3, 1.5) if vela else U(0.08, 0.4)
        tb = np.cumsum(rng.exponential(per, 400)) + 1995
        self.wisp_born = tb[tb < 2030]
        # Wisp strengths from the same power law as flares (few big, many small); mean ~1.
        self.wisp_amp = np.minimum((1 - rng.random(len(self.wisp_born))) ** -1.0, 3) / (1 + np.log(3)) * (0.3 if vela else 1.0)
        self.wisp_span = U(0.6, 1.6, len(self.wisp_born))
        self.wisp_mid = rng.normal(0, 0.5, len(self.wisp_born))
        self.wisp_lump = rng.normal(0, 1, (len(self.wisp_born), 4)) * U(0.3, 0.7)
        self.wisp_lph = U(0, 2 * np.pi, (len(self.wisp_born), 4))
        self.wisp_h = np.array([self.tori[i]["h"] for i in rng.integers(len(self.tori), size=len(self.wisp_born))])
        # Jets, per side (Pavlov et al. 2003, astro-ph/0305510; Kargaltsev et al. 2015, 1507.03662):
        #   inner jet  bright, straight, narrow; appears a few arcsec out and stops near the outer arc.
        #   outer jet  ~15-40x dimmer per area, up to ~100" (Vela), constant width (~7" at 300 pc),
        #              shifts sideways at ~0.1-0.6c over weeks (kink instability), blobs move out
        #              at 0.3-0.6c and fade in days to weeks (sausage instability), the end is bent by
        #              the remnant's wind and frays into strands and a soft mist.
        # The two sides need not match: in Vela the brighter outer jet is on the opposite side from
        # the brighter inner jet, so each side gets its own random strength.
        self.jets = []
        scale = self.size_scale
        lproj = (U(50, 110) if vela else U(30, 70)) / PIX * scale * np.sin(self.inc)
        # PSR B1509-58's southeast jet is the brightest, longest thing in its nebula: ~4 pc, with the
        # nebula elongated along it (Gaensler et al. 2002; DeLaney et al. 2006).
        b1509 = kind == "b1509"
        if b1509:
            lproj *= U(1.6, 2.2)
        # Often only one inner jet is seen clearly (Vela, many others): the other is far fainter.
        weak_side = int(rng.choice([1, -1])) if rng.random() < 0.6 else 0
        for side in (1, -1):
            beta = U(0.3, 0.7)
            cos_t = side * np.cos(self.inc)
            app = beta * np.sin(self.inc) / (1 - beta * cos_t)  # apparent speed / c
            s_in0 = self.R_ts * U(0.2, 0.5)
            s_in1 = ring * U(0.5, 0.9) * np.sin(self.inc) + s_in0
            L = max(min(lproj * U(0.6, 1.2), half * 0.95 - s_in1), 10.0)
            kinks = []
            for m in range(rng.integers(1, 4)):
                lam = L * U(0.3, 1.2)
                vw = px_per_yr(U(0.1, 0.6) * C_KMS, self.d)  # sideways pattern speed
                kinks.append((U(0.04, 0.2) * L / (m + 1), lam, lam / max(vw, 1e-3), U(0, 2 * np.pi)))
            # MHD zones along the jet (PHYSICS.md section 7). A disturbance crosses the jet radius in
            # t_A = R_jet / v_A, much shorter than the flow time down the whole jet, so a stretch
            # halfway out can pinch or kink on its own clock. Compression multiplies the field by
            # (1 + d); at a fixed photon energy synchrotron brightness goes as B^Gamma (photon index
            # Gamma = (p+1)/2), so it brightens with no colour change. The total jet flux is held
            # fixed: zones take turns lighting up (PSR B1509-58: 4 clumps in 2000, 2 in 2003, steady flux).
            r_jet_pc = 0.5 * max(1.5, U(4.0, 7.0) * scale) * PIX / 206265 * self.d
            v_A = U(0.05, 0.3)
            t_A = r_jet_pc * 3.26 / v_A  # years
            zboost = 1.6 if self.arch == "confined" else 1.0
            zones = [dict(q0=U(0.1, 0.9), w=U(0.04, 0.12), dB=U(0.15, 0.4) * zboost,
                          osc=Wiggle(rng, 2 * t_A, 8 * t_A, 3), kink=U(0.5, 2.0) * zboost,
                          kosc=Wiggle(rng, 2 * t_A, 8 * t_A, 2), v_pat=U(0.0, 0.1))
                     for _ in range(int(rng.integers(2, 6)))]
            knot_rate = U(5, 30) if vela else U(2, 10)
            kt = np.cumsum(rng.exponential(1 / knot_rate, 2000)) + 1995
            kt = kt[kt < 2030]
            nstr = int(rng.integers(2, 6))
            self.jets.append(dict(
                side=side, beta=beta, cos_t=cos_t, L=L, p=U(1.0, 2.0), kinks=kinks,
                inner=(s_in0, s_in1), inner_w=U(1.2, 2.5), inner_amp=rng.lognormal(0, 0.5),
                inner_flick=Wiggle(rng, 0.05, 1.0, 3),
                inner_weak=U(0.02, 0.2) if side == weak_side else 1.0,
                # Bends along the inner jet (anchored at both ends), slowly changing.
                inner_c=rng.normal(0, 1, 3) * U(0.03, 0.12) / np.arange(1, 4) ** 1.5, inner_cph=U(0, 2 * np.pi, 3),
                inner_wig=Wiggle(rng, 0.3, 3.0, 2),
                # A few compact knots along it that flicker in place, on a faint base.
                inner_base=U(0.1, 0.5), inner_kpos=U(0.05, 0.95, 5), inner_kamp=rng.lognormal(0, 0.6, 5),
                inner_kw=U(0.03, 0.1, 5), inner_kP=np.exp(U(np.log(0.05), np.log(1.0), 5)),
                inner_kb=Bursts(rng, 5, rate=U(1, 6), tau=U(0.03, 0.3), base=U(0.55, 0.8)),
                inner_kph=U(0, 2 * np.pi, 5),
                outer_amp=rng.lognormal(0, 0.7), dim=U(1 / 5, 1 / 2) if b1509 else U(1 / 40, 1 / 15),
                prec_amp=np.radians(U(0, 10)), prec=Wiggle(rng, 0.5, 8.0, 3),
                # Sprinkler: the launch direction turns (helix, Vela tau ~122 d) and wanders; gas moves
                # out ballistically, so what is at distance s now was launched at t - s/v.
                hel_P=float(np.exp(U(np.log(0.15), np.log(1.5)))) if rng.random() < 0.6 else 1e6,
                hel_ph=U(0, 2 * np.pi), hel_wan=U(0.3, 2.0), cone=np.radians(U(2.0, 8.0)), grow=U(0.0, 1.5),
                bend=Wiggle(rng, 1.0, 10.0, 3), bend_amp=U(0, 0.25) * L, bend0=rng.normal(0, 0.15) * L,
                width=max(1.5, U(4.0, 7.0) * scale), g0=U(1.2, 1.5), dg=U(0.1, 0.5),
                knot_t=kt, knot_v=px_per_yr(app * C_KMS, self.d) * U(0.7, 1.0),
                knot_amp=rng.lognormal(0.7, 0.4, len(kt)),
                knot_life=np.exp(U(np.log(0.01), np.log(0.15), len(kt))) * (1 if vela else 3),
                knot_w=U(2, 5, len(kt)) * scale, flick=Wiggle(rng, 0.05, 1.0, 3),
                # Fraying end: where it starts (share of length); strands with their own spread and wiggle.
                fray_q=U(0.5, 0.8), strands=[(rng.normal(0, 1) * U(0.08, 0.25) * L, U(1.2, 2.5),
                                              Wiggle(rng, 0.05, 0.5, 2), U(0.03, 0.08) * L, U(0.5, 1.5))
                                             for _ in range(nstr)],
                mist=U(0.3, 0.6),
                zones=zones,
            ))
            # The helix pitch (flow speed x turn period) must be a good part of the jet length (Vela:
            # 40" pitch on a ~100" jet). Shorter pitches scramble the jet into noise within weeks.
            jj = self.jets[-1]
            jj["hel_P"] = max(jj["hel_P"], U(0.3, 0.8) * L / max(jj["knot_v"], 1e-3))
        # Diffuse nebula: most of the light (the jets are ~1% of the Vela nebula's X-rays). A lopsided,
        # kidney-shaped 3D cloud around the rings, empty inside the termination shock, plus a much
        # larger, fainter outer nebula off to one side, fed by the outer jet (Pavlov et al. 2003).
        # The reverse shock of the remnant hits from one side first, so real nebulae are lopsided and
        # often off-centre; "crushed" ones are pushed well away from the pulsar (Eagle 2026 review).
        # Voxel nebula. The diffuse glow is most of the light and, in real Chandra stacks, is wispy:
        # thin sheets and filaments of field and particles, seen through each other. Built once per sky:
        #   envelope   lopsided, stretched along the spin axis (hoop stress), flat-topped with a
        #              ragged edge; empty inside the termination shock
        #   texture    Kolmogorov turbulence (lognormal brightness) plus thin sheets where a second
        #              field crosses zero (sheets seen edge-on project into wisps)
        #   bays       dark channels cutting in from the edge near the equator, where dense gas
        #              is held against the nebula (the Crab's east and west bays)
        #   colour     each line of sight gets the brightness-weighted photon index of its voxels,
        #              steepening with distance from the pulsar (cooling)
        push = _unit(U(0, 2 * np.pi))
        shift = U(0, 0.5) if self.arch != "crushed" else U(1.0, 2.5)
        self.elong = U(1.2, 1.6)
        ax = np.array([U(0.8, 1.3), U(0.8, 1.3), U(0.8, 1.2)]) * self.R2 * (U(1.1, 1.6) if vela else U(1.5, 2.0))  # calibrated: real r50
        G = 160
        Lbox = float(min(0.95 * n, max(6.0 * ax.max() * self.elong, 60.0) + 2 * shift * self.R2))
        ax *= min(1.0, (Lbox / 2 - shift * self.R2) / (2.6 * ax.max() * self.elong))  # keep the cloud inside the box
        vox = Lbox / G
        c1 = (np.arange(G) + 0.5) * vox - Lbox / 2
        ctr = np.array([*(push * shift * self.R2), 0.0])
        X, Y, Z = np.meshgrid(c1 + ctr[0], c1 + ctr[1], c1, indexing="ij")  # sky x, sky y, line of sight
        q = np.stack([X - ctr[0], Y - ctr[1], Z], -1).astype(np.float32)
        qa = q @ self.a3.astype(np.float32)
        qb = q - qa[..., None] * (1 - 1 / self.elong) * self.a3.astype(np.float32)
        r_env = np.sqrt(((qb / ax.astype(np.float32)) ** 2).sum(-1))
        f_big = turbulence(rng, G, slope=4.0, kmin=1.0, kmax=4.0)
        f_med = turbulence(rng, G, slope=11 / 3, kmin=2.0)
        f_sheet = turbulence(rng, G, slope=3.0, kmin=3.0)
        r_env = r_env * np.exp(-U(0.15, 0.3) * f_big)  # ragged, lumpy edge
        r_lumpy = r_env.astype(np.float32)  # the flow's ejecta boundary follows the same ragged edge (nebflow.py)
        pw = U(2.5, 4.0)
        env = np.exp(-0.5 * r_env ** pw)
        edge = np.clip((Lbox / 2 - np.abs(c1)) / (0.12 * Lbox), 0, 1) ** 2  # fade to zero at the box walls
        env *= edge[:, None, None] * edge[None, :, None] * edge[None, None, :]
        rp = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)  # distance from the pulsar
        env *= 1 / (1 + np.exp(-(rp - self.R_ts * U(0.9, 1.2)) / max(1.0, 0.1 * self.R_ts)))
        for _ in range(int(rng.integers(0, 5))):
            phb = U(0, 2 * np.pi)
            ub = (np.cos(phb) * self.e1 + np.sin(phb) * self.e2 + rng.normal(0, 0.15, 3)).astype(np.float32)
            ub /= np.linalg.norm(ub)
            along = q @ ub
            dline = np.sqrt(np.maximum((q ** 2).sum(-1) - along ** 2, 0))
            wb, Rb = U(0.15, 0.35) * self.R2, U(0.6, 1.1) * self.R2
            env *= 1 - U(0.5, 0.9) * np.exp(-0.5 * (dline / wb) ** 2) / (1 + np.exp(np.clip(-(along - Rb) / (0.1 * self.R2), -60, 60)))
        sig_t = U(0.25, 0.5)  # calibrated: real Vela/Crab stacks show texture ~0.08-0.10 (pipeline.sim.calibrate)
        sheet_w = U(0.1, 0.25)
        emis = env * (np.exp(sig_t * f_med - 0.5 * sig_t ** 2) + U(0.2, 0.7) * np.exp(-0.5 * (f_sheet / sheet_w) ** 2))
        # Patchy spectra too: local field strength and particle age vary, so the index wanders by ~0.1-0.25.
        # Cooling from first principles (_dgam): the brighter, higher-field cells are also the softer
        # ones once electrons are old enough to have cooled. Plus a little age scatter from mixing.
        age_sc = U(0.05, 0.15)
        gam = self.halo_g0 + self._dgam(rp, 0.5 * sig_t * f_med) + age_sc * f_big
        # Kept for the turbulent-field haze (_halo_turb): envelope, mixing-age scatter, grid.
        self._hal = dict(env=env.astype(np.float32), gb=(self.halo_g0 + age_sc * f_big).astype(np.float32),
                         lo=float(c1[0]), hi=float(c1[-1]), ctr=ctr.astype(np.float32),
                         ax=ax.astype(np.float32), elong=float(self.elong), r_env=r_lumpy)
        self.halo_dg = float(self._dgam(1.5 * self.R2))
        I = emis.sum(2)
        g2 = (emis * gam).sum(2) / np.maximum(I, 1e-30)
        keep = I > I.max() * 1e-4
        self.halo = np.stack([X[:, :, 0][keep], Y[:, :, 0][keep]], -1)
        self.halo_w = I[keep] / I[keep].mean()
        self.halo_gam = g2[keep]
        self.halo_sig = max(0.5, 0.6 * vox)
        self.halo_vox = vox
        far = rng.normal(0, 1, (20000, 2)) * self.R2 * U(2.0, 3.5) * np.array([U(0.7, 1.3), U(0.7, 1.3)])
        ua = np.array([self.a3[0], self.a3[1]]) / max(np.hypot(self.a3[0], self.a3[1]), 1e-9)
        far += (far @ ua)[:, None] * (U(1.0, 1.4) - 1) * ua[None, :]
        far_shift = U(1.0, 2.5) if self.arch != "crushed" else shift * U(1.2, 2.0)
        self.outer_neb = far + (push if self.arch == "crushed" else _unit(U(0, 2 * np.pi))) * self.R2 * far_shift
        # Trail from the pulsar to a crushed relic.
        self.trail = None
        if self.arch == "crushed":
            sp = U(0, 1, 6000)
            self.trail = (sp[:, None] * push[None, :] * shift * self.R2 * U(1.0, 1.5)
                          + rng.normal(0, 1, (6000, 2)) * (0.15 + 0.35 * sp[:, None]) * self.R2)
        # External wind (ram pressure): pushes material in proportion to (r/Rw)^2.
        self.wind_dir = U(0, 2 * np.pi)
        self.wind_amp = U(0, 0.35)
        # Ram pressure from the remnant's flow changes over the remnant's dynamical time (centuries),
        # not years. A years-long wobble slid the whole fine-textured haze by pixels per year.
        self.wind_var = Wiggle(rng, 30.0, 300.0, 2)
        self.Rw = self.R2 * 1.5
        # Pulsar motion, px/yr.
        self.pm = _unit(U(0, 2 * np.pi)) * (px_per_yr(U(50, 200), self.d) if vela else px_per_yr(U(100, 200), self.d))
        # Wall somewhere beyond the rings, with probability 0.6.
        self.wall = Wall(U(0, 2 * np.pi), U(1.8, 3.5) * self.R2) if rng.random() < 0.35 else None
        self.wall_gain = U(1.0, 4.0)
        self.wall_sig = U(8.0, 18.0)
        self.reflect = False
        self.clumps = None
        if self.arch == "confined":
            jb, jo = self.jets[0], self.jets[1]
            ub = np.array([self.a3[0], self.a3[1]]) * jb["side"]
            ub /= np.linalg.norm(ub)
            d_w = jb["inner"][1] + U(0.15, 0.5) * jb["L"]
            self.wall = Wall(float(np.arctan2(ub[1], ub[0])), d_w)
            self.wall_gain, self.wall_sig = U(1.5, 3.5), U(8.0, 16.0)
            self.reflect = True
            # The free jet runs long and turns diffuse where it meets the reverse shock.
            jo["L"] = max(min(jo["L"] * U(1.5, 2.5), half * 0.95 - jo["inner"][1]), 10.0)
            jo["fray_q"], jo["mist"] = U(0.35, 0.6), U(0.6, 0.85)
            jb["outer_amp"] *= U(1.5, 3.0)
            # Gas clumps just beyond the wall (RCW 89-like, Ne/Mg-rich ejecta), heated where the jet hits.
            K = int(U(20, 60))
            along = U(-1.0, 1.0, K) * self.R2 * 1.5
            depth = np.abs(rng.normal(0, 0.25, K)) * self.R2
            pos = d_w * self.wall.nv + along[:, None] * self.wall.tv + depth[:, None] * self.wall.nv
            self.clumps = dict(pos=pos, w=U(5, 14, K) * max(self.size_scale, 0.5), amp=rng.lognormal(0, 0.5, K),
                               kt=np.exp(U(np.log(0.4), np.log(1.5), K)), mix=rng.choice(["o", "ism"], K))
            self.share_clumps = U(0.02, 0.06)
        # Jets carry ~1% (Vela) to a few % (Crab) of the nebula light.
        # The Crab torus carries much of the X-ray light (Weisskopf et al. 2000), so the Crab template gives
        # the rings more and the haze less than Vela.
        self.share = dict(psr=U(0.05, 0.2), ring=U(0.15, 0.3) if vela else U(0.25, 0.4), wisp=U(0.01, 0.04), jet=U(0.005, 0.025) * (0.5 + np.cos(self.alpha)) * (U(4, 8) if kind == "b1509" else 1), halo=U(0.45, 0.65) if vela else U(0.35, 0.5),
                          outer=U(0.03, 0.08), beads=(U(0.02, 0.05) if vela else U(0.015, 0.04)) if any("beads" in tr for tr in self.tori) else 0.0,
                          trail=U(0.05, 0.15) if self.arch == "crushed" else 0.0,
                          clumps=self.share_clumps if self.arch == "confined" else 0.0,
                          # The Crab's famous optical/IR inner knot (0.65" from the pulsar) is nearly
                          # invisible in X-rays: F_knot / F_pulsar < 0.0022 at 3 sigma (Rudy et al.
                          # 2015, 1504.04613). Other nebulae have no such limit; keep it a minor part.
                          knot=0.0)
        self.share["knot"] = (self.share["psr"] * (U(0.0, 0.002) if kind == "crab" else U(0.02, 0.15))
                              if self.inner_knot else 0.0)
        s = sum(self.share.values())
        self.share = {k: v / s for k, v in self.share.items()}
        # Turbulent field from the MHD library (pipeline/sim/turb.py): the haze and tori get their
        # fine texture from |B_perp|^Gamma of a real turbulent field instead of lognormal noise.
        # Drawn last, from its own generator, so every earlier choice stays as it was.
        self.turb = None
        if _turb.available() and os.environ.get("SIM_TURB", "1") != "0":
            tr_ = np.random.default_rng(int(rng.integers(2 ** 62)))
            # Turbulent speed: a fraction of the outer flow speed (c). Vela's flow has stalled.
            # Calibrated, not derived: the real Crab's month-scale change sits at the instrument floor
            # (0.037 vs 0.03-0.05 frozen-sky), so its outer turbulence must be slow, ~0.2-0.4 v_floor.
            v_t = self.v_floor * (tr_.uniform(0.5, 1.5) if vela else tr_.uniform(0.2, 0.4))
            self.turb = _turb.Turb(tr_, self.a3, self.e1, self.e2, L_px=tr_.uniform(0.8, 1.5) * self.R2,
                                   R_wrap=self.R2, v_t_px_yr=px_per_yr(v_t * C_KMS, self.d),
                                   prefer_b0=1.5 if vela else 0.5)
            self.turb_mix = tr_.uniform(0.7, 1.0)  # share of ring light that follows the field texture
            # The field texture is finer than the old tube blur, so draw the tubes with more, sharper points.
            for tr in self.tori:
                m = len(tr["phi"]) * 3
                tr["phi"] = np.concatenate([tr["phi"], tr_.uniform(0, 2 * np.pi, m)])
                tr["dr"] = np.concatenate([tr["dr"], tr_.normal(0, tr["a"], m)])
                tr["dz"] = np.concatenate([tr["dz"], tr_.normal(0, tr["a"], m)])
                tr["sig"] = min(tr["sig"], 1.2)
            self._halo_turb_setup()
        # Confined nebulae: the jet meeting dense gas is a real 3D hydrodynamic simulation
        # (pipeline/sim/jet3d_sky.py) instead of the hand-drawn wall reflection and clumps.
        # Drawn last, from its own generator, so every earlier choice stays as it was.
        # Every nebula's outer jets are 3D fluid sims (confined: the first jet hits dense gas, the other runs
        # free). Seeds: confined skies draw the jet generator before the paper effects, as they always have;
        # the others take theirs from the paper-effects seed, so their earlier random choices stay as they were.
        self.simjets = {}
        use3d = os.environ.get("SIM_JET3D", "1") != "0"
        if use3d:
            import torch
            use3d = torch.cuda.is_available()
        if self.arch == "confined" and use3d:
            jr = np.random.default_rng(int(rng.integers(2 ** 62)))
            ps = int(rng.integers(2 ** 62))
        else:
            ps = int(rng.integers(2 ** 62))
            jr = np.random.default_rng(ps + 1)
        # Coarse 3D flow of the whole nebula (pipeline/sim/nebflow.py): carries the haze texture and gives
        # each jet sim its crosswind. Own generator (ps + 2), so no earlier draw moves.
        self.nebflow = None
        vb = os.environ.get("SIM_VERBOSE") == "1"
        if use3d and self.turb is not None and self.jets and os.environ.get("SIM_NEBFLOW", "1") != "0":
            from pipeline.sim.nebflow import NebFlow
            self.nebflow = NebFlow(self, np.random.default_rng(ps + 2), verbose=vb)
            if self.nebflow.lines is not None:
                self._lines_keep()
                # Light shares refitted for field-line haze against the real Crab torus profile (PHYSICS.md
                # 16, 19): the real torus stands only 1.36x above its surroundings. Haze x5.55 (x1.85 before the
                # expansion rate and the cooling cap were corrected, section 19), beads x0.3, wisps x0.5,
                # then renormalised.
                for key, f in (("halo", float(os.environ.get("SIM_HALO_F", "5.55"))), ("beads", 0.3), ("wisp", 0.5)):
                    self.share[key] *= f
                tot = sum(self.share.values())
                self.share = {a: v / tot for a, v in self.share.items()}
        if use3d:
            from pipeline.sim.jet3d_sky import SimJet
            for k, jj in enumerate(self.jets):
                mode = "confined" if (k == 0 and self.arch == "confined") else "free"
                self.simjets[k] = SimJet(self, jr, jj, mode=mode, verbose=vb, flow=self.nebflow)
            self.simjet_mix = str(jr.choice(["o", "ism"]))
            self.reflect = False
        self._papers_setup(np.random.default_rng(ps), vela)

    def _papers_setup(self, pr, vela):
        """Three effects from relativistic MHD models (data/ml/journey/PAPERS-pwn-effects.md, PHYSICS.md 12).

        1. Field angle. Synchrotron emissivity goes as |B' x n'|^Gamma, the comoving field across the
           line of sight (Del Zanna et al. 2006, eq 22). Near the shock the field is toroidal, so a
           torus fades where its field runs along our sight line. b_order is the share of the field
           that is ordered; the rest is tangled and looks the same from every side.
        2. Shock flicker. The termination shock changes size and shape on ~2-6 light-crossing times
           with faster noise underneath (Camus et al. 2009; Porth et al. 2013: under a year for the
           Crab). The changing shock sheds the wisps, so wisps are born when the shock moves fastest.
        3. Where X-ray electrons start. PIC runs find that high-sigma shocks barely accelerate
           particles, so only the striped (dissipated) part of the wind, within +-alpha of the equator,
           injects them (Porth et al. 2013 recipe B; Olmi et al. 2016). The polar flow feeding the knot
           and inner jets then carries fewer X-ray electrons, and X-ray wisps appear only once the
           equatorial flow has carried electrons a little way out (no Crab X-ray wisps within ~6")."""
        U = pr.uniform
        self.b_order = U(0.5, 0.9)
        lc = max(self.lc_yr, 0.02)
        self.ts_slow = Wiggle(pr, 2 * lc, 6 * lc, 3)
        self.ts_fast = Wiggle(pr, 0.3 * lc, 2 * lc, 4)
        self.ts_amp = U(0.03, 0.1)
        # Wisp births follow the shock's motion: rate ~ 0.2 + (dX/dt)^2. Same mean count as before; the
        # old evenly random times are mapped through the cumulative rate (a time change of a Poisson process).
        tg = np.arange(1990.0, 2036.0, 0.002)
        dx = np.gradient(self.ts_x(tg), tg)
        lam = 0.2 + dx ** 2 / np.mean(dx ** 2)
        Lc = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(tg))])
        L0, L1 = np.interp([1995.0, 2030.0], tg, Lc)
        Lc = (Lc - L0) * 35.0 / (L1 - L0)
        self.wisp_born = np.interp(self.wisp_born - 1995.0, Lc, tg)
        # Equatorial-only injection in most nebulae (preferred by both papers); whole-shock in the rest.
        self.inj_eq = bool(pr.random() < 0.75)
        self.inj_lw = U(0.3, 0.6) * self.R_ts
        self.k_pol = self._polar_share() if self.inj_eq else 1.0
        if self.inj_eq:
            for k in ("knot", "jet"):
                self.share[k] *= self.k_pol
        # Burn-off dims the haze, not just reddens it (PHYSICS.md 13). Electrons that reach radius r after
        # the flow time t(r) are cut off above E_b = (t1 / t)^2 keV, so the 0.5-8 keV light of a power law
        # E^-G keeps only its share below the cut-off. Age-driven nebulae only: the Crab, Vela and B1509
        # shares were calibrated on real data that already contain this.
        self.x_survive = {}
        if self.evo is not None:
            E = np.geomspace(0.5, 8.0, 64)
            for k, r in (("halo", 1.5 * self.R2), ("outer", 3.0 * self.R2)):
                Eb = (self.t1_syn / max(float(self._flow_time(r)), 1e-3)) ** 2
                f = E ** -self.halo_g0
                self.x_survive[k] = float(max(np.trapezoid(f * np.exp(-E / Eb), E) / np.trapezoid(f, E), 0.03))
                self.share[k] *= self.x_survive[k]
        tot = sum(self.share.values())
        self.share = {k: v / tot for k, v in self.share.items()}

    def ts_x(self, t):
        """Shock size wander, zero mean, unit spread: slow quasi-periodic part plus faster noise."""
        return (self.ts_slow(t) + 0.5 * self.ts_fast(t)) / np.sqrt(1.25)

    def _polar_share(self):
        """X-ray particle supply to the polar flow (colatitude < 50 deg) when only the striped wind injects,
        relative to injection over the whole shock. Wind energy flux ~ sin^2 theta + 0.03 and striped
        weight 1 - chi_alpha (Porth et al. 2013 eqs 11, 15). Floor 0.25: striped streamlines still
        converge on the axis and make a faint sprite."""
        th = np.linspace(1e-3, np.pi / 2, 2000)
        f = (np.sin(th) ** 2 + 0.03) * np.sin(th)
        a = self.alpha
        lat_in = np.abs(np.pi / 2 - th) < a
        cphi = np.clip(-np.cos(th) / np.sin(th) / np.tan(a), -1, 1)
        chi = np.where(lat_in, (2 * np.arccos(cphi) / np.pi - 1) ** 2, 1.0)
        w = 1 - chi
        pol = th < np.radians(50)
        fa = (f * pol).sum() / f.sum()
        fb = (w * f * pol).sum() / max((w * f).sum(), 1e-12)
        return float(0.25 + 0.75 * min(fb / fa, 1.0))

    def _bgeo(self, vz, tz, beta, gam):
        """Field-angle brightness factor for a toroidal field with direction t and radial flow speed beta.
        With beta . B = 0, |B' x n'|^2 = (B / gamma)^2 (1 - D^2 (t.n)^2), D the Doppler factor
        (Del Zanna et al. 2006 eq 23). Returns (1 - o) + o g / <g>_iso, with g = that to the Gamma/2."""
        beta = np.asarray(beta, float)
        gl = 1 / np.sqrt(1 - beta ** 2)
        D = 1 / (gl * (1 - beta * np.asarray(vz)))
        g = np.clip(1 - (D * np.asarray(tz)) ** 2, 0, 1) ** (gam / 2)
        mu = np.linspace(-1, 1, 401)
        g_iso = np.mean((1 - mu ** 2) ** (gam / 2))
        return (1 - self.b_order) + self.b_order * g / g_iso

    def params(self) -> dict:
        return dict(kind=self.kind, arch=self.arch, size_scale=self.size_scale, d_pc=self.d, nh=self.nh, rate=self.rate_total, inc_deg=float(np.degrees(self.inc)),
                    psi_deg=float(np.degrees(self.psi)), alpha_deg=float(np.degrees(self.alpha)), layout=self.layout, R_ts=self.R_ts,
                    tori=[dict(R=tr["R"], a=tr["a"], h=tr["h"]) for tr in self.tori],
                    inner_knot=self.inner_knot, wall=self.wall is not None,
                    evo=self.evo, b_order=self.b_order, ts_amp=self.ts_amp, inj_eq=self.inj_eq, k_pol=self.k_pol,
                    jets=[dict(beta=j["beta"], L=j["L"], knot_v_px_yr=j["knot_v"]) for j in self.jets])

    def _wind(self, x, y, t):
        amp = self.wind_amp * (1 + 0.4 * self.wind_var(t))
        # Push grows as (r/Rw)^2 near the nebula and levels off far out, so outer material bends
        # smoothly instead of overtaking inner material (which would fold it into a false sharp edge).
        r2 = (x * x + y * y) / self.Rw ** 2
        g = r2 / (1 + 0.5 * r2)
        d = _unit(self.wind_dir) * amp * self.Rw
        return x + d[0] * g, y + d[1] * g

    def _flow_time(self, r):
        """Years for the post-shock flow to carry electrons from the shock to radius r (pixels).
        Kennel-Coroniti: v = v0 (R_ts / r)^2 gives t = (r^3 - R_ts^3) / (3 v0 R_ts^2) out to r_m,
        where v falls to v_floor; beyond that the flow keeps v_floor."""
        c_px = px_per_yr(C_KMS, self.d)
        v0, R0 = self.flow_beta * c_px, self.R_ts
        vf = self.v_floor * c_px
        r = np.maximum(np.asarray(r, float), R0)
        r_m = R0 * np.sqrt(self.flow_beta / self.v_floor)
        t_kc = (np.minimum(r, r_m) ** 3 - R0 ** 3) / (3 * v0 * R0 ** 2)
        return t_kc + np.maximum(r - r_m, 0) / vf

    def _pulse(self, t):
        """Ring response to the coherent wind pulses at (per-point) times t."""
        t = np.asarray(t, float)
        out = np.ones_like(t)
        pt, amp, tau = self.pulses
        for k in np.flatnonzero(np.abs(pt - np.median(t)) < 1.0):
            a = t - pt[k]
            out += amp[k] * np.where(a > 0, np.exp(-a / tau[k]), np.exp(a / 0.01))
        return out

    def _engine(self, t, tau):
        """Slow rise of a nebular part after a step in spin-down power, response time tau (years)."""
        if self.engine is None:
            return 1.0
        ts, dE = self.engine
        return 1 + dE * np.clip(1 - np.exp(-(np.asarray(t, float) - ts) / max(tau, 0.05)), 0, None)

    def _dgam(self, r, dlnB=0.0):
        """Photon-index steepening in 0.5-8 keV at radius r. Electrons radiating at E have lost their
        energy after t_syn = t1 (E/keV)^-1/2 (B/B_neb)^-3/2, so the spectrum is cut off above
        E_b = (t1 / t)^2 keV (B/B_neb)^-3. A cut-off power law E^-G exp(-E/E_b) has local slope
        G + E/E_b; at the band's log-centre 2 keV that is +2/E_b. Stronger field means brighter
        (j ~ B^2) and softer (E_b ~ B^-3)."""
        t = np.maximum(self._flow_time(r), 1e-3)
        Eb = (self.t1_syn / t) ** 2 * np.exp(-3 * np.asarray(dlnB))
        return np.minimum(2.0 / Eb, 1.6)

    def _proj(self, phi, R):
        v = np.cos(phi)[:, None] * self.e1 + np.sin(phi)[:, None] * self.e2
        return R * v[:, 0], R * v[:, 1], v[:, 2]

    def _doppler(self, beta, cos_t, gamma_ph):
        """Brightness boost of a flow moving at beta, cos_t toward us: (1 - n.beta)^-(1+Gamma)."""
        return (1 - beta * np.asarray(cos_t)) ** -(gamma_ph + 1)

    def _halo_turb_setup(self):
        """Haze on a finer sky grid (~1.2 px) for the turbulent-field texture; coarse along the line of
        sight (128 steps), since that axis is summed. Envelope and age scatter come from the voxel cloud."""
        import torch
        F = torch.nn.functional
        dev = self.turb.dev
        h = self._hal
        span = h["hi"] - h["lo"]
        vox = max(1.2, span / 360)
        Gxy, Gz = int(round(span / vox)) + 1, 128
        up = lambda a, sz: F.interpolate(torch.from_numpy(a).to(dev)[None, None], size=sz, mode="trilinear",
                                         align_corners=True)[0, 0]
        env = up(h["env"], (Gxy, Gxy, Gz)).clamp(min=0)
        gb = up(h["gb"], (Gxy, Gxy, Gz))
        cx = torch.linspace(h["lo"], h["hi"], Gxy, device=dev) + float(h["ctr"][0])
        cy = torch.linspace(h["lo"], h["hi"], Gxy, device=dev) + float(h["ctr"][1])
        cz = torch.linspace(h["lo"], h["hi"], Gz, device=dev)
        rp = torch.sqrt(cx[:, None, None] ** 2 + cy[None, :, None] ** 2 + cz[None, None, :] ** 2)
        # Cut-off energy before local field changes (see _dgam), from the flow time to each voxel.
        c_px = px_per_yr(C_KMS, self.d)
        v0, R0, vf = self.flow_beta * c_px, self.R_ts, self.v_floor * c_px
        r = rp.clamp(min=R0)
        r_m = R0 * np.sqrt(self.flow_beta / self.v_floor)
        tf = (torch.clamp(r, max=r_m) ** 3 - R0 ** 3) / (3 * v0 * R0 ** 2) + (r - r_m).clamp(min=0) / vf
        Eb0 = (self.t1_syn / tf.clamp(min=1e-3)) ** 2
        Ienv = env.sum(2)
        keep = Ienv > Ienv.max() * 1e-4
        self._ht = dict(env=env, gb=gb, Eb0=Eb0, cx=cx, cy=cy, cz=cz, keep=keep)
        kx, ky = torch.nonzero(keep, as_tuple=True)
        self.halo = torch.stack([cx[kx], cy[ky]], -1).cpu().numpy().astype(float)
        self.halo_sig = 1.1 * vox  # wide enough that the sample lattice does not beat with the pixel grid
        self._ht_cache = {}

    def _lines_image(self, t, I, G2):
        """Field-line light (pipeline/sim/fieldlines.py) splatted onto the haze grid: I and I * index."""
        import torch
        nf = self.nebflow
        h = self._ht
        P, L, g = nf.lines.state(t)
        # Four sub-points per segment, so long segments draw as lines, not dots.
        Pn = torch.roll(P, -1, 1)
        f = (torch.arange(4, device=P.device, dtype=torch.float32) + 0.5) / 4
        Q = P[:, :, None] + f[None, None, :, None] * (Pn - P)[:, :, None]
        Lq = (L / 4)[:, :, None].expand(-1, -1, 4)
        # Cooling steepening cap. The Crab index rises from ~1.9 at the torus to ~3.0 at the edge (Mori et al.
        # 2004), so +1.1 at most; fieldlines.py stores up to +1.6 (PHYSICS.md 18). Scan hook SIM_LINE_DGMAX.
        dgmax = float(getattr(self, "line_dgmax", os.environ.get("SIM_LINE_DGMAX", "1.1")))
        if dgmax < 1.6:
            g = float(self.halo_g0) + (g - float(self.halo_g0)).clamp(max=dgmax)
        gq = g[:, :, None].expand(-1, -1, 4)
        Q = Q.reshape(-1, 3)
        # The flow box has outflow faces: field carried out of it leaves the simulated nebula. Line points
        # are clamped to the box, so without this they pile up on the faces as straight bright edges.
        # Light fades to zero over the last `edge` cells. Scan hook SIM_LINE_EDGE (cells, 0 = off).
        edge = float(getattr(self, "line_edge", os.environ.get("SIM_LINE_EDGE", "2")))
        if edge > 0:
            dmin = torch.minimum(Q, (nf.G - 1) - Q).amin(-1)
            Lq = Lq.reshape(-1) * ((dmin - 0.5) / edge).clamp(0, 1)
        sx = (Q[:, 0] - (nf.G - 1) / 2) * nf.dx + float(nf.c0[0])
        sy = (Q[:, 1] - (nf.G - 1) / 2) * nf.dx + float(nf.c0[1])
        cx, cy = h["cx"], h["cy"]
        vox = float(cx[1] - cx[0])
        fx, fy = (sx - float(cx[0])) / vox, (sy - float(cy[0])) / vox
        ix, iy = fx.floor(), fy.floor()
        wx, wy = fx - ix, fy - iy
        nx_, ny_ = I.shape
        Lf, gf = Lq.reshape(-1), gq.reshape(-1)
        for dx_, dy_, ww in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            jx, jy = (ix + dx_).long(), (iy + dy_).long()
            ok = (jx >= 0) & (jx < nx_) & (jy >= 0) & (jy < ny_)
            k = (jx * ny_ + jy)[ok]
            I.view(-1).index_add_(0, k, (Lf * ww)[ok])
            G2.view(-1).index_add_(0, k, (Lf * gf * ww)[ok])
        # Tube width floor, in flow cells: the flow cannot set structure finer than its cell, so strands
        # thinner than that are sampling, not physics. Scan hook SIM_LINE_BLUR (sigma, cells).
        bl = float(getattr(self, "line_blur", os.environ.get("SIM_LINE_BLUR", "1"))) * nf.dx / vox
        if bl > 0.05:
            B = _blur_torch(torch.stack([I, G2]), bl)
            I.copy_(B[0])
            G2.copy_(B[1])
        return I, G2

    def _halo_lines(self, t, I, G2):
        I, G2 = self._lines_image(t, I, G2)
        k = self._ht["keep"]
        w = I[k]
        g = (G2[k] / w.clamp(min=1e-30)).clamp(min=1.0).cpu().numpy().astype(float)
        g = np.where(w.cpu().numpy() > 0, g, float(self.halo_g0))
        w = (w / w.mean().clamp(min=1e-30)).cpu().numpy().astype(float)
        return w, g

    def _lines_keep(self):
        """Haze grid points the field lines reach in any year: they replace the envelope's footprint."""
        import torch
        h = self._ht
        acc = torch.zeros(len(h["cx"]), len(h["cy"]), device=h["cx"].device)
        for y in np.linspace(1999, 2028, 7):
            I, _ = self._lines_image(float(y), torch.zeros_like(acc), torch.zeros_like(acc))
            acc = torch.maximum(acc, I)
        keep = acc > acc.max() * 1e-4
        h["keep"] = keep
        kx, ky = torch.nonzero(keep, as_tuple=True)
        self.halo = torch.stack([h["cx"][kx], h["cy"][ky]], -1).cpu().numpy().astype(float)
        self._ht_cache = {}

    def _halo_turb(self, t):
        """Haze brightness and photon index per sky pixel at year t from the turbulent field:
        j = env |B_perp|^Gamma, and the cooling steepening uses the local field (E_b ~ B^-3)."""
        import torch
        key = round(float(t), 4)
        if key in self._ht_cache:
            return self._ht_cache[key]
        h = self._ht
        cx, cy, cz = h["cx"], h["cy"], h["cz"]
        I = torch.zeros(len(cx), len(cy), device=cx.device)
        G2 = torch.zeros_like(I)
        Gam = float(self.halo_g0)
        nf = getattr(self, "nebflow", None)
        if nf is not None and nf.lines is not None:
            w, g = self._halo_lines(t, I, G2)
            if len(self._ht_cache) > 4:
                self._ht_cache.pop(next(iter(self._ht_cache)))
            self._ht_cache[key] = (w, g)
            return w, g
        wts = nf.weights(t) if nf is not None else None
        for z0 in range(0, len(cz), 32):
            zs = cz[z0:z0 + 32]
            P = torch.stack(torch.broadcast_tensors(cx[:, None, None], cy[None, :, None], zs[None, None, :]), -1)
            if nf is None:
                b2 = self.turb.bperp2(P, t).clamp(min=1e-6)
            else:
                # Texture carried by the nebula flow: read it where the gas was at each map's start; the two
                # maps cross-fade in log space (one read for 75% of frames).
                lb = 0.0
                for which, w in enumerate(wts):
                    if w > 1e-4:
                        lb = lb + w * torch.log(self.turb.bperp2(nf.warp(P, t, which), t).clamp(min=1e-6))
                b2 = torch.exp(lb)
            env = h["env"][:, :, z0:z0 + 32]
            em = env * b2 ** (Gam / 2)
            dg = (2.0 / (h["Eb0"][:, :, z0:z0 + 32] * b2 ** -1.5)).clamp(max=1.6)
            I += em.sum(2)
            G2 += (em * (h["gb"][:, :, z0:z0 + 32] + dg)).sum(2)
        k = h["keep"]
        w = I[k]
        g = (G2[k] / w.clamp(min=1e-30)).cpu().numpy().astype(float)
        w = (w / w.mean()).cpu().numpy().astype(float)
        if len(self._ht_cache) > 4:
            self._ht_cache.pop(next(iter(self._ht_cache)))
        self._ht_cache[key] = (w, g)
        return w, g

    def _outer_dlt(self, j, s, t, a1):
        """Sideways offset (px) of the outer jet's centre line at distance s past the inner jet, and the
        brightness change from its kink zones. Shared by the drawn jets and the 3D sim jets."""
        q = s / j["L"]
        # Ballistic flow (Durant et al. 2013, 1211.0347): gas at s left the base at t_r = t - s/v,
        # heading where the nozzle pointed then. The shape is the nozzle's recent history laid
        # out along the jet, so a change at the base takes s/v to reach s: a whip, not a rod.
        t_r = t - s / max(j["knot_v"], 1e-3)
        psi = 2 * np.pi * t_r / j["hel_P"] + j["hel_ph"] + j["hel_wan"] * j["prec"](t_r)
        lat = (a1 + s) * np.tan(j["cone"]) * (1 + j["grow"] * q ** j["p"])
        dlt = lat * np.cos(psi)
        # Ram pressure from the remnant's wind bends the far end (external, slow, acts everywhere).
        dlt = dlt + j["bend0"] * q ** 2 + j["bend_amp"] * j["bend"](t) * q ** 2
        # Kink waves riding outward along the jet, growing with distance.
        for A, lam, T, ph in j["kinks"]:
            dlt = dlt + 0.5 * A * q ** j["p"] * np.sin(2 * np.pi * (s / lam - t / T) + ph)
        zb = np.zeros_like(s)
        c_px = px_per_yr(C_KMS, self.d)
        for z in j["zones"]:
            qz = 0.1 + (z["q0"] - 0.1 + z["v_pat"] * c_px * (t - T_REF) / j["L"]) % 0.85
            gz = np.exp(-0.5 * ((q - qz) / z["w"]) ** 2)
            zb += z["dB"] * z["osc"](t) / 1.4 * gz
            dlt = dlt + z["kink"] * j["width"] * 0.5 * np.tanh(z["kosc"](t)) * gz
        return dlt, zb

    def rate(self, t: float) -> np.ndarray:
        cv = Canvas(self.n)
        p0 = self.pm * (t - T_REF)
        tab, R = self.tab, self.rate_total
        wall_x, wall_y, wall_w, wall_s = [], [], [], []

        def place(x, y, w, sig, spec, wind=True, reflect=False):
            if wind:
                x, y = self._wind(x, y, t)
            x, y = x + p0[0], y + p0[1]
            w = np.broadcast_to(np.atleast_1d(np.asarray(w, float)), np.shape(x))
            if self.wall is not None:
                # Soft boundary: brightness tapers off over ~0.15 R2 around the wall, and part of what
                # would have gone past piles up in a wide, brightened layer along it.
                dpt = self.wall.depth(x, y)
                L = 0.15 * self.R2
                keep = 1 / (1 + np.exp(np.clip(dpt / L, -40, 40)))
                past = dpt > -L
                if past.any():
                    sp = np.broadcast_to(np.asarray(spec, float), x.shape + (8,)) if np.ndim(spec) == 1 else spec
                    shift = np.maximum(dpt[past], 0) + L
                    wall_x.append(x[past] - self.wall.nv[0] * shift)
                    wall_y.append(y[past] - self.wall.nv[1] * shift)
                    wall_w.append(w[past] * (1 - keep[past]) * self.wall_gain * np.exp(-np.maximum(dpt[past], 0) / (0.25 * self.R2)))
                    wall_s.append(sp[past])
                    if reflect:
                        # Turned back: what would have passed the wall bounces off it, fans out into
                        # fingers along the wall and spreads into a diffuse backflow.
                        deep = dpt > 0
                        if deep.any():
                            idx = np.flatnonzero(deep)
                            fan = np.sin(idx * 1.7) * dpt[deep] * 0.9
                            rx = x[deep] - 2 * self.wall.nv[0] * dpt[deep] + self.wall.tv[0] * fan
                            ry = y[deep] - 2 * self.wall.nv[1] * dpt[deep] + self.wall.tv[1] * fan
                            rs = np.asarray(sig, float) * 2 + 0.3 * dpt[deep] if np.ndim(sig) == 0 else sig[deep] * 2 + 0.3 * dpt[deep]
                            cv.add(rx, ry, w[deep] * 0.6, rs, sp[deep])
                w = w * keep
            cv.add(x, y, w, sig, spec)

        # Pulsar.
        cv.add(p0[0], p0[1], R * self.share["psr"], 0.0, tab.power_law(1.6) * 0.6 + tab.thermal(0.15) * 0.4)

        # Inner knot.
        if self.inner_knot:
            u = np.array([self.a3[0], self.a3[1]]) / max(np.hypot(self.a3[0], self.a3[1]), 1e-9)
            cv.add(p0[0] + u[0] * self.knot_off, p0[1] + u[1] * self.knot_off,
                   R * self.share["knot"] * self.knot_burst(T_REF + (t - T_REF) * doppler_time(0.5, self.a3[2]))[0],
                   0.8, tab.power_law(1.7))

        # Rings and tori: transparent glowing tubes, so the far side shows through; the near side is
        # brighter because the outflow comes toward us (Doppler boosting).
        g_r = self.g_r
        for tr in self.tori:
            phi = tr["phi"]
            sh = tr["shp"]
            mm = np.arange(1, 9)
            # The points sit at fixed angles, so sin(m phi + c) = sin(m phi) cos c + cos(m phi) sin c turns
            # every harmonic sum below into two small matrix products on a cached basis (same numbers).
            if "_basis" not in tr:
                tr["_basis"] = (np.sin(mm[None, :] * phi[:, None]), np.cos(mm[None, :] * phi[:, None]),
                                np.cos(phi)[:, None] * self.e1 + np.sin(phi)[:, None] * self.e2,
                                (-np.sin(phi)[:, None] * self.e1 + np.cos(phi)[:, None] * self.e2)[:, 2])
            Sm, Cm, v, tz = tr["_basis"]

            def hsum(amp, c):
                return Sm @ (amp * np.cos(c)) + Cm @ (amp * np.sin(c))
            d0 = 0.3 * sh["drift"](t)
            fr = hsum(sh["r"], d0 + sh["ph"][0])
            fw = np.exp(hsum(sh["w"], d0 + sh["ph"][1]))
            fz = hsum(sh["z"], d0 + sh["ph"][2])
            cw_b, cw_r, ca_b, ca_r = tr["coh"]
            fr = fr + ca_r * cw_r(t)
            # ts_x(t - d) for each point's light delay d (fixed per point): each Wiggle term
            # sin(w (t - d) + ph) = sin(w t + ph) cos(w d) - cos(w t + ph) sin(w d), with cos/sin(w d) cached.
            if "_tsd" not in tr:
                d_fl = tr["R"] * (v[:, 2].max() - v[:, 2]) / px_per_yr(C_KMS, self.d)
                tr["_tsd"] = [(np.cos(d_fl[:, None] * 2 * np.pi / W.p), np.sin(d_fl[:, None] * 2 * np.pi / W.p))
                              for W in (self.ts_slow, self.ts_fast)]
            tsx = 0.0
            for W, (Cd, Sd), wt in zip((self.ts_slow, self.ts_fast), tr["_tsd"], (1.0, 0.5)):
                a = 2 * np.pi * t / W.p + W.ph
                tsx = tsx + wt * (Cd @ (W.a * np.sin(a)) - Sd @ (W.a * np.cos(a)))
            fr = fr + self.ts_amp * min((self.R_ts / tr["R"]) ** 2, 1.0) * tsx / np.sqrt(1.25)
            p3 = (tr["R"] * (1 + fr) + tr["dr"] * fw)[:, None] * v + \
                (tr["h"] + tr["R"] * fz + tr["dz"] * fw)[:, None] * self.a3
            hi = getattr(self, "ring_mod_hi", 1.0)
            if [m for m, *_ in self.ring_mod] == list(range(1, 9)):
                am = np.array([0.6 * a * (hi if m >= 3 else 1.0) for m, a, wg, ph in self.ring_mod])
                cm = np.array([ph + tr["ph0"] * m + 0.15 * wg(t) for m, a, wg, ph in self.ring_mod])
                mod = 1 + hsum(am, cm)
            else:
                mod = np.ones_like(phi)
                for m, a, wg, ph in self.ring_mod:
                    mod += 0.6 * a * (hi if m >= 3 else 1.0) * np.sin(m * phi + ph + tr["ph0"] * m + 0.15 * wg(t))
            mf = np.arange(9, 31)
            if self.turb is None:
                mod *= np.exp((sh["fine"] * np.sin(mf[None, :] * phi[:, None] + sh["fph"])).sum(1))
            else:
                # Fine structure from the turbulent field threading the ring: j ~ |B_perp|^Gamma.
                import torch
                # Sample at each point's rest position, so the texture rides with the ring when it wobbles.
                p_ref = (tr["R"] + tr["dr"])[:, None] * v + (tr["h"] + tr["dz"])[:, None] * self.a3
                b2 = self.turb.bperp2(torch.tensor(p_ref, dtype=torch.float32, device=self.turb.dev), t)
                jb = (b2.clamp(min=1e-6) ** (g_r / 2)).cpu().numpy()
                jq = (jb / jb.mean()) ** getattr(self, "ring_kappa", 1.0)
                mod *= (1 - self.turb_mix) + self.turb_mix * jq / jq.mean()
            for c, wd, dep in sh["gaps"]:
                dd = np.angle(np.exp(1j * (phi - c)))
                mod *= 1 - dep * np.exp(-0.5 * (dd / wd) ** 2)
            rbeta = self.flow_beta * getattr(self, "ring_beta_f", 1.0)
            b = np.maximum(mod, 0.02) * self._doppler(rbeta, v[:, 2], g_r) * self._bgeo(v[:, 2], tz, rbeta, g_r)
            b *= R * self.share["ring"] * tr["wt"] / b.sum() * np.exp(ca_b * cw_b(t) - 0.5 * ca_b ** 2)
            delay = (p3[:, 2].max() - p3[:, 2]) / px_per_yr(C_KMS, self.d)
            b *= self._pulse(t - delay) * self._engine(t - delay, 2 * self.lc_yr)
            rr = np.abs(tr["R"] * (1 + fr) + tr["dr"] * fw)
            gq = np.clip((rr - self.R_ts) / max(self.R2 - self.R_ts, 1.0), 0, 1)
            place(p3[:, 0], p3[:, 1], b, tr["sig"], tab.power_law(g_r + self._dgam(rr)))
            kn = tr.get("beads")
            if kn is not None:
                K = len(kn["phi"])
                # Each bead's clock runs at its Doppler time factor: beads in flow coming toward us
                # flicker faster (and brighter) than those on the far side.
                vk = (np.cos(kn["phi"])[:, None] * self.e1 + np.sin(kn["phi"])[:, None] * self.e2)[:, 2]
                fl = kn["burst"](T_REF + (t - T_REF) * doppler_time(self.flow_beta, vk))
                uu = np.linspace(-0.5, 0.5, 31)
                ph = ((kn["phi"] + kn["drift"] * (t - T_REF))[:, None] + uu[None, :] * (kn["len"] / tr["R"])[:, None]).ravel()
                vb = np.cos(ph)[:, None] * self.e1 + np.sin(ph)[:, None] * self.e2
                ab = np.arange(1, 9)[None, :] * ph[:, None] + 0.3 * sh["drift"](t)
                fr_b = (sh["r"] * np.sin(ab + sh["ph"][0])).sum(1)
                fz_b = (sh["z"] * np.sin(ab + sh["ph"][2])).sum(1)
                jit = kn["jit"] * tr["a"]
                pb = (tr["R"] * (1 + fr_b) + np.repeat(jit[:, 0], 31))[:, None] * vb +                     (tr["h"] + tr["R"] * fz_b + np.repeat(jit[:, 1], 31))[:, None] * self.a3
                env = np.exp(-0.5 * (uu / 0.3) ** 2)
                tzb = (-np.sin(ph)[:, None] * self.e1 + np.cos(ph)[:, None] * self.e2)[:, 2]
                bb = np.repeat(kn["amp"] * fl, 31) * np.tile(env, K) * self._doppler(self.flow_beta, vb[:, 2], g_r)
                bb *= self._bgeo(vb[:, 2], tzb, self.flow_beta, g_r)
                bb *= R * self.share["beads"] / len(self.tori) / max(kn["amp"].sum() * env.sum() * 1.5, 1e-9)
                # A flare as compression of existing plasma (PHYSICS.md section 5): volume squeezed by C,
                # B ~ C^2/3, gamma ~ C^1/3, flux ~ C^(2p/3), size ~ C^-1/3. Brighter means smaller.
                pp = 2 * g_r - 1
                Cc = np.maximum(fl, 0.05) ** (3 / (2 * pp))
                place(pb[:, 0], pb[:, 1], bb, np.repeat(max(1.0, 0.3 * tr["a"]) * Cc ** (-1 / 3), 31),
                      tab.power_law(g_r - 0.1))

        # Wisps.
        age = t - self.wisp_born
        alive = (age > 0)
        # Behind the shock the flow slows as v = v0 (R_ts / r)^2 (Kennel & Coroniti 1984: steady,
        # low-sigma flow at near-constant pressure, n v r^2 = const). Integrating dr/dt = v0 R_ts^2 / r^2
        # gives r^3 = R_ts^3 + 3 v0 R_ts^2 t: wisps start fast and decelerate. See pipeline/sim/PHYSICS.md.
        rr = np.cbrt(self.R_ts ** 3 + 3 * self.wisp_v * self.R_ts ** 2 * np.maximum(age, 0))
        r_end = max(tr["R"] for tr in self.tori)
        t_end = (r_end ** 3 - self.R_ts ** 3) / (3 * self.wisp_v * self.R_ts ** 2)
        # Light travel time: we see the near side of a ring (z toward us) as it was z/c later than the
        # far side, so one wisp, launched at the same instant all round, looks further out (and
        # moving faster) on the near side. The Crab's shock is ~0.5 light-years across, so this
        # skews wisps by months. Points are placed at r(age + r z / c) (one fixed-point step).
        c_px = px_per_yr(C_KMS, self.d)
        alive &= rr < r_end * 1.3
        for k in np.flatnonzero(alive):
            ph = np.linspace(-self.wisp_span[k], self.wisp_span[k], 200) + self.wisp_mid[k] + np.pi / 2
            _, _, z = self._proj(ph, 1.0)
            age_pt = np.maximum(age[k] + (rr[k] * z + self.wisp_h[k] * self.a3[2]) / c_px, 0)
            r_pt = np.cbrt(self.R_ts ** 3 + 3 * self.wisp_v * self.R_ts ** 2 * age_pt)
            x, y, z = self._proj(ph, 1.0)
            x, y = x * r_pt + self.wisp_h[k] * self.a3[0], y * r_pt + self.wisp_h[k] * self.a3[1]
            # Frozen-in toroidal field: r v B = const, so with v ~ r^-2 the field grows as r and the
            # wisp's emissivity (~B^Gamma at fixed density) rises as it slows; the ridge itself
            # dissipates as a compression wave. Net: brighten a little, then fade.
            fade = np.exp(-age_pt / max(t_end / 3, 0.02)) * (r_pt < r_end) * (age_pt > 0)                 * np.minimum(r_pt / self.R_ts, 3.0) ** (self.g_r - 0.1)
            u_arc = np.linspace(0, 1, len(ph))
            lump = np.exp((self.wisp_lump[k][None, :] * np.sin(np.pi * np.arange(2, 6)[None, :] * u_arc[:, None]
                                                                + self.wisp_lph[k][None, :])).sum(1))
            edge = np.sin(np.pi * u_arc) ** 0.5
            beta_loc = self.flow_beta * (self.R_ts / r_pt) ** 2  # local flow speed
            tzw = (-np.sin(ph)[:, None] * self.e1 + np.cos(ph)[:, None] * self.e2)[:, 2]
            b = self.wisp_amp[k] * fade * lump * edge * self._doppler(beta_loc, z, 2.0) * self._bgeo(z, tzw, beta_loc, 2.0)
            if self.inj_eq:
                b *= 1 - np.exp(-np.maximum(r_pt - self.R_ts, 0) / self.inj_lw)
            b *= R * self.share["wisp"] * 0.2 / len(ph)
            grow = np.clip((r_pt - self.R_ts) / max(r_end - self.R_ts, 1), 0, 1)
            place(x, y, b, 4.0 + 6.0 * grow, tab.power_law(self.g_r - 0.1 + self._dgam(r_pt)))

        # Jets.
        impact = None
        if self.simjets:
            from pipeline.sim.hydro3d import KT_BINS as sj_kt
        for ji, j in enumerate(self.jets):
            u0 = np.array([self.a3[0], self.a3[1]]) * j["side"]
            u0 = u0 / np.linalg.norm(u0)
            u = u0  # the spin axis does not swing as a whole; motion is carried out along the flow
            perp = np.array([-u[1], u[0]])
            dop = self._doppler(j["beta"], j["cos_t"], 1.3)
            # Inner jet: bright and narrow, gently curved, made of a few knots on a faint base; fades in
            # and out over a few pixels at both ends.
            a0, a1 = j["inner"]
            si = np.arange(a0 - 3, a1 + 3, 0.5)
            Lin = max(a1 - a0, 1.0)
            ql = np.clip((si - a0) / Lin, 0, 1)
            ramp = np.clip((si - a0) / 3 + 0.5, 0, 1) * np.clip((a1 - si) / 3 + 0.5, 0, 1)
            wig = 0.5 * j["inner_wig"](t)
            off = sum(c * Lin * np.sin((k + 1) * np.pi * ql + ph + wig)
                      for k, (c, ph) in enumerate(zip(j["inner_c"], j["inner_cph"]))) * np.sin(np.pi * ql)
            gk = np.exp(-0.5 * ((ql[:, None] - j["inner_kpos"][None, :]) / j["inner_kw"][None, :]) ** 2)
            fk = j["inner_kb"](T_REF + (t - T_REF) * doppler_time(j["beta"], j["cos_t"]))
            prof = j["inner_base"] + (gk * j["inner_kamp"] * fk).sum(1)
            prof /= max(j["inner_base"] + (gk * j["inner_kamp"]).sum(1).mean(), 1e-9)
            bi = ramp * prof * j["inner_amp"] * j["inner_weak"] * (1 + 0.3 * j["inner_flick"](t)) * dop
            k_in = R * self.share["jet"] * 0.5 / max(len(si) * 2.0, 1)
            place(si * u[0] + off * perp[0], si * u[1] + off * perp[1], bi * k_in, j["inner_w"] * (1 + 0.6 * ql),
                  tab.power_law(1.2), wind=False)
            sj = self.simjets.get(ji)
            if sj is not None:
                # Outer jet (and, if confined, its splash and the heated gas) from the 3D simulation.
                # Mean total matches the drawn outer jet: k_out per point, ~0.72 mean profile, 2L points.
                px, py, wts, g = sj.points(t)
                if sj.mode == "free" and os.environ.get("SIM_SIMJET_BEND", "0") == "1":
                    # Off by default: copies the drawn jet's bend onto the sim jet after the run (parametric, gave
                    # bead chains). Bends now come from driven turbulence in the sim (jet3d_sky.py, SIM_JET_TURB).
                    sa = np.clip(px * u[0] + py * u[1] - a1, 0, None)
                    sgrid = np.arange(0, 1.3 * j["L"] + 1, 0.5)
                    dl = np.interp(sa, sgrid, self._outer_dlt(j, sgrid, t, a1)[0])
                    px, py = px + dl * perp[0], py + dl * perp[1]
                sg = 0.6 * g
                k_out = k_in * 2.0 * j["dim"] * j["outer_amp"] * (j["width"] / j["inner_w"])
                cv.add(px + p0[0], py + p0[1], wts[0] * k_out * 0.72 * 2 * j["L"] * dop, sg,
                       tab.power_law(j["g0"] + 0.5 * j["dg"]))
                if sj.has_th:
                    kc = R * self.share["clumps"]
                    for k, kt in enumerate(sj_kt):
                        m = wts[1 + k] > 0
                        if m.any():
                            cv.add(px[m] + p0[0], py[m] + p0[1], wts[1 + k][m] * kc, sg, tab.thermal(kt, self.simjet_mix))
                continue
            # Outer jet centre line, starting where the inner jet stops.
            s = np.arange(0, j["L"], 0.5)
            q = s / j["L"]
            dlt, zb = self._outer_dlt(j, s, t, a1)
            sx = (a1 + s) * u[0] + dlt * perp[0]
            sy = (a1 + s) * u[1] + dlt * perp[1]
            # Blobs moving outward and fading fast.
            kage = t - j["knot_t"]
            ks = j["knot_v"] * kage
            on = (kage > 0) & (ks < j["L"]) & (kage < 6 * j["knot_life"])
            blobs = np.zeros_like(s)
            for k in np.flatnonzero(on):
                blobs += j["knot_amp"][k] * np.exp(-kage[k] / j["knot_life"][k]) * \
                    np.exp(-0.5 * ((s - ks[k]) / j["knot_w"][k]) ** 2)
            b = (1 + 0.3 * j["flick"](t_r) + blobs) * np.exp(-0.7 * q)
            bz = b * np.maximum(1 + zb, 0.2) ** j["g0"]
            b = bz * b.sum() / max(bz.sum(), 1e-12)  # zones redistribute, the total stays put
            k_out = k_in * 2.0 * j["dim"] * j["outer_amp"] * (j["width"] / j["inner_w"])
            gam = j["g0"] + j["dg"] * q
            spec = tab.power_law(gam)
            # Fraying: past fray_q the jet splits into strands that spread apart, each wiggling on its
            # own, while part of the flux turns into a widening mist.
            f = np.clip((q - j["fray_q"]) / (1 - j["fray_q"]), 0, 1)
            rf = self.reflect
            place(sx, sy, b * (1 - f) * k_out * dop, j["width"], spec, reflect=rf)
            nst = len(j["strands"])
            for off, pw, wg, amp_w, lam_rel in j["strands"]:
                d_st = off * f ** pw + wg(t_r) * amp_w * f * np.sin(2 * np.pi * j["knot_v"] * t_r / (lam_rel * j["L"] * 0.3))
                place(sx + d_st * perp[0], sy + d_st * perp[1], b * f * (1 - j["mist"]) / nst * k_out * dop,
                      j["width"] * 0.6, spec, reflect=rf)
            place(sx, sy, b * f * j["mist"] * k_out * dop, j["width"] * (1 + 4 * f), tab.power_law(gam + 0.2), reflect=rf)
            if self.wall is not None and self.reflect and j is self.jets[0]:
                dd = self.wall.depth(sx + p0[0], sy + p0[1])
                hit = np.flatnonzero(dd > 0)
                impact = np.array([sx[hit[0]], sy[hit[0]]]) + p0 if len(hit) else None

        # Halo.
        hx, hy = self.halo[:, 0], self.halo[:, 1]
        hw, hg = self._halo_turb(t) if self.turb is not None else (self.halo_w, self.halo_gam)
        hb = hw * R * self.share["halo"] / len(hx) * self._engine(t, float(self._flow_time(self.R2)))
        place(hx, hy, hb, self.halo_sig, tab.power_law(hg))
        ox, oy = self.outer_neb[:, 0], self.outer_neb[:, 1]
        place(ox, oy, np.full(len(ox), R * self.share["outer"] / len(ox)), max(6.0, 0.2 * self.R2),
              tab.power_law(self.halo_g0 + self.halo_dg + 0.1))

        if self.trail is not None and self.share["trail"] > 0:
            tx, ty = self.trail[:, 0], self.trail[:, 1]
            place(tx, ty, np.full(len(tx), R * self.share["trail"] / len(tx)), max(3.0, 0.1 * self.R2),
                  tab.power_law(self.halo_g0 + 0.6 * self.halo_dg))

        if self.clumps is not None and not self.simjets:
            c = self.clumps
            boost = np.ones(len(c["amp"]))
            if impact is not None:
                dist2 = ((c["pos"] - impact) ** 2).sum(1)
                boost += 4.0 * np.exp(-dist2 / (2 * (0.4 * self.R2) ** 2))
            for mix in np.unique(c["mix"]):
                m = c["mix"] == mix
                cv.add(c["pos"][m, 0], c["pos"][m, 1], c["amp"][m] * boost[m] * R * self.share["clumps"] / c["amp"].sum(),
                       c["w"][m], tab.thermal(c["kt"][m], str(mix)))

        if wall_x:
            x, y = np.concatenate(wall_x), np.concatenate(wall_y)
            w, s = np.concatenate(wall_w), np.concatenate(wall_s)
            cv.add(x, y, w, self.wall_sig, s)
        return cv.render()


class BowShock:
    """A pulsar moving faster than sound through the gas around it (often after leaving its remnant).

    The wind is swept back: a bow-shaped shell ahead of the pulsar at the standoff distance r0, where
    wind pressure equals ram pressure, and a long tail behind it. Shell shape: Wilkin (1996),
    R(theta) = r0 sqrt(3 (1 - theta cot theta)) / sin theta. The tail widens slowly, gets softer with
    distance (electrons cool), sways, and carries clumps backward. Some bow-shock pulsars also show
    a long, thin, straight X-ray filament at a large angle to their motion ("misaligned outflows",
    e.g. the Lighthouse and Guitar nebulae; catalogue in 2410.01807): particles escaping along the
    interstellar magnetic field.
    """

    def __init__(self, rng: np.random.Generator, n: int, kind: str = "bowshock"):
        self.n, self.kind = n, kind
        U = rng.uniform
        half = 0.46 * n
        self.d = float(np.exp(U(np.log(300), np.log(6000))))
        self.nh = 0.01 + U(0.1, 0.5) * self.d / 1000
        self.tab = Tables(self.nh)
        self.rate_total = float(np.exp(U(np.log(0.3), np.log(30))))
        self.dir = U(0, 2 * np.pi)
        self.m = _unit(self.dir)
        self.perp = np.array([-self.m[1], self.m[0]])
        self.los = np.radians(U(-60, 60))  # tilt of the motion out of the sky plane
        v = U(300, 1500)
        self.pm = self.m * px_per_yr(v * np.cos(self.los), self.d)
        self.start = self.m * half * U(0.2, 0.5)  # pulsar placed ahead of centre so the tail fits
        # Standoff where wind pressure meets ram pressure (Olmi & Bucciantini 2023 eq 12). Bow-shock pulsars
        # are older and weaker than torus-jet ones. Chandra-detected ones are biased to high Edot (Mouse
        # 2.5e36, Lighthouse 1.4e37), so 1e34.5-1e37; gas 0.003-1 per cm^3 (much of it hot and thin).
        from pipeline.sim.evolve import standoff
        self.Edot = float(10 ** U(34.5, 37.0))
        self.n_ism = float(10 ** U(-2.5, 0.0))
        self.r0 = float(np.clip(standoff(self.Edot, self.n_ism, v) / (PIX / 206265 * self.d), 1.5, 25.0))
        self.tail_L = U(0.4, 1.0) * half * 1.4 * np.cos(self.los)
        self.tail_w0 = U(1.0, 2.5) * self.r0
        self.tail_flow = px_per_yr(U(0.02, 0.3) * C_KMS, self.d) * np.cos(self.los)
        self.sway = Wiggle(rng, 1.0, 15.0, 3)
        self.sway_amp = U(0, 0.08) * self.tail_L
        self.sway_lam = U(0.3, 1.0) * self.tail_L
        rate = U(1, 8)
        # Clump history must reach back a full tail crossing (tail_L / tail_flow) before the first epoch.
        # It used to start at 1940: on a slow tail (1 px/yr) the clumps stopped 77 px out, a sharp end.
        horizon = min(self.tail_L / max(self.tail_flow, 1e-3), 400.0)
        tb = np.cumsum(rng.exponential(1 / rate, int(rate * (horizon + 40)) + 50)) + (1999 - horizon)
        self.cl_t = tb[tb < 2030]
        # Expected clump light on at once: rate x crossing time x mean fade (1 - e^-2) / 2. The old fixed
        # norm (10 clumps) let slow tails hold hundreds of clumps at 28x their share (bowshock:0).
        self.cl_norm = max(rate * horizon * (1 - np.exp(-2)) / 2, 1.0)
        self.cl_amp = rng.lognormal(0, 0.6, len(self.cl_t))
        self.cl_off = rng.normal(0, 0.5, len(self.cl_t))
        self.cl_w = U(1.0, 3.0, len(self.cl_t)) * self.r0 * 0.5
        self.g0, self.dg = U(1.4, 1.8), U(0.3, 0.9)
        self.fil = None
        if rng.random() < 0.35:
            ang = self.dir + np.pi + np.radians(U(30, 150)) * rng.choice([-1, 1])
            self.fil = dict(u=_unit(ang), L=U(0.3, 0.9) * half, w=U(0.8, 2.0), curve=rng.normal(0, 0.05),
                            flick=Wiggle(rng, 1.0, 10.0, 2), g=U(1.4, 1.9))
        self.share = dict(psr=U(0.15, 0.4), core=U(0.05, 0.15), shell=U(0.08, 0.2), tail=U(0.3, 0.5),
                          clumps=U(0.05, 0.15), fil=U(0.02, 0.08) if self.fil else 0.0)
        tot = sum(self.share.values())
        self.share = {k: x / tot for k, x in self.share.items()}
        th = np.linspace(0.05, 2.3, 120)
        al = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        self.th, self.al = np.meshgrid(th, al)
        # Jets. Body frame: x along the 3D motion, y along the sky perpendicular, z the rest. Spin axis at
        # angle psi to the motion: young pulsars' spins tend to line up with their kicks (Johnston et al. 2005,
        # Noutsos et al. 2012), so 60% within ~20 deg, the rest isotropic (the split is a guess).
        psi = abs(rng.normal(0, np.radians(20))) if rng.random() < 0.6 else np.arccos(rng.random())
        psi = float(min(psi, np.pi / 2))
        chi = U(0, 2 * np.pi)
        self.jet_psi = psi
        self.a_f = np.array([np.cos(psi), np.sin(psi) * np.cos(chi), np.sin(psi) * np.sin(chi)])  # forward jet
        self.jet_chi = chi
        # The forward jet runs into the bow shell within ~r0, stalls, spreads over the shell's inner face as a
        # cap and slides back along it as sheets; the rear jet is bent into the tail by the ram pressure (3D
        # MHD: Barkov, Lyutikov & Khangulyan 2019; Olmi & Bucciantini 2019). Sheets wrap all the way round when
        # the jet hits the apex and stay one-sided when it hits the flank (Geminga-like lateral tails).
        self.cap_w = U(0.25, 0.5)  # cap angular size (rad)
        self.sheet_lam = U(0.6, 1.5)  # sheet fade, in shell polar angle
        self.sheet_al = 0.5 + 2.5 * np.cos(psi) ** 4  # sheet azimuthal spread (rad)
        self.rip_T, self.rip_ph = U(0.5, 3.0), U(0, 2 * np.pi)  # ripples sliding back (guess)
        self.jet_flick = Wiggle(rng, 0.5, 5.0, 3)
        self.back_L = min(U(4.0, 15.0) * self.r0, 0.6 * self.tail_L)
        self.back_bend = U(1.0, 3.0) * self.r0  # turning length of the rear jet
        self.kink_A, self.kink_lam = U(0.2, 0.8), U(2.0, 5.0)
        for k, v in (("jet_f", U(0.02, 0.06)), ("dome", U(0.04, 0.12)), ("jet_b", U(0.04, 0.12))):
            self.share[k] = v
        tot = sum(self.share.values())
        self.share = {k: x / tot for k, x in self.share.items()}
        thj = np.linspace(0.02, 2.5, 100)
        alj = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        self.thj, self.alj = (a.ravel() for a in np.meshgrid(thj, alj))

    def params(self) -> dict:
        return dict(kind=self.kind, arch="bowshock", d_pc=self.d, nh=self.nh, rate=self.rate_total, r0_px=self.r0,
                    Edot=self.Edot, n_ism=self.n_ism,
                    tail_L=self.tail_L, los_deg=float(np.degrees(self.los)), filament=self.fil is not None,
                    spin_psi_deg=float(np.degrees(self.jet_psi)),
                    pm_px_yr=float(np.hypot(*self.pm)))

    def rate(self, t: float) -> np.ndarray:
        cv = Canvas(self.n)
        tab, R = self.tab, self.rate_total
        p0 = self.start + self.pm * (t - T_REF)
        m, pp = self.m, self.perp
        cv.add(p0[0], p0[1], R * self.share["psr"], 0.0, tab.power_law(1.7) * 0.7 + tab.thermal(0.2) * 0.3)
        cv.add(p0[0], p0[1], R * self.share["core"], 0.5 * self.r0, tab.power_law(1.5))
        # Bow shell (3D surface around the motion axis, projected; thin gas so the limb is brighter).
        th, al = self.th.ravel(), self.al.ravel()
        Rt = self.r0 * np.sqrt(np.clip(3 * (1 - th / np.tan(th)), 0, None)) / np.sin(th)
        ax_c = Rt * np.cos(th) * np.cos(self.los)
        lat = Rt * np.sin(th) * np.cos(al)
        x = p0[0] + ax_c * m[0] + lat * pp[0]
        y = p0[1] + ax_c * m[1] + lat * pp[1]
        b = np.exp(-th / 0.8) * np.sin(th)
        cv.add(x, y, b * R * self.share["shell"] / b.sum(), 1.2, tab.power_law(1.6 + 0.4 * th / 2.3))
        # Tail.
        s = np.arange(0, self.tail_L, 0.5)
        q = s / max(self.tail_L, 1)
        sw = self.sway_amp * q * np.sin(2 * np.pi * (s / self.sway_lam - 0.3 * self.sway(t)))
        cx = p0[0] - s * m[0] + sw * pp[0]
        cy = p0[1] - s * m[1] + sw * pp[1]
        wdt = self.tail_w0 * np.sqrt(1 + 3 * q)
        b = np.exp(-1.5 * q)
        cv.add(cx, cy, b * R * self.share["tail"] / b.sum(), wdt, tab.power_law(self.g0 + self.dg * q))
        # Clumps carried back along the tail, fading as they go.
        age = t - self.cl_t
        sc = self.tail_flow * age
        on = (age > 0) & (sc < self.tail_L)
        if on.any():
            sk = sc[on]
            qk = sk / max(self.tail_L, 1)
            swk = self.sway_amp * qk * np.sin(2 * np.pi * (sk / self.sway_lam - 0.3 * self.sway(t)))
            lat = swk + self.cl_off[on] * self.tail_w0 * np.sqrt(1 + 3 * qk)
            kx = p0[0] - sk * m[0] + lat * pp[0]
            ky = p0[1] - sk * m[1] + lat * pp[1]
            kb = self.cl_amp[on] * np.exp(-2 * qk)
            cv.add(kx, ky, kb * R * self.share["clumps"] / max(self.cl_amp.mean() * self.cl_norm, 1e-9), self.cl_w[on],
                   tab.power_law(self.g0 + self.dg * qk))
        if self.fil is not None:
            f = self.fil
            s = np.arange(0, f["L"], 0.5)
            fp = np.array([-f["u"][1], f["u"][0]])
            bend = f["curve"] * s ** 2 / max(f["L"], 1)
            x = p0[0] + s * f["u"][0] + bend * fp[0]
            y = p0[1] + s * f["u"][1] + bend * fp[1]
            b = np.exp(-s / f["L"]) * (1 + 0.3 * f["flick"](t))
            cv.add(x, y, b * R * self.share["fil"] / b.sum(), f["w"], tab.power_law(f["g"]))
        self._jets(cv, p0, t)
        return cv.render()

    def _wall(self, th):
        return self.r0 * np.sqrt(np.clip(3 * (1 - th / np.tan(th)), 0, None)) / np.sin(th)

    def _proj(self, v, p0):
        """Body-frame points (..., 3) to sky pixels."""
        a = v[..., 0] * np.cos(self.los) - v[..., 2] * np.sin(self.los)
        return p0[0] + a * self.m[0] + v[..., 1] * self.perp[0], p0[1] + a * self.m[1] + v[..., 1] * self.perp[1]

    def _jets(self, cv, p0, t):
        tab, R = self.tab, self.rate_total
        fl = 1 + 0.3 * self.jet_flick(t)
        psi, af = self.jet_psi, self.a_f
        # Forward jet: from the pulsar to 85% of the way to the shell.
        Rw = self._wall(max(psi, 0.02))
        sf = np.arange(0, 0.85 * Rw, 0.3)
        if len(sf):
            x, y = self._proj(sf[:, None] * af, p0)
            cv.add(x, y, np.full(len(sf), R * self.share["jet_f"] * fl / len(sf)), max(0.6, 0.06 * self.r0),
                   tab.power_law(1.4))
        # Cap and sheets on the shell's inner face (at 0.9 of the shell radius).
        th, al = self.thj, self.alj
        n = np.stack([np.cos(th), np.sin(th) * np.cos(al), np.sin(th) * np.sin(al)], -1)
        dlt = np.arccos(np.clip(n @ af, -1, 1))
        cap = np.exp(-dlt / self.cap_w)
        dal = np.angle(np.exp(1j * (al - self.jet_chi)))
        back = np.clip(th - psi, 0, None)
        rip = 1 + 0.5 * np.sin(2 * np.pi * (back / 0.4 - t / self.rip_T) + self.rip_ph)
        sheet = (th > psi) * np.exp(-0.5 * (dal / self.sheet_al) ** 2) * np.exp(-back / self.sheet_lam) * rip
        w = cap + 0.7 * sheet
        rw = 0.9 * self._wall(th)
        x, y = self._proj(rw[:, None] * n, p0)
        cv.add(x, y, w * R * self.share["dome"] * fl / max(w.sum(), 1e-9), np.maximum(0.8, 0.1 * rw),
               tab.power_law(1.5 + 0.3 * th / 2.5))
        # Rear jet: leaves along -af and turns into the tail (direction -x) over back_bend.
        ds = 0.5
        nb = max(int(self.back_L / ds), 2)
        sb = np.arange(nb) * ds
        d = -af[None, :] + (sb / self.back_bend)[:, None] * np.array([-1.0, 0, 0])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pts = np.cumsum(d * ds, 0)
        q = sb / self.back_L
        # Kink waves riding back along it, growing with distance (as the drawn torus-jet kinks; amplitude and
        # wavelength in units of r0 are a guess).
        lam, T = self.kink_lam * self.r0, self.rip_T
        ph = 2 * np.pi * (sb / lam - t / T)
        pts = pts + (self.kink_A * self.r0 * q)[:, None] * np.stack(
            [np.zeros_like(sb), np.sin(ph + self.rip_ph), 0.6 * np.cos(1.3 * ph)], -1)
        bb = np.exp(-1.5 * q) * (1 + 0.4 * np.sin(2 * np.pi * (sb / max(2 * self.r0, 2) - t / self.rip_T)))
        x, y = self._proj(pts, p0)
        cv.add(x, y, bb * R * self.share["jet_b"] * fl / bb.sum(),
               np.maximum(0.6, 0.15 * self.r0) * (1 + 3 * q), tab.power_law(1.5 + 0.4 * q))


class Remnant:
    def __init__(self, rng: np.random.Generator, n: int, kind: str = "casa"):
        self.n, self.kind = n, kind
        U = rng.uniform
        pri = {
            "casa": dict(age=(320, 350), m=(0.55, 0.75), nh=(1.0, 1.5), rate=(60, 250), knots=700, mixes=("si", "si", "fe", "o"),
                         wall=0.4, jet=0.8, cco=0.9),
            "kepler": dict(age=(390, 410), m=(0.5, 0.7), nh=(0.5, 0.7), rate=(20, 80), knots=350, mixes=("fe", "fe", "si", "ism"),
                           wall=0.9, jet=0.1, cco=0.0),
            "tycho": dict(age=(425, 440), m=(0.45, 0.65), nh=(0.6, 0.8), rate=(30, 120), knots=450, mixes=("si", "fe", "ism"),
                          wall=0.6, jet=0.0, cco=0.0),
        }[kind]
        self.age = U(*pri["age"])
        self.nh = U(*pri["nh"])
        self.tab = Tables(self.nh)
        self.rate_total = np.exp(U(np.log(pri["rate"][0]), np.log(pri["rate"][1])))
        self.Rbar = U(0.36, 0.44) * n
        self.m0 = U(*pri["m"])
        self.lshape = [(l, rng.normal(0, 0.04 / l), U(0, 2 * np.pi)) for l in range(1, 7)]
        self.rim_mod = [(l, U(0.1, 0.5) / l ** 0.5, Wiggle(rng, 3.0, 40.0, 3), U(0, 2 * np.pi)) for l in range(1, 12)]
        self.rim_g = U(2.4, 3.2)
        self.rim_w = U(1.0, 2.5)
        self.rim_spots = [(U(0, 2 * np.pi), U(0.03, 0.12), U(2000, 2025), U(1, 6), rng.lognormal(0, 0.5))
                          for _ in range(rng.integers(2, 10))]
        self.shell_kt = U(0.5, 1.5)
        self.wall = None
        if rng.random() < pri["wall"]:
            self.wall = Wall(U(0, 2 * np.pi), self.Rbar * U(0.85, 1.02))
        self.wall_gain = U(1.5, 5.0)
        # Ejecta knots: 3D directions, starting radius share, expansion index, light curve, temperature.
        K = int(pri["knots"] * U(0.6, 1.4))
        d = rng.normal(size=(K, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.k_dir = d
        self.k_r0 = U(0.35, 0.95, K)
        self.k_m = U(0.7, 1.0, K)
        self.k_on = U(1950, 2030, K)
        self.k_rise = U(0.5, 5, K)
        self.k_fade = np.exp(U(np.log(5), np.log(80), K))
        self.k_amp = rng.lognormal(0, 0.8, K)
        self.k_w = U(1.0, 4.0, K)
        self.k_kt0 = np.exp(U(np.log(0.6), np.log(3.0), K))
        self.k_dkt = rng.normal(0, 0.02, K)  # change in temperature per year, fractional
        mixes = pri["mixes"]
        self.k_mix = np.array([mixes[i] for i in rng.integers(len(mixes), size=K)])
        # Ejecta jet (Cas A-like): narrow cone of faster knots.
        self.jet = None
        if rng.random() < pri["jet"]:
            jd = rng.normal(size=3)
            jd[2] *= 0.3
            jd /= np.linalg.norm(jd)
            J = int(K * 0.08)
            cone = jd + rng.normal(0, 0.12, (J, 3))
            cone /= np.linalg.norm(cone, axis=1, keepdims=True)
            self.jet = dict(dir=cone, r0=U(0.7, 1.35, J), amp=rng.lognormal(0, 0.6, J), on=U(1950, 2030, J))
        self.cco = rng.random() < pri["cco"]
        self.cco_off = rng.normal(0, 0.03, 2) * self.Rbar
        # Diffuse interior: fixed points in a sphere.
        P = 5000
        v = rng.normal(size=(P, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        self.diff = v * (U(0, 1, (P, 1)) ** (1 / 3)) * 0.75
        self.share = dict(rim=U(0.1, 0.3), shell=U(0.15, 0.3), knots=U(0.3, 0.5), diff=U(0.05, 0.15), cco=0.01 if self.cco else 0)
        s = sum(self.share.values())
        self.share = {k: x / s for k, x in self.share.items()}

    def params(self) -> dict:
        return dict(kind=self.kind, age=self.age, nh=self.nh, rate=self.rate_total, R_px=self.Rbar, m=self.m0,
                    wall=self.wall is not None, knots=len(self.k_r0), jet=self.jet is not None, cco=self.cco,
                    rim_speed_px_yr=self.m0 * self.Rbar / self.age)

    def _grow(self, t, m):
        return ((self.age + t - 2000.0) / self.age) ** m

    def _clamp(self, x, y):
        """Hold points behind the wall; returns new x, y, and how hard each point is pressed."""
        if self.wall is None:
            return x, y, np.zeros_like(x)
        dpt = self.wall.depth(x, y)
        k = 6.0
        soft = k * np.log1p(np.exp(np.clip(dpt / k, -30, 30)))  # smooth max(dpt, 0)
        x = x - self.wall.nv[0] * soft
        y = y - self.wall.nv[1] * soft
        return x, y, soft

    def rate(self, t: float) -> np.ndarray:
        cv = Canvas(self.n)
        tab, R = self.tab, self.rate_total
        phi = np.linspace(0, 2 * np.pi, 2880, endpoint=False)
        shape = 1 + sum(c * np.cos(l * phi + p) for l, c, p in self.lshape)
        Rf = self.Rbar * shape * self._grow(t, self.m0)
        x, y = Rf * np.cos(phi), Rf * np.sin(phi)
        x, y, press = self._clamp(x, y)
        mod = np.zeros_like(phi)
        for l, a, wg, p in self.rim_mod:
            mod += a * wg(t) * np.cos(l * phi + p)
        b = np.exp(mod)
        for p0, wd, tpk, dur, amp in self.rim_spots:
            dphi = np.angle(np.exp(1j * (phi - p0)))
            b += amp * np.exp(-0.5 * (dphi / wd) ** 2) * np.exp(-0.5 * ((t - tpk) / dur) ** 2)
        b *= 1 + self.wall_gain * (1 - np.exp(-press / 8))
        cv.add(x, y, b * R * self.share["rim"] / b.size, self.rim_w + press * 0.1, tab.power_law(self.rim_g))
        # Shocked gas just inside the rim.
        xs, ys, ps = self._clamp(0.94 * Rf * np.cos(phi), 0.94 * Rf * np.sin(phi))
        bs = (1 + 0.5 * mod) * (1 + 0.5 * self.wall_gain * (1 - np.exp(-ps / 8)))
        cv.add(xs, ys, np.maximum(bs, 0.05) * R * self.share["shell"] / bs.size, 5.0 + 0.08 * ps,
               tab.thermal(self.shell_kt * (1 + 0.2 * np.tanh(ps / 20)), "ism"))

        # Knots.
        r = self.k_r0 * self.Rbar * self._grow(t, self.k_m)
        kx, ky = r * self.k_dir[:, 0], r * self.k_dir[:, 1]
        kx, ky, kp = self._clamp(kx, ky)
        age = t - self.k_on
        light = np.where(age < 0, np.exp(age / self.k_rise), np.exp(-age / self.k_fade))
        light *= self.k_amp * (1 + 0.5 * np.tanh(kp / 10))
        kt = self.k_kt0 * np.exp(self.k_dkt * (t - 2000))
        norm = R * self.share["knots"] / max(self.k_amp.sum() * 0.5, 1e-9)
        for mix in np.unique(self.k_mix):
            m = self.k_mix == mix
            cv.add(kx[m], ky[m], light[m] * norm, self.k_w[m], tab.thermal(kt[m], mix))
        if self.jet is not None:
            jr = self.jet["r0"] * self.Rbar * self._grow(t, 0.95)
            jx, jy = jr * self.jet["dir"][:, 0], jr * self.jet["dir"][:, 1]
            ja = t - self.jet["on"]
            jl = self.jet["amp"] * np.where(ja < 0, np.exp(ja / 2), np.exp(-ja / 30))
            cv.add(jx, jy, jl * norm, 2.0, tab.thermal(1.2, "si"))

        # Diffuse interior.
        dr = self.Rbar * self._grow(t, self.m0)
        dx, dy, _ = self._clamp(self.diff[:, 0] * dr, self.diff[:, 1] * dr)
        cv.add(dx, dy, np.full(len(dx), R * self.share["diff"] / len(dx)), 8.0, tab.thermal(0.8, "ism"))
        if self.cco:
            cv.add(self.cco_off[0], self.cco_off[1], R * self.share["cco"], 0.0, tab.thermal(0.45, "ism"))
        return cv.render()


KINDS = {"vela": PWN, "crab": PWN, "b1509": PWN, "pwn": PWN, "bowshock": BowShock,
         "casa": Remnant, "kepler": Remnant, "tycho": Remnant}


class FieldSources:
    """Unrelated X-ray sources in the field: stars and background galaxies (AGN). Counts above a flux
    S fall roughly as S^-1.5 (log N - log S), most are faint, a few vary. They add fixed points that
    real frames always have, and ride along with the target's absorption."""

    def __init__(self, rng, n: int, nh: float, total: float):
        self.n = n
        k = int(rng.poisson(rng.uniform(5, 30) * (n / 512) ** 2))
        self.xy = rng.uniform(-0.48 * n, 0.48 * n, (k, 2))
        self.flux = np.minimum((1 - rng.random(k)) ** (-1 / 1.5), 200) * rng.uniform(5e-5, 3e-4) * max(total, 1.0) ** 0.3
        self.gam = np.where(rng.random(k) < 0.7, rng.normal(1.8, 0.3, k), rng.normal(3.0, 0.4, k))  # AGN or stars
        self.var = rng.random(k) < 0.3
        self.wig = [Wiggle(rng, 0.1, 5.0, 2) for _ in range(k)]
        self.tab = Tables(nh)

    def add_to(self, img: np.ndarray, t: float) -> np.ndarray:
        if len(self.flux) == 0:
            return img
        f = self.flux * np.array([np.exp(0.4 * w(t)) if v else 1.0 for w, v in zip(self.wig, self.var)])
        cv = Canvas(self.n)
        cv.add(self.xy[:, 0], self.xy[:, 1], f, 0.0, self.tab.power_law(self.gam))
        return img + cv.render()


class _WithField:
    """A sky plus field sources; behaves like the sky."""

    def __init__(self, sky, field):
        self.sky, self.field = sky, field

    def __getattr__(self, name):
        return getattr(self.sky, name)

    def rate(self, t: float) -> np.ndarray:
        return self.field.add_to(self.sky.rate(t), t)

    def params(self) -> dict:
        return dict(self.sky.params(), field_sources=int(len(self.field.flux)))


def make_sky(kind: str, seed: int, n: int, field: bool = True):
    # The build also draws from torch's global generator (field-line seeding, jet nozzle wobble). Seed it from
    # the sky, so a sky is the same whatever ran before it in the process (truth_at rebuilds in a new one).
    try:
        import torch
        torch.manual_seed((int(seed) * 1_000_003 + sum(map(ord, kind))) % (1 << 62))
    except ImportError:
        pass
    sky = KINDS[kind](np.random.default_rng(seed), n, kind)
    if not field:
        return sky
    return _WithField(sky, FieldSources(np.random.default_rng(seed + 7_000_000), n, sky.nh, sky.rate_total))
