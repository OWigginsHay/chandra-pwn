"""Haze from magnetic field lines carried by the nebula flow (pipeline/sim/nebflow.py).

Why. The haze's fine texture used to come from a turbulence library laid round the spin axis: statistics
that look right, but no cause. Here the field itself is followed. The pulsar wind carries toroidal field
loops out through the termination shock; the nebula flow then stretches, folds and compresses them. The
X-ray haze is synchrotron light from electrons on those field lines, j ~ n_e |B_perp|^Gamma, so it
shows where the lines are, how strong their field is, and how they lie against the line of sight.

Model. A few thousand closed loops, each M points, in the flow grid's cell coordinates.
    flux freezing   each segment keeps its mass m. Flux freezing gives B ~ Phi rho l / m for a tube of
                    flux Phi, density rho and length l: stretching a segment strengthens its field.
    seeding         at the start, loops fill the nebula (positions weighted by the haze envelope), as
                    circles round the spin axis with a little tilt and wobble; B = 1 (the nebula mean).
    injection       new loops are born each year just outside the wind sphere, at latitudes weighted
                    sin^2 (the wind's energy), with field B_inj (the field just behind the shock is
                    higher than the nebula mean; Porth et al. 2013 find ~10x).
    resampling      every snapshot each loop is redistributed evenly along its length; segment masses
                    move with the cumulative mass, so B keeps the stretching history.
    cooling         each point keeps tau = integral b^2 dt (years, b = B / B_neb). Electrons radiating at
                    photon energy E have then cooled above E_b = (t1 / tau)^2 b keV (PHYSICS.md 2; at
                    constant b this is the old (t1 / t)^2 b^-3). The photon index steepens by 2 / E_b at
                    the band centre (capped at 1.6) and the brightness drops as exp(-2 / E_b).
    emission        each segment gives L = m x b_perp^Gamma (x the surviving share), placed along the
                    segment at 4 sub-points; b_perp is b times the segment's sin angle to the sight line.
Snapshots every 0.5 yr keep each interval's start state and end positions; a frame between them moves
points linearly. Resampling and injection happen only at snapshot times, so point identities hold within
an interval.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _sample(A, P, G):
    """A (C, G, G, G) [z, y, x]; P (N, 3) cell coords (x, y, z) -> (N, C), trilinear, border."""
    g = (P / (G - 1) * 2 - 1).view(1, -1, 1, 1, 3)
    return F.grid_sample(A[None], g, mode="bilinear", padding_mode="border", align_corners=True).view(A.shape[0], -1).T


class Lines:
    def __init__(self, rng, G, a3, pulsar, R_inj, env, tau_fn, n_seed=2000, M=128, B_inj=3.0, t1=50.0, g0=2.0, dev="cuda"):
        self.G, self.M, self.dev = G, M, torch.device(dev)
        self.a3 = torch.tensor(np.asarray(a3, np.float32), device=self.dev)
        tmp = np.array([0.0, 0.0, 1.0]) if abs(a3[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(a3, tmp)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a3, e1)
        self.e1 = torch.tensor(e1.astype(np.float32), device=self.dev)
        self.e2 = torch.tensor(e2.astype(np.float32), device=self.dev)
        self.pc = torch.tensor(np.asarray(pulsar, np.float32), device=self.dev)  # pulsar, cell coords (x, y, z)
        self.R_inj = R_inj
        self.B_inj, self.t1, self.g0 = B_inj, t1, g0
        self.rng = rng
        # Seed loops: centres sampled from the envelope (G^3 grid, [z, y, x]); each a circle round the axis
        # through its point, wobbled.
        w = env.flatten().double()
        idx = torch.multinomial(w / w.sum(), n_seed, replacement=True)
        z, y, x = idx // (G * G), (idx // G) % G, idx % G
        pts = torch.stack([x, y, z], -1).float() + torch.rand(n_seed, 3, device=self.dev) - 0.5
        self.P, self.m, self.phi, self.tau = self._circles(pts, B=torch.ones(n_seed, device=self.dev), rho=None)
        # Seeds start already aged: tau = the flow time from the shock to their radius at b = 1
        # (tau_fn, the sky's old cooling model), times 0.5-1.5 for mixing.
        r = (pts - self.pc).norm(dim=-1)
        self.tau = (tau_fn(r) * (0.5 + torch.rand(n_seed, device=self.dev)))[:, None] * torch.ones_like(self.tau)
        self.snaps = []

    def _circles(self, pts, B, rho):
        """Loops round the spin axis through the points pts (n, 3), field B (n,). Returns P, m, phi, tau."""
        n, M = len(pts), self.M
        q = pts - self.pc
        za = q @ self.a3
        w = q - za[:, None] * self.a3
        R = w.norm(dim=-1).clamp(min=0.7)
        ph = torch.atan2(w @ self.e2, w @ self.e1)
        s = torch.linspace(0, 2 * np.pi, M + 1, device=self.dev)[:-1]
        g = torch.Generator(device="cpu").manual_seed(int(self.rng.integers(1 << 30)))
        # Wobble: a tilt and two low harmonics in radius and height, so the loops are not perfect circles.
        amp = torch.rand((n, 4), generator=g).to(self.dev) * torch.tensor([0.15, 0.1, 0.15, 0.1], device=self.dev)
        phs = torch.rand((n, 4), generator=g).to(self.dev) * 2 * np.pi
        k = torch.tensor([1.0, 2.0, 1.0, 3.0], device=self.dev)
        dr = amp[:, 0:1] * torch.cos(k[0] * s + phs[:, 0:1]) + amp[:, 1:2] * torch.cos(k[1] * s + phs[:, 1:2])
        dz = amp[:, 2:3] * torch.cos(k[2] * s + phs[:, 2:3]) + amp[:, 3:4] * torch.cos(k[3] * s + phs[:, 3:4])
        Rr = R[:, None] * (1 + dr)
        a = ph[:, None] + s[None]
        P = (self.pc + za[:, None, None] * self.a3 + (dz * R[:, None])[..., None] * self.a3
             + Rr[..., None] * (torch.cos(a)[..., None] * self.e1 + torch.sin(a)[..., None] * self.e2))
        P = P.clamp(0, self.G - 1)
        l = (torch.roll(P, -1, 1) - P).norm(dim=-1).clamp(min=1e-4)
        # Equal mass per loop: m per segment = l / L (unit loop mass); phi so that B = phi rho l / m = B
        # with rho = 1 at the start.
        L = l.sum(1, keepdim=True)
        m = l / L
        phi = B[:, None] / L
        return P, m, phi.expand(-1, M).contiguous(), torch.zeros_like(m)

    def inject(self, n, W):
        if n <= 0:
            return
        g = self.rng
        # Latitude weighted sin^2 theta: rejection sample.
        th = []
        while len(th) < n:
            t = np.arccos(g.uniform(-1, 1, 4 * n))
            th.extend(t[g.uniform(0, 1, 4 * n) < np.sin(t) ** 2].tolist())
        th = torch.tensor(np.array(th[:n], np.float32), device=self.dev)
        ph = torch.tensor(g.uniform(0, 2 * np.pi, n).astype(np.float32), device=self.dev)
        r = 1.15 * self.R_inj
        pts = (self.pc + r * torch.cos(th)[:, None] * self.a3
               + r * torch.sin(th)[:, None] * (torch.cos(ph)[:, None] * self.e1 + torch.sin(ph)[:, None] * self.e2))
        P, m, phi, tau = self._circles(pts, torch.full((n,), self.B_inj, device=self.dev), None)
        # Rescale phi for the local density at birth (B = phi rho l / m).
        rho = _sample(W[0:1], P.reshape(-1, 3), self.G).view(n, -1)
        phi = phi / rho.mean(1, keepdim=True).clamp(min=1e-3)
        self.P = torch.cat([self.P, P])
        self.m = torch.cat([self.m, m])
        self.phi = torch.cat([self.phi, phi])
        self.tau = torch.cat([self.tau, tau])

    def B(self, W):
        n, M = self.m.shape
        rho = _sample(W[0:1], self.P.reshape(-1, 3), self.G).view(n, M)
        d = torch.roll(self.P, -1, 1) - self.P
        l = d.norm(dim=-1).clamp(min=1e-4)
        return self.phi * rho * l / self.m.clamp(min=1e-12), d / l[..., None]

    def vmax(self, W):
        return float(self.vmax_t(W))

    def _outer(self, P):
        """Points outside the free wind (r > r_free, cells), which set the substep length."""
        r_free = getattr(self, "r_free", 0.0)
        return (P - self.pc).norm(dim=-1) > r_free

    def vmax_t(self, W):
        """Fastest flow speed at any line point outside the free wind, as a GPU scalar (no sync)."""
        P = self.P.reshape(-1, 3)
        v = _sample(W[1:4], P, self.G).abs().amax(-1)
        return (v * self._outer(P)).amax()

    def advance(self, W, dt_code, dt_yr, cons=False):
        """Move points with the flow (midpoint rule) and add cooling exposure.

        cons: W is the solver's conserved state (rho, momentum, ...): velocity at a point is interpolated
        momentum over interpolated density, so no full-grid conversion is needed (the B field only uses
        rho, which is the same in both). dt_code and dt_yr may be GPU scalars. Leaves the fastest speed at
        the points, self.vm (GPU scalar), for the next substep's length."""
        n, M = self.m.shape
        P = self.P.reshape(-1, 3)
        if cons:
            def vel(Q):
                s = _sample(W[0:4], Q, self.G)
                return s[:, 1:4] / s[:, 0:1].clamp(min=1e-6)
        else:
            def vel(Q):
                return _sample(W[1:4], Q, self.G)
        v1 = vel(P)
        self.vm = (v1.abs().amax(-1) * self._outer(P)).amax()
        v2 = vel((P + 0.5 * dt_code * v1).clamp(0, self.G - 1))
        # Moves capped at 2 cells: only points in the free wind (~c, no haze) reach it; they get to the shock
        # a few substeps late instead of setting a short substep for every point.
        d = dt_code * v2
        d = d * (2.0 / d.norm(dim=-1, keepdim=True).clamp(min=2.0))
        self.P = (P + d).clamp(0, self.G - 1).view(n, M, 3)
        b, _ = self.B(W)
        self.tau = self.tau + b.clamp(max=30) ** 2 * dt_yr

    def resample(self):
        n, M = self.m.shape
        Pc = torch.cat([self.P, self.P[:, :1]], 1)
        l = (Pc[:, 1:] - Pc[:, :-1]).norm(dim=-1)
        s = torch.cat([torch.zeros(n, 1, device=self.dev), l.cumsum(1)], 1)  # (n, M+1)
        cm = torch.cat([torch.zeros(n, 1, device=self.dev), self.m.cumsum(1)], 1)
        tgt = s[:, -1:] * torch.arange(M + 1, device=self.dev)[None] / M
        k = torch.searchsorted(s.contiguous(), tgt.contiguous()).clamp(1, M)
        s0, s1 = s.gather(1, k - 1), s.gather(1, k)
        f = ((tgt - s0) / (s1 - s0).clamp(min=1e-9)).clamp(0, 1)
        P0 = Pc.gather(1, (k - 1)[..., None].expand(-1, -1, 3))
        P1 = Pc.gather(1, k[..., None].expand(-1, -1, 3))
        Pn = P0 + f[..., None] * (P1 - P0)
        cmn = cm.gather(1, k - 1) + f * (cm.gather(1, k) - cm.gather(1, k - 1))
        tc = torch.cat([self.tau, self.tau[:, :1]], 1)
        taun = tc.gather(1, k - 1) + f * (tc.gather(1, k) - tc.gather(1, k - 1))
        self.P = Pn[:, :-1].contiguous()
        self.m = (cmn[:, 1:] - cmn[:, :-1]).clamp(min=1e-9)
        self.tau = taun[:, :-1].contiguous()

    def emit(self, W, gam):
        """Per point: luminosity weight and photon index, for the current state."""
        b, t = self.B(W)
        tau = self.tau.clamp(min=1e-3)
        Eb = (self.t1 / tau) ** 2 * b.clamp(min=1e-3)
        dg = 2.0 / Eb
        # Dimming capped at e^-3 (was e^-6). At e^-6 the outer haze was 1.6x too faint against the real Crab profile
        # and the centre too bright (profile error 0.37); e^-3 and e^-1.1 fit equally (0.26-0.28), and e^-1.1 stops
        # burn-off, which is why X-ray nebulae are smaller than radio ones (PHYSICS.md 19). Scan hook SIM_LINE_XCAP.
        import os
        x = torch.exp(-dg.clamp(max=float(os.environ.get("SIM_LINE_XCAP", "3.0"))))
        bp = b * torch.sqrt((1 - t[..., 2] ** 2).clamp(min=0))
        L = self.m * x * bp.clamp(max=30) ** gam
        return L, self.g0 + dg.clamp(max=1.6)

    def snapshot_start(self, W, gam):
        L, g = self.emit(W, gam)
        self._start = (self.P.half().cpu(), L.float().cpu(), g.half().cpu())

    def snapshot_end(self, W, gam, t0, t1):
        L, g = self.emit(W, gam)
        P0, L0, g0 = self._start
        self.snaps.append(dict(t0=t0, t1=t1, P0=P0, P1=self.P.half().cpu(), L0=L0, L1=L.float().cpu(), g0=g0, g1=g.half().cpu()))

    def state(self, t):
        """Interpolated (P, L, g) at year t, on the GPU."""
        k = 0
        for i, s in enumerate(self.snaps):
            if s["t0"] <= t:
                k = i
        s = self.snaps[k]
        f = float(np.clip((t - s["t0"]) / (s["t1"] - s["t0"]), 0, 1))
        d = self.dev
        P = (1 - f) * s["P0"].to(d).float() + f * s["P1"].to(d).float()
        L = (1 - f) * s["L0"].to(d) + f * s["L1"].to(d)
        g = (1 - f) * s["g0"].to(d).float() + f * s["g1"].to(d).float()
        return P, L, g
