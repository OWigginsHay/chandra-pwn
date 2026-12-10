"""3D turbulent magnetised plasma on the GPU: where a nebula's fine streaks come from.

Why. In X-rays a nebula's light is synchrotron emission, j ~ K |B_perp|^Gamma (Gamma = (p+1)/2 ~ 1.5-2,
B_perp the field across the line of sight). Dust plays no part at keV energies. So the thin, brush-like
lines round the Crab's torus trace where the field is strong. Turbulence stretches field lines: a fluid
element stretched by a factor s along B has B ~ s (flux freezing, B / rho ~ stretch). Turbulence
therefore folds the field into thin ribbons and sheets. With a strong ordered field (the nebula's
toroidal field) the eddies are long along B and thin across it (Goldreich and Sridhar 1995,
k_par ~ k_perp^(2/3) L^(-1/3)). Seen from outside, |B_perp|^Gamma then looks like brush strokes aligned
with the field. Lognormal noise, which we used before, gives round blobs instead.

What. Incompressible MHD in a periodic box (side 2 pi, N^3 cells), field in Alfven units (B / sqrt(4 pi rho)):
    du/dt = P[ u x w + J x B ] + f - nu_h k^4 u        w = curl u, J = curl B, P removes div
    dB/dt = curl(u x B) - eta_h k^4 B                 B = B0 x_hat + b
Pseudo-spectral, 2/3 de-aliasing, RK2 with an integrating factor for the hyper-diffusion. The forcing
feeds energy at a fixed rate eps into |k| < 2.5 (linear forcing), so the turbulence settles to a
steady state with u_rms ~ 1. A run saves the total field B at regular times as float16.

Known-answer tests (python -m pipeline.sim.mhd3d --test):
    Alfven wave: b = e sin(k x) y_hat on B0 x_hat oscillates as cos(k B0 t). Period checked to 0.5%.
    Ideal energy: with no diffusion or forcing, E = (u^2 + b^2) / 2 is conserved to 1e-3 over 1 time unit.

Run a library:
    python -m pipeline.sim.mhd3d --n 128 --b0 0.4 1.0 2.0 --out data/sim_lib
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


class MHD:
    def __init__(self, n=128, b0=1.0, eps=0.5, nu_h=None, seed=0, device="cuda"):
        self.n, self.dev = n, torch.device(device)
        k = torch.fft.fftfreq(n, 1.0 / n, device=self.dev)
        kz = torch.fft.rfftfreq(n, 1.0 / n, device=self.dev)
        KX, KY, KZ = torch.meshgrid(k, k, kz, indexing="ij")
        self.K = torch.stack([KX, KY, KZ])  # (3, n, n, n/2+1)
        self.k2 = (self.K ** 2).sum(0)
        self.k2i = torch.where(self.k2 > 0, 1.0 / self.k2.clamp(min=1e-12), torch.zeros_like(self.k2))
        kmax = n / 3
        self.dealias = ((self.K.abs() < kmax).all(0)).to(torch.complex64)
        # Hyper-diffusion that removes energy only near the grid scale: rate 1 at about 0.9 kmax.
        self.nu_h = nu_h if nu_h is not None else 1.0 / (0.9 * kmax) ** 4 * 4.0
        self.force_mask = (self.k2 > 0) & (self.k2 < 2.5 ** 2)
        self.b0 = torch.tensor([b0, 0.0, 0.0], device=self.dev).view(3, 1, 1, 1)
        self.eps = eps
        g = torch.Generator(device="cpu").manual_seed(seed)
        u = torch.randn((3, n, n, n), generator=g).to(self.dev)
        uh = self._proj(torch.fft.rfftn(u, dim=(1, 2, 3)))
        uh = uh * torch.exp(-self.k2 / 4.0)  # large scales only
        e = self.energy(uh)
        self.uh = uh * np.sqrt(0.5 / max(e, 1e-12))
        self.bh = torch.zeros_like(self.uh)
        self.t = 0.0

    # ---- spectral helpers
    def _proj(self, ah):
        kd = (self.K * ah).sum(0)
        return ah - self.K * (kd * self.k2i)[None]

    def _curl(self, ah):
        K = self.K
        return 1j * torch.stack([K[1] * ah[2] - K[2] * ah[1], K[2] * ah[0] - K[0] * ah[2], K[0] * ah[1] - K[1] * ah[0]])

    def _r(self, ah):
        return torch.fft.irfftn(ah, s=(self.n,) * 3, dim=(1, 2, 3))

    def _f(self, a):
        return torch.fft.rfftn(a, dim=(1, 2, 3))

    def energy(self, ah):
        """Mean of a^2 / 2 over the box, from the half spectrum (Parseval)."""
        w = torch.ones_like(self.k2)
        w[..., 1:] = 2.0
        if self.n % 2 == 0:
            w[..., -1] = 1.0
        return float(((ah.abs() ** 2).sum(0) * w).sum() / self.n ** 6 / 2)

    @staticmethod
    def _cross(a, b):
        return torch.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])

    def rhs(self, uh, bh, force=True):
        u, b = self._r(uh), self._r(bh)
        w, J = self._r(self._curl(uh)), self._r(self._curl(bh))
        B = b + self.b0
        nu = self._f(self._cross(u, w) + self._cross(J, B)) * self.dealias
        nb = self._curl(self._f(self._cross(u, B))) * self.dealias
        nu = self._proj(nu)
        if force and self.eps > 0:
            # Linear forcing of the largest scales, power eps: f = eps / (2 E_f) u_f.
            uf = uh * self.force_mask
            ef = self.energy(uf)
            nu = nu + uf * (self.eps / (2 * max(ef, 1e-9)))
        return nu, nb, float(u.abs().max() + B.abs().max())

    def step(self, dt=None, cfl=0.4, force=True, diffuse=True):
        n1u, n1b, vmax = self.rhs(self.uh, self.bh, force)
        if dt is None:
            dt = cfl * (2 * np.pi / self.n) / max(vmax, 1e-6)
        E = torch.exp(-self.nu_h * self.k2 ** 2 * dt) if diffuse else 1.0
        # RK2 (Heun) with integrating factor.
        u1 = (self.uh + dt * n1u) * E
        b1 = (self.bh + dt * n1b) * E
        n2u, n2b, _ = self.rhs(u1, b1, force)
        self.uh = self.uh * E + 0.5 * dt * (n1u * E + n2u)
        self.bh = self.bh * E + 0.5 * dt * (n1b * E + n2b)
        self.t += dt
        return dt

    def field(self):
        """Total field B = B0 + b in real space, (3, n, n, n)."""
        return self._r(self.bh) + self.b0

    def stats(self):
        return dict(t=self.t, Eu=self.energy(self.uh), Eb=self.energy(self.bh))


def test(device):
    # 1. Alfven wave: standing wave b_y = e sin(k x) cos(k B0 t), u_y = -e cos(k x) sin(k B0 t).
    m = MHD(n=32, b0=1.0, eps=0.0, device=device)
    m.uh.zero_()
    x = torch.arange(32, device=m.dev) * 2 * np.pi / 32
    b = torch.zeros((3, 32, 32, 32), device=m.dev)
    kw, e = 2, 1e-3
    b[1] = e * torch.sin(kw * x)[:, None, None]
    m.bh = m._f(b)
    P = 2 * np.pi / (kw * 1.0)
    ts, by = [], []
    while m.t < 1.5 * P:
        m.step(dt=P / 400, force=False, diffuse=False)
        ts.append(m.t)
        by.append(float(m._r(m.bh)[1, 4, 0, 0]) / (e * np.sin(kw * x[4].item())))
    ts, by = np.array(ts), np.array(by)
    cross = ts[1:][(by[:-1] < 0) & (by[1:] >= 0)]  # first upward zero crossing at 3P/4
    P_num = cross[0] / 0.75
    ok1 = abs(P_num / P - 1) < 0.005
    print(f"Alfven wave period: {P_num:.4f} vs {P:.4f} ({'pass' if ok1 else 'FAIL'})")
    # 2. Ideal energy conservation in a turbulent state.
    m = MHD(n=48, b0=1.0, eps=0.0, seed=3, device=device)
    m.bh = m._proj(m._f(torch.randn((3, 48, 48, 48), device=m.dev))) * torch.exp(-m.k2 / 4.0)
    m.bh = m.bh * np.sqrt(0.3 / m.energy(m.bh))
    E0 = m.energy(m.uh) + m.energy(m.bh)
    while m.t < 1.0:
        m.step(cfl=0.2, force=False, diffuse=False)
    E1 = m.energy(m.uh) + m.energy(m.bh)
    ok2 = abs(E1 / E0 - 1) < 1e-3
    print(f"ideal energy: {E0:.5f} -> {E1:.5f}, change {E1 / E0 - 1:+.2e} ({'pass' if ok2 else 'FAIL'})")
    return ok1 and ok2


def run(n, b0, seed, out: Path, t_settle=6.0, t_rec=4.0, dt_snap=0.05, device="cuda"):
    m = MHD(n=n, b0=b0, seed=seed, device=device)
    t0 = time.time()
    while m.t < t_settle:
        m.step()
    snaps, times = [], []
    t_next = m.t
    while len(snaps) * dt_snap < t_rec:
        m.step()
        if m.t >= t_next:
            snaps.append(m.field().to(torch.float16).cpu().numpy())
            times.append(m.t)
            t_next += dt_snap
    s = m.stats()
    out.mkdir(parents=True, exist_ok=True)
    name = f"mhd-n{n}-b{b0:g}-s{seed}"
    np.save(out / f"{name}.npy", np.stack(snaps))
    u = m._r(m.uh)
    meta = dict(n=n, b0=b0, seed=seed, dt_snap=dt_snap, t=times, u_rms=float(u.pow(2).sum(0).mean().sqrt()),
                b_rms=float(np.sqrt(2 * s["Eb"])), runtime_s=time.time() - t0)
    (out / f"{name}.json").write_text(json.dumps(meta))
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in meta.items() if k != "t"})
    return out / f"{name}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--b0", type=float, nargs="+", default=[0.4, 1.0, 2.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/sim_lib")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.test:
        raise SystemExit(0 if test(a.device) else 1)
    for i, b0 in enumerate(a.b0):
        run(a.n, b0, a.seed + i, Path(a.out), device=a.device)


if __name__ == "__main__":
    main()
