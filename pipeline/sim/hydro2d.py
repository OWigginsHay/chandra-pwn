"""2D gas dynamics on the GPU: a pulsar jet running into dense gas.

Why. Our old "wall" stopped jet blobs dead and let them drift. Real flow does something else. A jet
that meets dense gas at an angle is deflected along the surface (oblique shock). Head-on, it splits
and spreads sideways into a cocoon. The shear between fast jet and slow gas is Kelvin-Helmholtz
unstable: growth rate ~ k dv sqrt(eta) / (1 + eta) for density ratio eta = rho_jet / rho_gas, so
the fastest, shortest waves roll up first into vortices that mix the two. Dense clumps hit by the
flow are crushed by a shock in t_cc = chi^(1/2) r_c / v_shock (chi = clump / gas density), then
torn apart in a few t_cc (Klein, McKee and Colella 1994). The shocked gas heats to
kT = (3/16) mu m_p v^2 and glows as thermal X-rays. That is RCW 89 next to PSR B1509-58.

What we solve. The Euler equations for an ideal gas (gamma 5/3), finite volume, MUSCL-Hancock with
an HLLC Riemann solver and a monotonised-central limiter, second order in space and time. Three
passive scalars ride with the gas:
    s     jet material share (pulsar wind particles; the synchrotron emitters)
    A     magnetic flux function of a weak in-plane field, B = (dA/dy, -dA/dx). In 2D, A is carried
          unchanged by each fluid element (ideal induction), so shear and vortices stretch the
          field exactly as flux freezing says. The field is weak and does not push back.
    c     cloud material share (dense ejecta)
X-ray output per cell:
    synchrotron  s rho |B|^Gamma, power-law spectrum (photon index Gamma)
    thermal      (1 - s) rho^2 T^(1/2), bremsstrahlung at the local temperature T

Known-answer test (python -m pipeline.sim.hydro2d --test): Sod shock tube against the exact
Riemann solution. Density error (L1) must be below 1% at 400 cells.

Run a scene and write a movie:
    python -m pipeline.sim.hydro2d --scene oblique --out data/ml/journey/jet-cloud-oblique
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

GAM = 5.0 / 3.0
NS = 3  # passive scalars: s, A, c


# ---------------------------------------------------------------- state conversions
def prim2cons(W):
    rho, u, v, p = W[0], W[1], W[2], W[3]
    E = p / (GAM - 1) + 0.5 * rho * (u * u + v * v)
    return torch.cat([torch.stack([rho, rho * u, rho * v, E]), rho[None] * W[4:]], 0)


def cons2prim(U, rfloor=1e-6, pfloor=1e-8):
    rho = U[0].clamp(min=rfloor)
    u, v = U[1] / rho, U[2] / rho
    p = ((GAM - 1) * (U[3] - 0.5 * rho * (u * u + v * v))).clamp(min=pfloor)
    return torch.cat([torch.stack([rho, u, v, p]), U[4:] / rho[None]], 0)


def flux_x(W):
    rho, u, v, p = W[0], W[1], W[2], W[3]
    E = p / (GAM - 1) + 0.5 * rho * (u * u + v * v)
    return torch.cat([torch.stack([rho * u, rho * u * u + p, rho * u * v, (E + p) * u]), (rho * u)[None] * W[4:]], 0)


def hllc_x(WL, WR):
    """HLLC flux across x faces (Toro 2009, ch. 10). W: (4+NS, ...)."""
    rL, uL, vL, pL = WL[0], WL[1], WL[2], WL[3]
    rR, uR, vR, pR = WR[0], WR[1], WR[2], WR[3]
    cL, cR = torch.sqrt(GAM * pL / rL), torch.sqrt(GAM * pR / rR)
    SL = torch.minimum(uL - cL, uR - cR)
    SR = torch.maximum(uL + cL, uR + cR)
    SM = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))
    FL, FR = flux_x(WL), flux_x(WR)
    UL, UR = prim2cons(WL), prim2cons(WR)

    def star(W, U, S, r, u):
        f = r * (S - u) / (S - SM)
        E = U[3]
        Us = torch.cat([torch.stack([f, f * SM, f * W[2],
                                     f * (E / r + (SM - u) * (SM + W[3] / (r * (S - u)))) ]), f[None] * W[4:]], 0)
        return Us

    ULs, URs = star(WL, UL, SL, rL, uL), star(WR, UR, SR, rR, uR)
    F = torch.where(SL >= 0, FL,
        torch.where(SM >= 0, FL + SL * (ULs - UL),
        torch.where(SR > 0, FR + SR * (URs - UR), FR)))
    return F


def mc_slope(a, dim):
    """Monotonised-central limited slope along dim, with one ghost cell each side already present."""
    dl = a - torch.roll(a, 1, dim)
    dr = torch.roll(a, -1, dim) - a
    s = torch.sign(dl) + torch.sign(dr)
    return 0.5 * s * torch.minimum(torch.minimum(dl.abs(), dr.abs()) * 2, 0.5 * (dl + dr).abs())


class Sim:
    """Uniform grid ny x nx, cell size 1. Boundaries: outflow on all sides, plus an inflow patch on the
    left edge (the jet nozzle) set by `inlet(t)` returning primitive states for the left column."""

    def __init__(self, W0: torch.Tensor, inlet=None, cfl=0.4):
        self.U = prim2cons(W0)
        self.inlet = inlet
        self.cfl, self.t = cfl, 0.0

    def _pad(self, W):
        W = torch.cat([W[:, :, :1].repeat(1, 1, 2), W, W[:, :, -1:].repeat(1, 1, 2)], 2)
        W = torch.cat([W[:, :1].repeat(1, 2, 1), W, W[:, -1:].repeat(1, 2, 1)], 1)
        if self.inlet is not None:
            Win, m = self.inlet(self.t)  # (4+NS, ny), mask (ny,)
            mm = torch.nn.functional.pad(m, (2, 2))
            Wi = torch.nn.functional.pad(Win, (2, 2), mode="replicate")
            for k in range(2):
                W[:, :, k] = torch.where(mm[None], Wi, W[:, :, k])
        return W

    def step(self):
        W = cons2prim(self.U)
        c = torch.sqrt(GAM * W[3] / W[0])
        smax = float(torch.maximum(W[1].abs() + c, W[2].abs() + c).max())
        dt = self.cfl / smax
        Wp = self._pad(W)
        sx, sy = mc_slope(Wp, 2), mc_slope(Wp, 1)
        # Hancock predictor: half step of the primitive equations.
        r, u, v, p = Wp[0], Wp[1], Wp[2], Wp[3]
        dW = torch.zeros_like(Wp)
        dW[0] = u * sx[0] + r * sx[1] + v * sy[0] + r * sy[2]
        dW[1] = u * sx[1] + sx[3] / r + v * sy[1]
        dW[2] = u * sx[2] + v * sy[2] + sy[3] / r
        dW[3] = u * sx[3] + GAM * p * sx[1] + v * sy[3] + GAM * p * sy[2]
        dW[4:] = u * sx[4:] + v * sy[4:]
        Wh = Wp - 0.5 * dt * dW
        Wh[0] = Wh[0].clamp(min=1e-6)
        Wh[3] = Wh[3].clamp(min=1e-8)
        # Faces in x: between cells i and i+1 of the padded array.
        WLx = (Wh + 0.5 * sx)[:, 2:-2, 1:-2]
        WRx = (Wh - 0.5 * sx)[:, 2:-2, 2:-1]
        WLx[0].clamp_(min=1e-6); WRx[0].clamp_(min=1e-6); WLx[3].clamp_(min=1e-8); WRx[3].clamp_(min=1e-8)
        Fx = hllc_x(WLx, WRx)
        # Faces in y: swap velocity components and reuse the x solver.
        sw = [0, 2, 1, 3] + list(range(4, 4 + NS))
        WLy = (Wh + 0.5 * sy)[:, 1:-2, 2:-2][sw]
        WRy = (Wh - 0.5 * sy)[:, 2:-1, 2:-2][sw]
        WLy[0].clamp_(min=1e-6); WRy[0].clamp_(min=1e-6); WLy[3].clamp_(min=1e-8); WRy[3].clamp_(min=1e-8)
        Fy = hllc_x(WLy, WRy)[sw]
        self.U = self.U - dt * (Fx[:, :, 1:] - Fx[:, :, :-1]) - dt * (Fy[:, 1:] - Fy[:, :-1])
        self.t += dt
        return dt

    def prim(self):
        return cons2prim(self.U)


# ---------------------------------------------------------------- Sod test
def sod_exact(x, t, x0=0.5):
    """Exact solution of Sod's problem (rho, u, p) = (1, 0, 1) | (0.125, 0, 0.1), gamma 5/3."""
    from scipy.optimize import brentq
    rL, pL, rR, pR = 1.0, 1.0, 0.125, 0.1
    cL, cR = np.sqrt(GAM * pL / rL), np.sqrt(GAM * pR / rR)

    def f(ps, r, p, c):
        if ps > p:
            A, B = 2 / ((GAM + 1) * r), (GAM - 1) / (GAM + 1) * p
            return (ps - p) * np.sqrt(A / (ps + B))
        return 2 * c / (GAM - 1) * ((ps / p) ** ((GAM - 1) / (2 * GAM)) - 1)

    ps = brentq(lambda q: f(q, rL, pL, cL) + f(q, rR, pR, cR), 1e-6, 10)
    us = 0.5 * (f(ps, rR, pR, cR) - f(ps, rL, pL, cL))
    rsL = rL * (ps / pL) ** (1 / GAM)
    rsR = rR * ((ps / pR + (GAM - 1) / (GAM + 1)) / ((GAM - 1) / (GAM + 1) * ps / pR + 1))
    SR = us + 0  # shock speed below
    SR = (rsR * us) / (rsR - rR)
    cs = cL * (ps / pL) ** ((GAM - 1) / (2 * GAM))
    out = np.empty_like(x)
    xi = (x - x0) / t
    for i, s in enumerate(xi):
        if s < -cL:
            out[i] = rL
        elif s < us - cs:
            uu = 2 / (GAM + 1) * (cL + (GAM - 1) / 2 * 0 + s)
            out[i] = rL * (2 / (GAM + 1) + (GAM - 1) / ((GAM + 1) * cL) * (0 - s)) ** (2 / (GAM - 1))
        elif s < us:
            out[i] = rsL
        elif s < SR:
            out[i] = rsR
        else:
            out[i] = rR
    return out


def test(device):
    n = 400
    W = torch.zeros((4 + NS, 4, n), device=device)
    x = (torch.arange(n, device=device) + 0.5) / n
    W[0] = torch.where(x < 0.5, 1.0, 0.125)
    W[3] = torch.where(x < 0.5, 1.0, 0.1)
    s = Sim(W)
    # Cell size is 1, so time is in cell-crossing units; t_phys = t / n for a unit domain.
    while s.t < 0.15 * n:
        s.step()
    rho = s.prim()[0, 2].cpu().numpy()
    ex = sod_exact(x.cpu().numpy(), s.t / n)
    err = np.abs(rho - ex).mean()
    ok = err < 0.01
    print(f"Sod shock tube (gamma 5/3, 400 cells): L1 density error {err:.4f} ({'pass' if ok else 'FAIL'})")
    return ok


# ---------------------------------------------------------------- jet scenes
def grf(rng, ny, nx, slope=11 / 3, kmin=3.0):
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.rfftfreq(nx) * nx
    kk = np.hypot(ky[:, None], kx[None] * ny / nx)
    amp = np.where(kk >= kmin, np.maximum(kk, 1e-9) ** (-(slope + 1) / 2), 0)  # 2D: P(k) k dk ~ k^-slope
    f = np.fft.irfft2((rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)) * amp, s=(ny, nx))
    return (f - f.mean()) / f.std()


SCENES = {
    # name: cloud face angle (deg from head-on), cloud distance (share of nx), density contrast chi
    "headon": dict(angle=0.0, dist=0.55, chi=30.0),
    "oblique": dict(angle=40.0, dist=0.5, chi=30.0),
    "graze": dict(angle=65.0, dist=0.45, chi=30.0),
    "clumps": dict(angle=None, dist=0.5, chi=60.0),
}


def build_scene(name, nx=1024, ny=512, seed=0, device="cuda", eta=0.05, mach=5.0, r_jet=11.0,
                sway_deg=3.0, flick=0.05):
    """Light, supersonic jet entering from the left into turbulent gas, with dense gas ahead.

    eta = rho_jet / rho_gas; pressure-matched nozzle. Ambient sound speed 1. The jet sways a few
    degrees (OU noise, like the precession and kink seen in Vela's jet) and its speed flickers 5%."""
    rng = np.random.default_rng(seed)
    sc = SCENES[name]
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    rho = np.exp(0.25 * grf(rng, ny, nx))  # ambient density fluctuations, 25% lognormal
    p = np.full((ny, nx), 1.0 / GAM)  # sound speed 1
    c = np.zeros((ny, nx))
    x0 = sc["dist"] * nx
    if sc["angle"] is not None:
        a = np.radians(sc["angle"])
        nvec = (np.cos(a), np.sin(a))
        d = (xx - x0) * nvec[0] + (yy - ny / 2) * nvec[1] + 12 * grf(rng, ny, nx, slope=3.0, kmin=4.0)
        cloud = 1 / (1 + np.exp(-d / 3.0))
    else:
        cloud = np.zeros((ny, nx))
        for _ in range(int(rng.integers(12, 20))):
            cx, cy, rc = rng.uniform(x0, 0.9 * nx), rng.normal(ny / 2, ny / 5), rng.uniform(10, 30)
            cloud = np.maximum(cloud, 1 / (1 + np.exp((np.hypot(xx - cx, yy - cy) * np.exp(0.3 * grf(rng, ny, nx, 3, 6)) - rc) / 2.0)))
    rho = rho * (1 + (sc["chi"] * np.exp(0.4 * grf(rng, ny, nx, 3.0, 5.0)) - 1) * cloud)
    c = cloud
    # Weak ambient field: uniform plus tangled, as a flux function A (B = dA/dy, -dA/dx).
    A = 0.3 * yy / ny + 0.02 * grf(rng, ny, nx, slope=11 / 3, kmin=4.0)
    W = np.stack([rho, np.zeros_like(rho), np.zeros_like(rho), p, np.zeros_like(rho), A, c]).astype(np.float32)
    W = torch.tensor(W, device=device)
    yc = torch.arange(ny, device=device, dtype=torch.float32)
    rho_j, c_j = eta, 1.0 / np.sqrt(eta)
    v_j = mach * c_j
    ou = dict(th=0.0, dv=0.0, last=0.0)
    T_sway = 0.3 * nx / v_j  # sway correlation time ~ a third of the jet's crossing time

    def inlet(t):
        dtt = max(t - ou["last"], 0.0)
        ou["last"] = t
        f = np.exp(-dtt / T_sway)
        ou["th"] = ou["th"] * f + np.sqrt(1 - f * f) * np.radians(sway_deg) * rng.normal()
        ou["dv"] = ou["dv"] * f + np.sqrt(1 - f * f) * flick * rng.normal()
        m = (yc - ny / 2).abs() < r_jet
        Win = torch.zeros((4 + NS, ny), device=device)
        Win[0] = rho_j
        Win[1] = v_j * (1 + ou["dv"]) * np.cos(ou["th"])
        Win[2] = v_j * (1 + ou["dv"]) * np.sin(ou["th"])
        Win[3] = 1.0 / GAM
        Win[4] = 1.0
        # Field along the jet inside the nozzle, reversing across the axis (a helical field cut through
        # its axis). A = ambient + B_j r/pi (-cos(pi y'/r) - 1) is continuous at both nozzle edges.
        yr = (yc - ny / 2) / r_jet
        Win[5] = 0.3 * yc / ny + 0.05 * r_jet / np.pi * (-torch.cos(np.pi * yr) - 1)
        Win[6] = 0.0
        return Win, m

    meta = dict(scene=name, nx=nx, ny=ny, seed=seed, eta=eta, mach=mach, r_jet=r_jet, v_jet=v_j, **sc)
    return Sim(W, inlet), meta


def emission(W, gamma_ph=1.7):
    """Synchrotron and thermal emissivity maps and the gas temperature, all (ny, nx) numpy."""
    rho, p, s, A = W[0], W[3], W[4].clamp(0, 1), W[5]
    T = p / rho
    By = -(torch.roll(A, -1, 1) - torch.roll(A, 1, 1)) / 2
    Bx = (torch.roll(A, -1, 0) - torch.roll(A, 1, 0)) / 2
    # Emitting particles: energy density ~ pressure of jet material, N ~ s p. Field: the ordered field
    # carried by A plus a tangled part in equipartition-like balance with the pressure, B_t^2 = eps p
    # (eps = 0.01). j ~ N B^Gamma: jet body, cocoon and shocked edges all glow, sheets brightest.
    B2 = Bx * Bx + By * By + 0.01 * p
    sync = s * p * B2 ** (gamma_ph / 2)
    # Thermal X-rays only from gas hot enough to emit them (shocked by the jet); ambient T = 0.6.
    hot = torch.clamp((T - 1.0) / 1.0, 0, 1)
    therm = (1 - s) * rho ** 2 * torch.sqrt(T) * hot
    return sync.cpu().numpy(), therm.cpu().numpy(), T.cpu().numpy(), rho.cpu().numpy()


def rgb_frame(sync, therm, T, s_norm, t_norm, kT_scale=0.4):
    """Chandra-like colours: synchrotron power law is blue-white, thermal gas red to yellow by temperature.
    Bands R 0.5-1.2, G 1.2-2, B 2-8 keV. Each component's band shares are computed from its spectrum."""
    def pl(g):
        e = [(0.5, 1.2), (1.2, 2.0), (2.0, 8.0)]
        return np.array([(b ** (1 - g) - a ** (1 - g)) / (1 - g) for a, b in e])

    # Observed band shares of a Gamma 1.7 power law after Chandra's response and nH ~ 1e22: roughly
    # flat across the three bands, so synchrotron looks white-blue (Crab, B1509 jets).
    shp = np.array([0.8, 0.95, 1.0])
    kT = np.clip(T * kT_scale, 0.1, 5.0)  # sim temperature to keV
    E = np.array([0.8, 1.6, 4.0])
    th = np.exp(-E[:, None, None] / kT[None]) * np.array([0.7, 0.4, 1.8])[:, None, None]  # band width weights
    th = th / th.max(0, keepdims=True)
    img = shp[:, None, None] * (sync / s_norm)[None] + th * (therm / t_norm)[None]
    img = np.arcsinh(6 * img) / np.arcsinh(6)
    return (np.clip(img.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)


def run_scene(name, out: Path, frames=90, seed=0, device="cuda", nx=1024, ny=512):
    from PIL import Image
    sim, meta = build_scene(name, nx=nx, ny=ny, seed=seed, device=device)
    t_end = 1.6 * nx / (meta["v_jet"] / (1 + 1 / np.sqrt(meta["eta"])))  # ~1.6 head crossing times
    out.parent.mkdir(parents=True, exist_ok=True)
    snaps, imgs, times = [], [], []
    s_norm = t_norm = None
    for f in range(1, frames + 1):
        while sim.t < t_end * f / frames:
            sim.step()
        sync, therm, T, rho = emission(sim.prim())
        if s_norm is None or f == frames // 3:
            s_norm = np.percentile(sync[sync > sync.max() * 1e-4], 99.0) if (sync > 0).any() else 1
            t_norm = np.percentile(therm[therm > 0], 99.7) if (therm > 0).any() else 1
        snaps.append(np.stack([sync, therm, T]).astype(np.float16))
        times.append(sim.t)
        dens = np.log10(rho)
        dens = ((dens - dens.min()) / (np.ptp(dens) + 1e-9) * 255).astype(np.uint8)
        top = rgb_frame(sync, therm, T, s_norm, t_norm)
        bot = np.repeat(dens[..., None], 3, 2)
        imgs.append(Image.fromarray(np.concatenate([top, bot], 0)).resize((nx // 2, ny)))
        print(f"{name}: frame {f}/{frames}, t {sim.t:.1f}", flush=True) if f % 15 == 0 else None
    np.save(str(out) + ".npy", np.stack(snaps))
    meta.update(t=times)
    Path(str(out) + ".json").write_text(json.dumps(meta))
    imgs[0].save(str(out) + ".gif", save_all=True, append_images=imgs[1:], duration=70, loop=0)
    ff = shutil.which("ffmpeg")
    if ff:
        w, h = imgs[0].size
        pr = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                               "-r", "15", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", str(out) + ".mp4"], stdin=subprocess.PIPE)
        for im in imgs:
            pr.stdin.write(im.convert("RGB").tobytes())
        pr.stdin.close()
        pr.wait()
    imgs[-1].save(str(out) + "-last.png")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--scene", nargs="+", default=["oblique"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--out", default="data/ml/journey")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.test:
        raise SystemExit(0 if test(a.device) else 1)
    for sc in a.scene:
        run_scene(sc, Path(a.out) / f"jet-{sc}-s{a.seed}", frames=a.frames, seed=a.seed, device=a.device, nx=a.nx, ny=a.ny)


if __name__ == "__main__":
    main()
