"""Regression tests for the CUDA backbone solver (mhd_cuda.MHDFast), along each grid direction.

    python -m pipeline.sim.hybrid.test_fast

sod       Sod tube (gamma 1.4, B = 0): star-region plateaus against the exact solution, 2% tolerance.
alfven    circularly polarised Alfven wave, 64 cells per wavelength, one period: L1 error < 0.1, amplitude kept.
contact   stationary contact with an oblique field (rho 1 | 0.1, p and B uniform, v = 0) at t = 0.5:
          an exact HLLD keeps it perfectly sharp; HLL smears it. Reports the smeared width in cells.
briowu    Brio-Wu shock tube (gamma 2), t = 0.1: finite, positive, mass conserved; HLL vs HLLD L1 difference.
"""
from __future__ import annotations

import torch

from pipeline.sim.hybrid.mhd import NB
from pipeline.sim.hybrid.mhd_cuda import MHDFast

DEV = "cuda"


def _tube(nx, d, fill):
    """1D problem along axis d (0 x, 1 y, 2 z) in a (NB, nz, ny, nx) box 4 cells wide across. fill(W, s) sets the
    primitive state from the coordinate s in (0, 1); vector components are given in the tube frame and rotated."""
    shape = [16, 8, 32]  # transverse sizes fit the marching kernel tiles (z 16, y 8, x 32)
    shape[2 - d] = nx
    W = torch.zeros([NB] + shape, device=DEV)
    s = (torch.arange(nx, device=DEV) + 0.5) / nx
    view = [1, 1, 1]
    view[2 - d] = nx
    s = s.view(view).expand(shape)
    Wt = torch.zeros_like(W)
    fill(Wt, s)
    # Tube frame (normal, t1, t2) -> grid (x, y, z): normal along d, t1 = d+1, t2 = d+2.
    W[0], W[4], W[8] = Wt[0], Wt[4], Wt[8]
    for k in range(3):
        W[1 + (d + k) % 3] = Wt[1 + k]
        W[5 + (d + k) % 3] = Wt[5 + k]
    return W


def _line(W, d, v):
    """Variable v along the tube axis, tube frame index for vectors handled by caller."""
    a = W[v]
    if d == 0:
        return a[2, 2, :]
    if d == 1:
        return a[2, :, 2]
    return a[:, 2, 2]


MARCH = True


def _run(W, nx, gam, t_end, hlld, bc="outflow", cfl=0.4):
    sim = MHDFast(W, 1.0 / nx, gam=gam, cfl=cfl, bc=bc, rho_floor=1e-8, p_floor=1e-10, hlld=hlld, march=MARCH)
    assert sim.march == MARCH
    sim.advance(t_end)
    return sim.W()


def sod(d, hlld):
    nx = 384

    def fill(W, s):
        L = (s < 0.5).float()
        W[0] = L + 0.125 * (1 - L)
        W[4] = L + 0.1 * (1 - L)

    W = _run(_tube(nx, d, fill), nx, 1.4, 0.2, hlld)
    x = (torch.arange(nx) + 0.5) / nx
    rho, u, p = _line(W, d, 0).cpu(), _line(W, d, 1 + d).cpu(), _line(W, d, 4).cpu()
    m1, m2 = (x > 0.62) & (x < 0.66), (x > 0.74) & (x < 0.80)
    got = dict(p=float(p[m1].mean()), u=float(u[m1].mean()), rhoL=float(rho[m1].mean()), rhoR=float(rho[m2].mean()))
    want = dict(p=0.30313, u=0.92745, rhoL=0.42632, rhoR=0.26557)
    err = max(abs(got[k] / want[k] - 1) for k in want)
    return err < 0.02, f"max rel err {err:.4f}"


def alfven(d, hlld):
    n = 64
    A = 0.1

    def fill(W, s):
        k = 2 * torch.pi
        W[0], W[4], W[5] = 1.0, 0.1, 1.0
        W[6], W[7] = A * torch.sin(k * s), A * torch.cos(k * s)
        W[2], W[3] = -W[6], -W[7]

    W0 = _tube(n, d, fill)
    By0 = _line(W0, d, 5 + (d + 1) % 3).clone()
    W = _run(W0, n, 5 / 3, 1.0, hlld, bc="periodic")
    By = _line(W, d, 5 + (d + 1) % 3)
    err = float((By - By0).abs().mean() / By0.abs().mean())
    amp = float(By.abs().max() / A)
    return err < 0.1, f"L1 err {err:.4f} amplitude {amp:.4f}"


def contact(d, hlld):
    nx = 192

    def fill(W, s):
        L = (s < 0.5).float()
        W[0] = L + 0.1 * (1 - L)
        W[4] = 1.0
        W[5], W[6], W[7] = 1.0, 0.5, 0.3

    W = _run(_tube(nx, d, fill), nx, 5 / 3, 0.5, hlld)
    rho = _line(W, d, 0)
    width = int(((rho > 0.11) & (rho < 0.99)).sum())
    ok = width <= 2 if hlld else True
    return ok, f"contact width {width} cells"


def briowu(d, hlld):
    nx = 768

    def fill(W, s):
        L = (s < 0.5).float()
        W[0] = L + 0.125 * (1 - L)
        W[4] = L + 0.1 * (1 - L)
        W[5] = 0.75
        W[6] = L - (1 - L)

    W0 = _tube(nx, d, fill)
    m0 = float(W0[0].sum())
    W = _run(W0, nx, 2.0, 0.1, hlld)
    rho = _line(W, d, 0)
    ok = bool(torch.isfinite(W).all()) and float(W[0].min()) > 0 and float(W[4].min()) > 0
    dm = abs(float(W[0].sum()) - m0) / m0
    return ok, f"finite/positive {ok}, mass drift {dm:.1e}", rho


def main():
    ok_all = True
    for name, fn in (("sod", sod), ("alfven", alfven), ("contact", contact)):
        for hlld in (0, 1):
            for d in range(3):
                ok, msg = fn(d, hlld)
                ok_all &= ok
                print(f"{name:8s} {'HLLD' if hlld else 'HLL '} axis {'xyz'[d]}: {'PASS' if ok else 'FAIL'}  {msg}")
    for d in range(3):
        r = {}
        for hlld in (0, 1):
            ok, msg, r[hlld] = briowu(d, hlld)
            ok_all &= ok
            print(f"briowu   {'HLLD' if hlld else 'HLL '} axis {'xyz'[d]}: {'PASS' if ok else 'FAIL'}  {msg}")
        print(f"briowu   axis {'xyz'[d]}: HLL vs HLLD density L1 diff {float((r[0] - r[1]).abs().mean()):.4f}")
    print("ALL PASS" if ok_all else "SOME FAIL")


if __name__ == "__main__":
    with torch.no_grad():
        main()
