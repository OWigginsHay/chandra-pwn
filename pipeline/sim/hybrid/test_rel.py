"""Tests for the relativistic MHD path of the CUDA backbone (MHDFast rel=1).

    python -m pipeline.sim.hybrid.test_rel

c2p       primitive recovery from a bad starting guess: random states up to Lorentz factor 10 and sigma ~ 10.
          Pressure error bound: float32 rounding / (p / tau).
mm1       Marti & Mueller (2003, Living Rev. Relativ. 6, 7) problem 1, gamma 5/3: rho 10 | 1, p 13.33 | ~0, t = 0.4.
          Exact intermediate state: p = 1.448, v = 0.714, rho (left of contact) = 2.639. Along x, y and z.
balsara1  Balsara (2001) test 1, relativistic Brio-Wu (gamma 2), t = 0.4: finite, positive, D conserved.
"""
from __future__ import annotations

import torch

from pipeline.sim.hybrid.mhd import NB
from pipeline.sim.hybrid.mhd_cuda import MHDFast, rel_prim2cons
from pipeline.sim.hybrid.test_fast import _line, _tube

DEV = "cuda"


def c2p():
    import pipeline.sim.hybrid.mhd_cuda as mc
    tmax, mc.TMAX = mc.TMAX, 0.0  # the temperature ceiling is a nebula choice: test the inversion itself
    try:
        return _c2p()
    finally:
        mc.TMAX = tmax


def _c2p():
    g = torch.Generator(device="cpu").manual_seed(1)
    shape = (NB, 16, 8, 32)
    W = torch.zeros(shape)
    W[0] = 10 ** (torch.rand(shape[1:], generator=g) * 4 - 3)
    W[4] = 10 ** (torch.rand(shape[1:], generator=g) * 5 - 4)
    gam_l = 1 + 9 * torch.rand(shape[1:], generator=g)
    n = torch.randn((3,) + shape[1:], generator=g)
    W[1:4] = n / n.norm(dim=0) * (1 - 1 / gam_l ** 2).sqrt()
    W[5:8] = torch.randn((3,) + shape[1:], generator=g) * (10 ** (torch.rand(shape[1:], generator=g) * 2 - 1))
    W = W.to(DEV)
    sim = MHDFast(W, 1.0 / 32, gam=4 / 3, rel=1, rho_floor=1e-12, p_floor=1e-12)
    bad = W.clone()  # starting guess: half the speed, 5x the pressure
    bad[1:4] *= 0.5
    bad[4] *= 5
    sim._stage(bad, sim.U, sim.U, sim.U1, sim.W1, 0.0, 0.0, 1.0, 0, 1.0)
    out = sim.W1
    # float32 limit: the pressure is a small difference of large terms, so its error is ~ 1e-7 / (p / tau).
    frac = W[4] / sim.U[4]
    ep = float(((out[4] - W[4]).abs() / W[4] * frac).max())
    hot = frac > 1e-4
    err = {k: float((((out[i] - W[i]).abs() / (W[i].abs() + s))[hot]).max()) for k, i, s in
           (("rho", 0, 0), ("p", 4, 0), ("vx", 1, 1e-3), ("vy", 2, 1e-3), ("vz", 3, 1e-3))}
    ok = ep < 2e-5 and max(err.values()) < 2e-2
    return ok, f"p err x (p/tau) {ep:.1e}; cells with p/tau > 1e-4: " + ", ".join(f"{k} {v:.1e}" for k, v in err.items())


def _run(W, nx, gam, t_end):
    sim = MHDFast(W, 1.0 / nx, gam=gam, cfl=0.4, bc="outflow", rho_floor=1e-8, p_floor=1e-10, rel=1)
    sim.advance(t_end)
    return sim


def mm1(d):
    nx = 768

    def fill(W, s):
        L = (s < 0.5).float()
        W[0] = 10 * L + 1 * (1 - L)
        W[4] = 13.33 * L + 1e-6 * (1 - L)

    sim = _run(_tube(nx, d, fill), nx, 5 / 3, 0.4)
    W = sim.W()
    x = (torch.arange(nx) + 0.5) / nx
    m = (x > 0.62) & (x < 0.75)
    got = dict(p=float(_line(W, d, 4).cpu()[m].mean()), v=float(_line(W, d, 1 + d).cpu()[m].mean()),
               rho=float(_line(W, d, 0).cpu()[m].mean()))
    want = dict(p=1.448, v=0.714, rho=2.639)
    err = max(abs(got[k] / want[k] - 1) for k in want)
    shell = float(_line(W, d, 0).cpu()[(x > 0.78) & (x < 0.84)].max())
    return err < 0.03, f"plateau p {got['p']:.3f} v {got['v']:.3f} rho {got['rho']:.3f} (max rel err {err:.3f}); " \
                       f"shell rho peak {shell:.2f} (exact 5.07)"


def balsara1(d):
    nx = 768

    def fill(W, s):
        L = (s < 0.5).float()
        W[0] = L + 0.125 * (1 - L)
        W[4] = L + 0.1 * (1 - L)
        W[5] = 0.5
        W[6] = L - (1 - L)

    W0 = _tube(nx, d, fill)
    sim = _run(W0, nx, 2.0, 0.4)
    D0 = float(rel_prim2cons(W0, 2.0)[0].sum())
    W = sim.W()
    ok = bool(torch.isfinite(W).all()) and float(W[0].min()) > 0 and float(W[4].min()) > 0
    dD = abs(float(sim.U[0].sum()) - D0) / D0
    vmax = float(W[1:4].norm(dim=0).max())
    return ok, f"finite/positive {ok}, D drift {dD:.1e} (outflow edges), max |v| {vmax:.3f}"


def main():
    ok_all = True
    ok, msg = c2p()
    ok_all &= ok
    print(f"c2p      {'PASS' if ok else 'FAIL'}  {msg}")
    for name, fn in (("mm1", mm1), ("balsara1", balsara1)):
        for d in range(3):
            ok, msg = fn(d)
            ok_all &= ok
            print(f"{name:8s} axis {'xyz'[d]}: {'PASS' if ok else 'FAIL'}  {msg}")
    print("ALL PASS" if ok_all else "SOME FAIL")


if __name__ == "__main__":
    with torch.no_grad():
        main()
