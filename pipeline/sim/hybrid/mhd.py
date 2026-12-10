"""3D ideal MHD on the GPU (torch): the hybrid system's physics backbone solver. Prototype.

Equations (units with the 4 pi absorbed: magnetic pressure B^2 / 2):
    d rho / dt + div(rho v)                                  = 0
    d (rho v) / dt + div(rho v v - B B + p_t I)              = 0        p_t = p + B^2 / 2
    d E / dt + div((E + p_t) v - B (v . B))                  = 0        E = p / (gam - 1) + rho v^2 / 2 + B^2 / 2
    d B / dt + div(v B - B v) + grad psi                     = 0
    d psi / dt + ch^2 div B                                  = - psi / tau       (GLM cleaning, Dedner et al. 2002)
    d (rho s_k) / dt + div(rho s_k v)                        = sources           (passive tracers)

Scheme: finite volume, piecewise-linear reconstruction of primitive variables (MC limiter), HLL fluxes with
the exact GLM sub-system for (B_n, psi) (Dedner et al. 2002 eq. 42), SSP-RK2, unsplit. Outflow or periodic
faces. Floors on density and pressure. float32.

Layout: conserved U (NV, nz, ny, nx) without ghost cells; ghosts are added per stage.
    0 rho   1-3 rho v   4 E   5-7 B   8 psi   9.. rho s_k
Primitive W: same, with v, p, B, psi, s_k.

Tests: python -m pipeline.sim.hybrid.mhd --test   (Sod shock tube plateaus, circularly polarised Alfven wave).
"""
from __future__ import annotations

import argparse
import time

import torch

NB = 9  # base variables before tracers


def prim2cons(W, gam):
    rho, v, p, B = W[0], W[1:4], W[4], W[5:8]
    U = torch.empty_like(W)
    U[0] = rho
    U[1:4] = rho * v
    U[4] = p / (gam - 1) + 0.5 * rho * (v * v).sum(0) + 0.5 * (B * B).sum(0)
    U[5:9] = W[5:9]
    U[NB:] = rho * W[NB:]
    return U


def cons2prim(U, gam, rho_floor, p_floor):
    W = torch.empty_like(U)
    rho = U[0].clamp(min=rho_floor)
    W[0] = rho
    W[1:4] = U[1:4] / rho
    B2 = (U[5:8] ** 2).sum(0)
    W[4] = ((gam - 1) * (U[4] - 0.5 * (U[1:4] ** 2).sum(0) / rho - 0.5 * B2)).clamp(min=p_floor)
    W[5:9] = U[5:9]
    W[NB:] = U[NB:] / rho
    return W


def fast_speed(W, d, gam):
    rho = W[0]
    a2 = gam * W[4] / rho
    b2 = (W[5:8] ** 2).sum(0) / rho
    bn2 = W[5 + d] ** 2 / rho
    s = a2 + b2
    return torch.sqrt(0.5 * (s + torch.sqrt((s * s - 4 * a2 * bn2).clamp(min=0))))


def _flux(W, d, gam):
    rho, v, p, B = W[0], W[1:4], W[4], W[5:8]
    vn, Bn = v[d], B[d]
    B2 = (B * B).sum(0)
    pt = p + 0.5 * B2
    U = prim2cons(W, gam)
    F = torch.empty_like(W)
    F[0] = rho * vn
    F[1:4] = rho * v * vn - B * Bn
    F[1 + d] = F[1 + d] + pt
    F[4] = (U[4] + pt) * vn - Bn * (v * B).sum(0)
    F[5:8] = vn * B - v * Bn
    F[8] = 0
    F[NB:] = rho * W[NB:] * vn
    return F, U


def _hlld(WL, WR, d, gam):
    """HLLD flux (Miyoshi & Kusano 2005), textbook form: build U*, U** for both sides, F* = F + S (U* - U),
    F** = F* + S* (U** - U*). WL[5 + d] == WR[5 + d] (the GLM normal field). Psi and B_n fluxes are set by the caller.
    Reference implementation; the CUDA kernel uses an algebraically rearranged form of the same fan."""
    t1, t2 = (d + 1) % 3, (d + 2) % 3
    FL, UL = _flux(WL, d, gam)
    FR, UR = _flux(WR, d, gam)
    cL, cR = fast_speed(WL, d, gam), fast_speed(WR, d, gam)
    uL, uR, rL, rR = WL[1 + d], WR[1 + d], WL[0], WR[0]
    SL = torch.minimum(uL - cL, uR - cR)
    SR = torch.maximum(uL + cL, uR + cR)
    b = WL[5 + d]
    ptL = WL[4] + 0.5 * (WL[5:8] ** 2).sum(0)
    ptR = WR[4] + 0.5 * (WR[5:8] ** 2).sum(0)
    den = (SR - uR) * rR - (SL - uL) * rL
    SM = ((SR - uR) * rR * uR - (SL - uL) * rL * uL - ptR + ptL) / den
    pts = ((SR - uR) * rR * ptL - (SL - uL) * rL * ptR + rL * rR * (SR - uR) * (SL - uL) * (uR - uL)) / den

    def star(W, U, S, u, r, pt):
        rs = r * (S - u) / (S - SM)
        D = r * (S - u) * (S - SM) - b * b
        deg = D.abs() < 1e-6 * (r * (S - u) * (S - SM)).abs() + b * b * 1e-6
        Ds = torch.where(deg, torch.ones_like(D), D)
        fv = torch.where(deg, torch.zeros_like(D), b * (SM - u) / Ds)
        fB = torch.where(deg, torch.ones_like(D), (r * (S - u) ** 2 - b * b) / Ds)
        v1, v2 = W[1 + t1] - W[5 + t1] * fv, W[1 + t2] - W[5 + t2] * fv
        B1, B2 = W[5 + t1] * fB, W[5 + t2] * fB
        vB = (W[1:4] * W[5:8]).sum(0)
        vBs = SM * b + v1 * B1 + v2 * B2
        es = ((S - u) * U[4] - pt * u + pts * SM + b * (vB - vBs)) / (S - SM)
        Us = torch.empty_like(U)
        Us[0] = rs
        Us[1 + d], Us[1 + t1], Us[1 + t2] = rs * SM, rs * v1, rs * v2
        Us[4] = es
        Us[5 + d], Us[5 + t1], Us[5 + t2] = b, B1, B2
        Us[8] = U[8]
        Us[NB:] = rs * W[NB:]
        return Us, rs, v1, v2, B1, B2, es, vBs

    UsL, rsL, v1L, v2L, B1L, B2L, esL, vBsL = star(WL, UL, SL, uL, rL, ptL)
    UsR, rsR, v1R, v2R, B1R, B2R, esR, vBsR = star(WR, UR, SR, uR, rR, ptR)
    sqL, sqR = torch.sqrt(rsL), torch.sqrt(rsR)
    SsL, SsR = SM - b.abs() / sqL, SM + b.abs() / sqR
    sg = torch.where(b >= 0, torch.ones_like(b), -torch.ones_like(b))
    iv = 1 / (sqL + sqR)
    v1 = (sqL * v1L + sqR * v1R + (B1R - B1L) * sg) * iv
    v2 = (sqL * v2L + sqR * v2R + (B2R - B2L) * sg) * iv
    B1 = (sqL * B1R + sqR * B1L + sqL * sqR * (v1R - v1L) * sg) * iv
    B2 = (sqL * B2R + sqR * B2L + sqL * sqR * (v2R - v2L) * sg) * iv
    vBss = SM * b + v1 * B1 + v2 * B2
    essL = esL - sqL * (vBsL - vBss) * sg
    essR = esR + sqR * (vBsR - vBss) * sg

    def inner(Us, rs, ess):
        Uss = Us.clone()
        Uss[1 + t1], Uss[1 + t2] = rs * v1, rs * v2
        Uss[5 + t1], Uss[5 + t2] = B1, B2
        Uss[4] = ess
        return Uss

    UssL, UssR = inner(UsL, rsL, essL), inner(UsR, rsR, essR)
    FsL = FL + SL * (UsL - UL)
    FsR = FR + SR * (UsR - UR)
    FssL = FsL + SsL * (UssL - UsL)
    FssR = FsR + SsR * (UssR - UsR)
    F = torch.where(SL >= 0, FL, torch.where(SsL >= 0, FsL, torch.where(SM >= 0, FssL,
                    torch.where(SsR >= 0, FssR, torch.where(SR >= 0, FsR, FR)))))
    return F


def _mc(dl, dr):
    s = torch.sign(dl) + torch.sign(dr)
    return 0.5 * s * torch.minimum(torch.minimum((dl.abs() + dr.abs()) * 0.5, 2 * dl.abs()), 2 * dr.abs())


class MHD:
    def __init__(self, W0, dx, gam=4 / 3, cfl=0.3, bc="outflow", rho_floor=1e-6, p_floor=1e-8, glm_damp=0.8,
                 riemann="hll"):
        self.riemann = riemann
        self.gam, self.dx, self.cfl, self.bc = gam, float(dx), cfl, bc
        self.rho_floor, self.p_floor, self.glm_damp = rho_floor, p_floor, glm_damp
        self.U = prim2cons(W0, gam)
        self.t, self.steps = 0.0, 0
        self.sources = []  # callables f(sim, dt) applied after each full step

    def W(self):
        return cons2prim(self.U, self.gam, self.rho_floor, self.p_floor)

    def _pad(self, W):
        mode = "circular" if self.bc == "periodic" else "replicate"
        return torch.nn.functional.pad(W[None], (2, 2, 2, 2, 2, 2), mode=mode)[0]

    def max_speed(self, W):
        return max(float((W[1 + d].abs() + fast_speed(W, d, self.gam)).max()) for d in range(3))

    def rhs(self, U, ch):
        W = cons2prim(U, self.gam, self.rho_floor, self.p_floor)
        Wp = self._pad(W)
        nz, ny, nx = U.shape[1:]
        dU = torch.zeros_like(U)
        for d in range(3):
            ax = 3 - d  # tensor dim: x -> 3, y -> 2, z -> 1
            # Interior in the other two dims, cells 1 .. n+2 along this one (needs neighbours 0 .. n+3).
            idx = [slice(None), slice(2, nz + 2), slice(2, ny + 2), slice(2, nx + 2)]
            n = U.shape[ax]
            idx[ax] = slice(0, n + 4)
            Q = Wp[tuple(idx)]
            dlt = Q.narrow(ax, 1, n + 3) - Q.narrow(ax, 0, n + 3)  # differences between neighbours
            sl = _mc(dlt.narrow(ax, 0, n + 2), dlt.narrow(ax, 1, n + 2))  # slopes of cells 1 .. n+2
            C = Q.narrow(ax, 1, n + 2)
            WL = (C + 0.5 * sl).narrow(ax, 0, n + 1)  # left state at faces (i, i+1), i = 1 .. n+1
            WR = (C - 0.5 * sl).narrow(ax, 1, n + 1)
            for X in (WL, WR):
                X[0].clamp_(min=self.rho_floor)
                X[4].clamp_(min=self.p_floor)
            # GLM sub-system, exact (Dedner eq. 42): common B_n and psi at the face.
            bnL, bnR, psL, psR = WL[5 + d], WR[5 + d], WL[8], WR[8]
            bn = 0.5 * (bnL + bnR) - 0.5 * (psR - psL) / ch
            ps = 0.5 * (psL + psR) - 0.5 * ch * (bnR - bnL)
            WL[5 + d] = bn
            WR[5 + d] = bn
            if self.riemann == "hlld":
                F = _hlld(WL, WR, d, self.gam)
            else:
                FL, UL = _flux(WL, d, self.gam)
                FR, UR = _flux(WR, d, self.gam)
                cL, cR = fast_speed(WL, d, self.gam), fast_speed(WR, d, self.gam)
                sL = torch.minimum(WL[1 + d] - cL, WR[1 + d] - cR).clamp(max=0)
                sR = torch.maximum(WL[1 + d] + cL, WR[1 + d] + cR).clamp(min=0)
                F = (sR * FL - sL * FR + sL * sR * (UR - UL)) / (sR - sL).clamp(min=1e-12)
            F[5 + d] = ps
            F[8] = ch * ch * bn
            dU -= (F.narrow(ax, 1, n) - F.narrow(ax, 0, n)) / self.dx
        return dU

    def step(self, dt_max=None):
        W = self.W()
        smax = self.max_speed(W)
        ch = smax
        dt = self.cfl * self.dx / smax
        if dt_max is not None:
            dt = min(dt, dt_max)
        U0 = self.U
        U1 = U0 + dt * self.rhs(U0, ch)
        self.U = 0.5 * U0 + 0.5 * (U1 + dt * self.rhs(U1, ch))
        self.U[8] *= float(torch.exp(torch.tensor(-self.glm_damp * ch * dt / self.dx)))
        self.t += dt
        self.steps += 1
        for f in self.sources:
            f(self, dt)
        return dt

    def advance(self, t_end, max_steps=10 ** 7):
        while self.t < t_end - 1e-12 and self.steps < max_steps:
            self.step(dt_max=t_end - self.t)


# ---------------------------------------------------------------- tests
def _test_sod(dev):
    """Sod tube along x (gam 1.4, B = 0): plateau values at t = 0.2 from the exact solution."""
    nx = 400
    W = torch.zeros((NB, 4, 4, nx), device=dev)
    x = (torch.arange(nx, device=dev) + 0.5) / nx
    left = (x < 0.5).float()
    W[0] = 1.0 * left + 0.125 * (1 - left)
    W[4] = 1.0 * left + 0.1 * (1 - left)
    sim = MHD(W, 1.0 / nx, gam=1.4, cfl=0.4)
    sim.advance(0.2)
    Wf = sim.W()[:, 2, 2]
    rho, u, p = Wf[0].cpu(), Wf[1].cpu(), Wf[4].cpu()
    xs = x.cpu()
    # Exact: p* 0.30313, u* 0.92745, rho*L 0.42632 (x 0.49-0.68), rho*R 0.26557 (x 0.70-0.84).
    m1 = (xs > 0.62) & (xs < 0.66)
    m2 = (xs > 0.74) & (xs < 0.80)
    got = dict(p=float(p[m1].mean()), u=float(u[m1].mean()), rhoL=float(rho[m1].mean()), rhoR=float(rho[m2].mean()))
    want = dict(p=0.30313, u=0.92745, rhoL=0.42632, rhoR=0.26557)
    err = max(abs(got[k] / want[k] - 1) for k in want)
    print("sod", {k: round(v, 4) for k, v in got.items()}, "max rel err", round(err, 4), "PASS" if err < 0.02 else "FAIL")
    return err < 0.02


def _test_alfven(dev):
    """Circularly polarised Alfven wave along x (Toth 2000): B0 = 1, rho = 1, amplitude 0.1, one period.
    The wave is an exact nonlinear solution; after one period the field should return to its start."""
    n = 64
    W = torch.zeros((NB, 4, 4, n), device=dev)
    x = (torch.arange(n, device=dev) + 0.5) / n
    k = 2 * torch.pi
    A = 0.1
    W[0] = 1.0
    W[4] = 0.1
    W[5] = 1.0
    W[6] = A * torch.sin(k * x)
    W[7] = A * torch.cos(k * x)
    W[2] = -W[6]  # v = -B / sqrt(rho): wave travels +x at v_A = 1
    W[3] = -W[7]
    sim = MHD(W, 1.0 / n, gam=5 / 3, cfl=0.4, bc="periodic")
    B0 = W[6].clone()
    sim.advance(1.0)
    By = sim.W()[6]
    err = float((By - B0).abs().mean() / B0.abs().mean())
    amp = float(By.abs().max() / A)
    print("alfven: rel L1 error after one period", round(err, 4), "amplitude kept", round(amp, 3), "PASS" if err < 0.1 else "FAIL")
    return err < 0.1


def _bench(dev, n=128):
    W = torch.zeros((NB + 2, n, n, n), device=dev)
    W[0] = 1 + 0.1 * torch.rand(n, n, n, device=dev)
    W[4] = 1.0
    W[5] = 0.3
    sim = MHD(W, 1.0 / n)
    sim.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        sim.step()
    torch.cuda.synchronize()
    s = (time.time() - t0) / 10
    print(f"bench {n}^3 with 2 tracers: {s * 1000:.0f} ms/step, {n ** 3 / s:.2e} cell-steps/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    with torch.no_grad():
        if a.test:
            ok = _test_sod(dev) & _test_alfven(dev)
            print("ALL PASS" if ok else "SOME FAIL")
        if a.bench:
            _bench(dev, a.bench)
