"""Pulsar wind nebula inside its supernova remnant, in physical units, across scales (2026-12-09).

Physics (inputs; what the flow does with them is the result):
  - Ejecta: mass M_ej, energy E_sn, freely expanding (v = r / t about the explosion centre), core-envelope density
    rho = A / t^3 for v < v_t and A / t^3 (v / v_t)^-n outside (n = 9, flat core): Chevalier 1982, Truelove & McKee
    1999 (TM99). A and v_t from M_ej and E_sn by integrating mass and kinetic energy. Ejecta cut at v_max (the
    envelope beyond holds a negligible share of mass); outside sits the ambient medium (ISM), so the flow makes the
    forward shock, the reverse shock and the shocked shell itself.
  - ISM: hydrogen number density n_ism (mass 1.4 m_p per H), temperature 1e4 K, uniform field B_ism.
  - Pulsar kick v_kick: the pulsar sits at the grid centre and the explosion centre moves away from it. In the pulsar
    frame the free ejecta still move at x / t (Galilean shift); the ISM streams past at -v_kick.
  - Spin-down: wind power L(t) = L0 / (1 + t / tau0)^2 (braking index 3), applied to the wind every coarse step with
    sigma and the wind Lorentz factor kept.
  - Starting PWN at t0: a hot bubble of the van der Swaluw et al. 2001 radius R = 0.84 (L0 t / E)^(1/5) V0 t,
    holding half of L0 t0 as internal energy, inside a thin shell of the ejecta it swept up.
Units: c = 1, time unit 2 yr, length unit 2 light-years (0.613 pc). The pressure unit follows from matching the
code wind power (from the wind template, sigma 1, Lorentz factor 5) to L0 in erg/s.
Grid: levels from the whole remnant down to the termination shock (see LEVELS); levels are added for the end
stretch (2x, then 8x) as in wide.py.

Usage: python -m pipeline.sim.hybrid.snr NAME [--t-end-yr 1000] [--n-ism 1] [--kick-kms 400] ...
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time

import numpy as np
import torch

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid.generate import crab_card
from pipeline.sim.hybrid.mhd import NB
from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons
from pipeline.sim.hybrid.nest import Nest
from pipeline.sim.hybrid.windpert import WindPert

C_CGS, MP, KB, MSUN, YR = 2.998e10, 1.6726e-24, 1.3807e-16, 1.989e33, 3.156e7
T_U = 2 * YR  # code time unit (s)
L_U = C_CGS * T_U  # code length unit (cm), 0.613 pc
PC = 3.086e18
SYN_CAL = 118.0  # synchrotron brightness calibration to the Crab (render.py _phys_setup; measured on crab1k)

# (half-width in code units, cells per side, wind sphere radius): dx halves level to level (two-way nesting).
# 128-cell outer levels (cheap) down to 224-cell levels that hold the nebula; the wind lives on the finest level.
LEVELS = [(128 / 7, 128, 0.0), (64 / 7, 128, 0.0), (32 / 7, 128, 0.0), (4.0, 224, 0.0), (2.0, 224, 0.0),
          (1.0, 224, 1 / 12)]
FINE = [(0.5, 224, 1 / 12), (0.25, 224, 1 / 12), (0.19642857, 352, 0.05)]  # 2x and 8x of the old Crab grid


class Units:
    def __init__(self, L0, flow):
        self.L0 = L0
        self.L_code = wind_power(flow)
        self.P = L0 / (self.L_code * L_U ** 2 * C_CGS)  # erg / cm^3 per code pressure unit
        self.rho = self.P / C_CGS ** 2  # g / cm^3 per code density unit
        self.B = math.sqrt(8 * math.pi * self.P / 2)  # gauss per code field unit (p_B = B^2 / 2 in code units)

    def info(self):
        return dict(P_cgs=self.P, rho_cgs=self.rho, B_gauss=self.B, L_code=self.L_code, L0=self.L0, syn_cal=SYN_CAL,
                    T_yr=T_U / YR, L_pc=L_U / PC)


def wind_power(flow):
    """Energy flux of the code wind (rest mass excluded) through a sphere, code units, from the setup template."""
    n, h = 96, 0.4
    _, Ww, _, info = bb.setup(n=n, half=h, r_inj_cells=4.0, breg=1, **{k: v for k, v in flow.items() if k != "breg"})
    W = Ww.double()
    dx = 2 * h / n
    c = (torch.arange(n, device=W.device, dtype=torch.float64) + 0.5) * dx - h
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    r = torch.sqrt(x * x + y * y + z * z)
    rho, v, p, B = W[0], W[1:4], W[4], W[5:8]
    v2 = (v * v).sum(0)
    g2 = 1 / (1 - v2)
    hh = 1 + 4 * p / rho
    vr = (v[0] * x + v[1] * y + v[2] * z) / r
    S = (rho * hh * g2 - rho * g2.sqrt()) * vr + (B * B).sum(0) * vr - (v * B).sum(0) * (B[0] * x + B[1] * y + B[2] * z) / r
    sh = (r > 0.2) & (r < 0.35)
    return float((S * sh).sum() * dx ** 3 / 0.15)


class Remnant:
    """Analytic starting state of the remnant and nebula, in code units, at code time t."""

    def __init__(self, U, E_sn=1e51, M_ej=3.0, n_env=9, n_ism=1.0, T=1e4, B_ism=3e-6, kick_kms=400.0,
                 kick_dir=(0.0, 0.0, 1.0), clump_ln=0.3, seed=1054, beta_n=20.0, grad_pc=0.0, grad_dir=(1.0, 0.0, 0.0)):
        self.U = U
        M = M_ej * MSUN
        self.n_env = n_env
        a, b = 1 / 3 + 1 / (n_env - 3), 1 / 5 + 1 / (n_env - 5)  # mass and energy integrals (flat core)
        self.vt = math.sqrt(E_sn / M * a / b) / C_CGS  # core-envelope break speed, units of c
        self.A = M / (4 * math.pi * (self.vt * C_CGS) ** 3 * a) / U.rho / (T_U ** 3)  # rho t^3 in code units
        self.vmax = 2.5 * self.vt
        self.rho_ism = 1.4 * MP * n_ism / U.rho
        self.cs2 = KB * T / (0.6 * MP * C_CGS ** 2)  # p / rho at temperature T (ionised gas)
        self.B_ism = B_ism / U.B
        d = np.array(kick_dir, dtype=float)
        self.kick = d / np.linalg.norm(d) * kick_kms * 1e5 / C_CGS
        self.E_sn, self.M = E_sn, M
        self.clump_ln, self.seed, self.beta_n = clump_ln, seed, beta_n
        # ISM density gradient: n_ism exp(x . grad_dir / L) about the explosion site, L = grad_pc (0: uniform).
        # Denser gas on one side makes the reverse shock lopsided and pushes the nebula aside (Blondin et al. 2001).
        g = np.array(grad_dir, dtype=float)
        self.grad = g / np.linalg.norm(g) / (grad_pc * PC / L_U) if grad_pc > 0 else np.zeros(3)

    def pwn_radius(self, t):
        """van der Swaluw et al. 2001 (constant power L0): R = 0.84 (L0 t / E)^(1/5) V0 t, code units."""
        V0 = math.sqrt(10 * self.E_sn / (3 * self.M)) / C_CGS
        return 0.84 * (self.U.L0 * t * T_U / self.E_sn) ** 0.2 * V0 * t

    def state(self, f, half, t, rows):
        """Primitive state (rows, n, n, n) on solver f's grid [-half, half]^3 at code time t."""
        n = f.nx
        dev = f.U.device
        dx = 2 * half / n
        c = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * dx - half
        z, y, x = torch.meshgrid(c, c, c, indexing="ij")
        W = torch.zeros((rows, n, n, n), device=dev)
        k = self.kick
        X, Y, Z = x + float(k[0]) * t, y + float(k[1]) * t, z + float(k[2]) * t  # from the explosion centre
        R = torch.sqrt(X * X + Y * Y + Z * Z)
        u = R / (self.vt * t)
        rho_ej = self.A / t ** 3 * torch.where(u < 1, torch.ones_like(u), u.clamp(min=1) ** -self.n_env)
        if self.clump_ln > 0:  # ejecta clumps (seeds for Rayleigh-Taylor fingers), same field on every level
            g = torch.Generator().manual_seed(self.seed)
            m = 64
            F = torch.fft.rfftn(torch.randn((m, m, m), generator=g, dtype=torch.float64))
            k1 = torch.fft.fftfreq(m) * m
            k3 = torch.fft.rfftfreq(m) * m
            K = torch.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
            G = torch.fft.irfftn(F * torch.where(K >= 2, K.clamp(min=1e-6) ** (-11 / 6), torch.zeros_like(K)), s=(m, m, m))
            G = ((G - G.mean()) / G.std()).float().to(dev)
            q = torch.stack([X, Y, Z], -1) / (self.vmax * t)  # comoving with the ejecta: [-1, 1] = ejecta edge
            Gs = torch.nn.functional.grid_sample(G[None, None], q[None], mode="bilinear", padding_mode="reflection",
                                                 align_corners=False)[0, 0]
            rho_ej = rho_ej * torch.exp(self.clump_ln * Gs - 0.5 * self.clump_ln ** 2)
        ej = (R < self.vmax * t).float()
        ism = self.rho_ism * torch.exp((X * float(self.grad[0]) + Y * float(self.grad[1]) + Z * float(self.grad[2])).clamp(-20, 20))
        rho = ej * rho_ej + (1 - ej) * ism
        vx, vy, vz = x / t * ej - float(k[0]) * (1 - ej), y / t * ej - float(k[1]) * (1 - ej), z / t * ej - float(k[2]) * (1 - ej)
        p = rho * self.cs2
        # Nebula: hot bubble around the pulsar, thin shell of swept-up ejecta at its edge moving at 1.2 R / t.
        r = torch.sqrt(x * x + y * y + z * z).clamp(min=1e-6)
        Rp = self.pwn_radius(t)
        p_n = 0.5 * self.U.L_code * t / (4 * math.pi * Rp ** 3)  # half of L0 t as internal energy (E = 3 p V)
        neb = (r < Rp).float()
        dsh = 0.08 * Rp
        shell = ((r >= Rp) & (r < Rp + dsh)).float()
        rho_c = self.A / t ** 3
        rho = rho * (1 - neb - shell) + neb * (p_n / 1.0) + shell * (rho_c * Rp ** 3 / (3 * Rp ** 2 * dsh) + rho_c)
        vs = 1.2 * Rp / t
        vx = vx * (1 - neb - shell) + shell * vs * x / r
        vy = vy * (1 - neb - shell) + shell * vs * y / r
        vz = vz * (1 - neb - shell) + shell * vs * z / r
        p = p * (1 - neb) + neb * p_n
        p = torch.where(shell > 0, torch.full_like(p, p_n), p)  # the shell is in pressure balance with the bubble
        W[0], W[1], W[2], W[3], W[4] = rho, vx, vy, vz, p
        # Field: uniform ISM field everywhere (divergence-free) plus a weak toroidal field in the bubble.
        W[5] = W[5] + self.B_ism
        Bt = math.sqrt(2 * p_n / self.beta_n)
        W[5] = W[5] - Bt * y / r * neb * (r / Rp)
        W[6] = W[6] + Bt * x / r * neb * (r / Rp)
        W[NB] = neb  # wind matter
        W[NB + 1] = bb.TAU_OLD * neb  # cooling age: the starting bubble's electrons are old (X-ray dark, radio bright)
        if rows > NB + 2:
            W[NB + 2] = neb  # radiating share
        if rows > NB + 3:
            W[-1] = W[4] / W[0] ** (4 / 3)  # adiabatic entropy tracer
        return W


def set_state(f, W, gam):
    U = rel_prim2cons(W, gam)
    f.set_U_full(U)
    del U
    f.refresh()


class Run:
    def __init__(self, a):
        from pipeline.sim.hybrid.wide import Run as WideRun  # frames
        self.a = a
        self.d = bb.OUT / "snr" / a.name
        (self.d / "live").mkdir(parents=True, exist_ok=True)
        card = crab_card()
        fl = card["flow"]
        fl["world"] = dict(seed=1054)  # the remnant replaces the old world
        self.card = card
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(card["diss_par"])
        self.U = Units(a.L0, fl)
        self.rem = Remnant(self.U, E_sn=a.E_sn, M_ej=a.M_ej, n_ism=a.n_ism, kick_kms=a.kick_kms,
                           kick_dir=tuple(a.kick_dir), clump_ln=a.clump_ln, grad_pc=getattr(a, "grad_pc", 0.0),
                           grad_dir=tuple(getattr(a, "grad_dir", (1.0, 0.0, 0.0))))
        t0 = a.t0_yr / 2
        H, n, _ = LEVELS[0]
        self.H = H
        self.sim, self.info = bb.make_sim(n=n, ptot=1, breg=1, half=H, r_inj_cells=1e-4, **fl)
        self.sim.t = t0
        self.top = self.sim
        self.halves = [H]
        self.fl = fl
        chain = (LEVELS + FINE)[:a.keep] if a.keep else LEVELS
        for j, (h, nn, ri) in enumerate(chain[1:]):
            last = j == len(chain) - 2
            # the finest kept level holds the wind sphere: 9.33 of its cells (as on the old Crab grid)
            self._nest(h, nn, (2 * h / nn) * 224 / 24 if last else 0.0)
        if a.resume:  # every kept level from a checkpoint of a run with the same (or a longer) chain
            d0 = bb.OUT / "snr" / a.resume.split("/")[0]
            tag = a.resume.split("/")[1]
            for i, (f, h) in enumerate(self.solvers()):
                bb.load_state(f, d0 / f"{tag}-lvl{i}.pt")
            for f, h in self.solvers():
                f.t = self.sim.t
            print(f"resumed {a.resume} at t {self.sim.t:.1f} ({2 * self.sim.t:.0f} yr), levels {self.halves}", flush=True)
        else:
            self.fill()
        self.t0w = time.time()
        meta = dict(self.info, units=self.U.info(), remnant=dict(vt=self.rem.vt, A=self.rem.A, rho_ism=self.rem.rho_ism,
                                                                     kick=self.rem.kick.tolist(), R_pwn0=self.rem.pwn_radius(t0)),
                    args=vars(a))
        (self.d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        print(json.dumps(meta["units"]), json.dumps(meta["remnant"]), flush=True)
        self.k = 0
        self.frames = WideRun.__new__(WideRun)  # reuse wide.py's frame code
        # Thermal colour: kT = kt0 (p / rho) / T_ref; physical kT = mu m_p c^2 p / rho (mu 0.6), so T_ref = kt0 / 562800 keV
        self.info["chi"] = 1.0 / (self.info["rho_n"] * card["view"]["kt0"] / 562800.0)
        self.info["units"], self.info["phys"] = self.U.info(), int(a.phys)  # physical brightness (render.py)
        lab = (f"SNR E {a.E_sn:.0e} erg, M_ej {a.M_ej} Msun, n_ism {a.n_ism}, kick {a.kick_kms:.0f} km/s, "
               f"L0 {a.L0:.0e} erg/s, tau0 {a.tau0_yr:.0f} yr")
        self._fa = argparse.Namespace(H=H, core=a.core, size=a.size, size_c=a.size, name=a.name, wall=0.0, label=lab,
                                      views=[H, a.core, 1.0, 0.4], slices=[H, a.core], rho_range=(-1.0, 6.5))
        self.frames.a, self.frames.card, self.frames.info = self._fa, card, self.info
        self.frames.sim, self.frames.d, self.frames.k, self.frames.t0 = self.sim, self.d, 0, time.time()
        self.wp = None
        self._pert()

    def _nest(self, h, nn, ri):
        self.top = Nest(self.top, self.info, self.fl, half=h, n=nn, r_inj=ri if ri > 0 else 1e-6, two_way=True)
        self.halves.append(h)

    def solvers(self):
        return [(self.sim, self.H)] + list(reversed(self.top.levels()))

    def fill(self):
        """Analytic remnant on every level at the current time (each at its own resolution)."""
        t = self.sim.t
        for f, h in self.solvers():
            set_state(f, self.rem.state(f, h, t, f.W().shape[0]), 4 / 3)
            torch.cuda.empty_cache()
        print(f"filled {len(self.halves)} levels at t {t:.1f} ({2 * t:.0f} yr), R_pwn {self.rem.pwn_radius(t):.2f}, "
              f"GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    def _pert(self):
        lv = [(f, h) for f, h in self.solvers() if f.r_inj > 1e-3]
        self.wp = WindPert(lv, amp=0.05, kmax=6, tcorr=0.3)

    def lum(self):
        return (1 + 2 * self.sim.t / self.a.tau0_yr) ** -2

    def add(self, specs):
        for h, nn, ri in specs:
            self._nest(h, nn, ri)
        gc.collect()
        torch.cuda.empty_cache()
        self._pert()
        print(f"levels {[round(h, 3) for h in self.halves]}  GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    def advance(self, t_end):
        while self.sim.t < t_end - 1e-12:
            self.wp.update(self.sim.t, self.lum())
            self.top.step(dt_max=t_end - self.sim.t)

    def frame(self, phase):
        F = self.frames
        F.top, F.halves, F.k = self.top, self.halves, self.k
        F.solvers = self.solvers
        self._fa.size_c = self.a.size_c if phase == "C" else self.a.size
        tag = f"{phase} age {2 * self.sim.t:.0f} yr L/L0 {self.lum():.2f}"
        F.frame(tag)
        self.k = F.k

    def checkpoint(self, tag):
        for i, (f, h) in enumerate(self.solvers()):
            bb.save_state(f, self.d / f"{tag}-lvl{i}.pt")
        (self.d / f"{tag}.json").write_text(json.dumps(dict(t=self.sim.t, halves=self.halves)))
        print(f"checkpoint {tag} at t {self.sim.t:.2f}", flush=True)

    def stats(self):
        """Measured sizes (code units) for checks against analytic laws, logged to stats.csv:
        PWN volume-equivalent radius (wind matter > 0.1, finest level that holds all of it), forward shock radius
        (largest distance from the explosion centre of top-grid gas denser than 1.5 x ISM or faster than the ISM
        flow by > 100 km/s), and the pulsar's offset from the PWN's centre."""
        t = self.sim.t
        k = self.rem.kick
        out = dict(t=t, age_yr=2 * t, lum=self.lum(), R_pwn_vds=self.rem.pwn_radius(t))
        for f, h in reversed(self.solvers()):  # finest first: the first level whose edge holds no wind matter
            W = f.W()
            sw = W[NB]
            e = torch.cat([sw[0].flatten(), sw[-1].flatten(), sw[:, 0].flatten(), sw[:, -1].flatten(),
                           sw[:, :, 0].flatten(), sw[:, :, -1].flatten()])
            if float(e.max()) < 0.1:
                dx = 2 * h / f.nx
                m = (sw > 0.1).float()  # 0.5 missed most of the nebula: wind matter mixes with filaments
                out["R_pwn"] = float((3 * m.sum() * dx ** 3 / (4 * math.pi)) ** (1 / 3))
                c = (torch.arange(f.nx, device=W.device, dtype=torch.float32) + 0.5) * dx - h
                ms = m.sum().clamp(min=1)
                out["pwn_ctr"] = [float((m.sum((0, 1)) * c).sum() / ms), float((m.sum((0, 2)) * c).sum() / ms),
                                  float((m.sum((1, 2)) * c).sum() / ms)]  # x, y, z
                break
        W = self.sim.W()
        n, h = self.sim.nx, self.H
        dx = 2 * h / n
        c = (torch.arange(n, device=W.device, dtype=torch.float32) + 0.5) * dx - h
        z, y, x = torch.meshgrid(c, c, c, indexing="ij")
        X, Y, Z = x + float(k[0]) * t, y + float(k[1]) * t, z + float(k[2]) * t
        R = torch.sqrt(X * X + Y * Y + Z * Z)
        dv = torch.sqrt((W[1] + float(k[0])) ** 2 + (W[2] + float(k[1])) ** 2 + (W[3] + float(k[2])) ** 2)
        hit = (W[0] > 1.5 * self.rem.rho_ism) | (dv > 100e5 / C_CGS)
        out["R_fs"] = float(R[hit].max()) if bool(hit.any()) else 0.0
        line = json.dumps(out)
        with open(self.d / "stats.jsonl", "a") as fh:
            fh.write(line + "\n")
        print("STATS " + line, flush=True)

    def phase(self, name, t_end, every):
        tw = time.time()
        t_start = self.sim.t
        self.frame(name)
        while self.sim.t < t_end - 1e-9:
            self.advance(min(self.sim.t + every, t_end))
            bad = int((~torch.isfinite(self.sim.W())).sum())
            if bad:
                print(f"non-finite cells on the top grid: {bad}", flush=True)
            self.stats()
            self.frame(name)
        print(f"phase {name}: {t_end - t_start:.1f} units in {time.time() - tw:.0f} s", flush=True)
        self.checkpoint(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--t0-yr", type=float, default=200.0, help="start age (the shock must sit outside the wind sphere)")
    ap.add_argument("--t-end-yr", type=float, default=1000.0, help="end of the wide phase A")
    ap.add_argument("--fA-yr", type=float, default=20.0)
    ap.add_argument("--tB-yr", type=float, default=10.0, help="phase B (2x) length; 0 to stop after A")
    ap.add_argument("--fB-yr", type=float, default=1.0)
    ap.add_argument("--tC-yr", type=float, default=4.0, help="phase C (8x) length")
    ap.add_argument("--fC-yr", type=float, default=0.2)
    ap.add_argument("--L0", type=float, default=3e39, help="initial spin-down power, erg/s")
    ap.add_argument("--tau0-yr", type=float, default=700.0)
    ap.add_argument("--E-sn", type=float, default=1e51)
    ap.add_argument("--M-ej", type=float, default=3.0)
    ap.add_argument("--n-ism", type=float, default=1.0)
    ap.add_argument("--kick-kms", type=float, default=400.0)
    ap.add_argument("--kick-dir", type=float, nargs=3, default=[0.5, 0.0, 0.866], help="box frame (spin axis is tilted)")
    ap.add_argument("--clump-ln", type=float, default=0.3)
    ap.add_argument("--grad-pc", type=float, default=0.0, help="ISM density e-folding length, pc (0: uniform)")
    ap.add_argument("--grad-dir", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    ap.add_argument("--core", type=float, default=4.0, help="half-width of the core panels, code units")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--size-c", type=int, default=256)
    ap.add_argument("--phys", type=int, default=1, help="physical thermal / synchrotron brightness (render.py)")
    ap.add_argument("--resume", default="", help="RUN/TAG: start from that checkpoint (e.g. crab1k/A)")
    ap.add_argument("--keep", type=int, default=0, help="use the first K levels of LEVELS + FINE (wind on the last)")
    ap.add_argument("--test", action="store_true", help="build, fill, one frame, a few steps, then stop")
    a = ap.parse_args()
    with torch.no_grad():
        R = Run(a)
        if a.test:
            R.frame("test")
            tw = time.time()
            R.advance(R.sim.t + 1.0)
            torch.cuda.synchronize()
            print(f"1 code unit in {time.time() - tw:.1f} s", flush=True)
            R.frame("test")
            return
        if a.t_end_yr / 2 > R.sim.t + 1e-6:
            R.phase("A", a.t_end_yr / 2, a.fA_yr / 2)
        have = len(R.halves)
        if a.tB_yr > 0 and have == len(LEVELS):
            R.add(FINE[:1])
            R.phase("B", R.sim.t + a.tB_yr / 2, a.fB_yr / 2)
        if a.tC_yr > 0 and len(R.halves) == len(LEVELS) + 1:
            R.add(FINE[1:])
            R.phase("C", R.sim.t + a.tC_yr / 2, a.fC_yr / 2)
    print(f"done in {time.time() - R.t0w:.0f} s", flush=True)


if __name__ == "__main__":
    main()


def luminosity(solvers, U, g0=1.6, eps_e=0.5, gmin=1e6, ginj=1e9, e_lo=0.5, e_hi=8.0):
    """X-ray luminosity (erg/s, e_lo-e_hi keV, emitted, no absorption) of the synchrotron nebula and the thermal gas,
    from the solver states with the render.py physical model (isotropic B_perp = sqrt(2/3) |B|, no Doppler; thermal
    continuum only, lines not counted). solvers: [(solver, half)] coarsest first; each region counted on its finest
    level. A calibration check: the Crab nebula emits ~2e37 erg/s at 0.5-8 keV for 5e38 erg/s of spin-down."""
    from math import gamma as G_
    q, me, c, h, mp, kB = 4.803e-10, 9.109e-28, 2.998e10, 6.626e-27, 1.6726e-24, 1.3807e-16
    s = 2 * g0 - 1
    ks = (np.sqrt(3) * q ** 3 * G_(s / 4 + 19 / 12) * G_(s / 4 - 1 / 12) / (me * c ** 2 * (s + 1) * h)
          * (2 * np.pi * me * c * 2.418e17 / (3 * q)) ** (-(s - 1) / 2))
    kC = eps_e * 3 * (s - 2) * gmin ** (s - 2) / (me * c ** 2)
    cool = 1.29e-9 * U.B ** 2 * T_U
    E = torch.linspace(e_lo, e_hi, 64, device="cuda", dtype=torch.float64)
    dE = float(E[1] - E[0])
    Ls = Lt = 0.0
    for i, (f, half) in enumerate(solvers):
        W = f.W()
        n = f.nx
        dx = 2 * half / n
        V = (dx * L_U) ** 3
        cm = torch.ones((n, n, n), dtype=torch.bool, device=W.device)
        if i + 1 < len(solvers):  # cells covered by the next finer level are counted there
            hf = solvers[i + 1][1]
            c1 = (torch.arange(n, device=W.device) + 0.5) * dx - half
            inn = c1.abs() < hf
            cm &= ~(inn[:, None, None] & inn[None, :, None] & inn[None, None, :])
        for z0 in range(0, n, 16):  # slabs: (64, 16, n, n) float64 temporaries stay small
            sl = slice(z0, min(n, z0 + 16))
            w = W[:, sl].double()
            m = cm[sl]
            p, rho = w[4].clamp(min=0), w[0].clamp(min=1e-30)
            B = torch.sqrt((w[5:8] ** 2).sum(0)) * U.B * np.sqrt(2 / 3)
            fr = w[NB + 2].clamp(0, 1) if w.shape[0] > NB + 2 else w[NB].clamp(0, 1)
            K = ks * kC * p * U.P * fr * B ** g0
            gm = 1 / (1 / ginj + cool * w[NB + 1].clamp(min=0))
            Ec = (1.74e-11 * gm ** 2 * B).clamp(min=1e-30)
            spec = E[:, None, None, None] ** (1 - g0) * torch.exp(-E[:, None, None, None] / Ec)
            Ls += float(((K * spec.sum(0) * dE) * m).sum()) * V * 1.602e-9
            nH = rho * U.rho / (1.4 * mp)
            T = (p / rho) * 0.6 * mp * c ** 2 / kB
            kT = T * kB / 1.602e-9
            th = 2.07e-11 * nH ** 2 * T.rsqrt() * kT * (torch.exp(-e_lo / kT) - torch.exp(-e_hi / kT))
            sw = w[NB].clamp(0, 1)
            Lt += float(((1 - sw) * th * m).sum()) * V * 1.602e-9
    return Ls, Lt
