"""Coarse 3D flow of the whole nebula: wind, jets and the ejecta shell that holds them in.

Why. The haze texture comes from a turbulent field library (pipeline/sim/turb.py) laid round the spin
axis. On its own it evolves in place: it never feels the jets, and the jets never feel the nebula. This
module runs one coarse 3D hydro sim of the nebula (pipeline/sim/hydro3d_fused.py, ~96^3 cells, about a
second on one GPU) and uses its velocity field two ways:
    haze      the texture is carried by the flow (reference maps, below): gas pushed out along a jet
              drags the haze lines with it, backflow curls them
    jets      each 3D jet sim gets the flow across its axis as a crosswind (jet3d_sky.SimJet)

Set-up, in sky axes (x, y on the sky, z toward us; arrays indexed [z, y, x]):
    box       a cube over the haze box, cell dx = box / G sky pixels
    nebula    rho 1, p 0.2 (sound speed 0.58 c, as for a relativistic gas)
    ejecta    beyond the haze envelope (same lopsided ellipsoid, r_env > 1.4): density 100, same pressure,
              at rest; it confines the nebula, as the supernova ejecta do
    wind      inside R_inj of the pulsar, reset every step: radial, speed c, density ~ (sin^2 theta + 0.1)
              / r^2 so the wind carries most energy near the equator (Porth et al. 2013); normalised so
              the equatorial ram pressure equals the nebula pressure at R_ts (the termination shock)
    jets      two cylinders along the spin axis out to 0.6 of the drawn inner jet, reset every step: speed
              beta_j c, each carrying 3-10% of the wind power, pressure matched
Units: speed 1 = c, length 1 = one cell, so one year is px_per_yr(c) / dx code time.

Reference maps. A map xi(x, t) says where the gas now at x was at the map's start. It is carried by the
flow (xi(x, t + dt) = xi(x - v dt, t)) and the texture is read at xi instead of x. A map is reset to
x every T_r years (6-12) before shear stretches it too far; two maps offset by half a period cross-fade
(trapezoid weights, sum 1) so the resets never show. Only 25% of frames need both maps read.

Not included: magnetic field (hoop stress, which collimates the real flow along the axis), relativistic
effects, and the termination shock's own structure (it spans ~1-3 cells here).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from pipeline.sim import hydro3d as h3

C_KMS = 299792.458
# Simulated years: the epoch schedule (observe.YEAR0-YEAR1, 1999.6-2026.9) with ~0.5-1 yr spare each side.
# Was 1995-2031; the 7 unobserved years cost ~20% of the flow and jet runs. Outside, the sky holds its end state.
Y0, Y1 = 1999.0, 2028.0


def px_per_yr(v_kms, d_pc, pix=0.492):
    return v_kms / (4.74 * d_pc) / pix


class _Sim(object):
    """Fused solver plus the wind and jet cells, reset after every step (inside the CUDA graph)."""

    @staticmethod
    def make(W0, Uinj, m, cfl=0.4):
        from pipeline.sim import hydro3d_fused as hf

        class S(hf.Sim3DFused):
            def _step(self):
                # The fused step without the solver's jet wobble (this flow has no solver jet: its jets are
                # reset cells), then the wind and jet cells reset to Uinj. Only the masked cells are touched:
                # a full-grid blend moved ~150 MB a step, as much as the solver kernel itself.
                self.dt.copy_(torch.minimum(self.cfl / self.smax, (self.t_stop - self.t).clamp(min=0)))
                U, Un = self.Ub[self.cur], self.Ub[1 - self.cur]
                tx, ty = self.tile
                nzc = (self.nz + self.kz - 1) // self.kz
                grid = ((self.nx + tx - 1) // tx, (self.ny + ty - 1) // ty, nzc * self.B)
                self.smax.zero_()
                self.cuf.launch(self.fn, grid, (self.nt, 1, 1),
                                [U, Un, self.dt, self.jbuf, self.smax, self.act, self.B, self.nz, self.ny, self.nx,
                                 self.kz, nzc], shared=self.nbytes)
                self.t.add_(self.dt)
                self.cur = 1 - self.cur
                Uf = self.Ub[self.cur].view(U.shape[0], -1)
                Uf.index_copy_(1, self.ridx, Uf.index_select(1, self.ridx) * (1 - self.rm) + self.rm * self.inj)

        jet = dict(rho_j=[1.0], v_j=[0.0], r_jet=[0.0], sway=[0.0], flick=[0.0], T_sway=[1.0])
        import os
        F = float(os.environ.get("SIM_FLOOR_F", "1.6667")) if os.environ.get("SIM_RELFLOOR", "1") == "1" else 0.0
        s = S(W0, jet, cfl=cfl, relfloor=F)
        s.Uinj, s.m = Uinj, m
        s.ridx = torch.nonzero(m.reshape(-1) > 0).squeeze(1)
        s.rm = m.reshape(-1)[s.ridx][None]
        s.inj = Uinj.reshape(Uinj.shape[0], -1).index_select(1, s.ridx).contiguous()  # reset state, masked cells only
        s.window = False
        return s


class NebFlow:
    def __init__(self, sky, rng, G=96, verbose=False):
        t0 = time.time()
        U = rng.uniform
        dev = torch.device("cuda")
        h = sky._hal
        span = h["hi"] - h["lo"]
        import os
        G = int(os.environ.get("SIM_G", G))  # scan hook (optimisation run)
        self.G = G
        self.dx = span / (G - 1)  # sky px per cell
        self.c0 = np.array([h["ctr"][0], h["ctr"][1], 0.0], np.float32)  # box centre, sky px
        dx = self.dx
        idx = torch.arange(G, device=dev, dtype=torch.float32) - (G - 1) / 2
        z, y, x = torch.meshgrid(idx, idx, idx, indexing="ij")
        P = torch.stack([x, y, z], -1) * dx + torch.tensor(self.c0, device=dev)  # sky px, (G, G, G, 3)
        a3 = torch.tensor(np.asarray(sky.a3, np.float32), device=dev)
        # Ejecta: outside the haze envelope's ellipsoid (r_env > 1.4).
        q = P - torch.tensor(self.c0, device=dev)
        qa = q @ a3
        qb = q - qa[..., None] * (1 - 1 / h["elong"]) * a3
        r_env = torch.sqrt(((qb / torch.tensor(np.asarray(h["ax"], np.float32), device=dev)) ** 2).sum(-1))
        if "r_env" in h and os.environ.get("SIM_LUMPY_SHELL", "1") == "1":
            # The envelope's ragged edge (sky.py), on this grid: a smooth ellipsoid shell held by dense ejecta
            # made every nebula a round ball with a sharp rim (PHYSICS.md 19). Same box as the envelope.
            r_env = torch.nn.functional.interpolate(torch.from_numpy(h["r_env"]).to(dev)[None, None], size=(G, G, G),
                                                    mode="trilinear", align_corners=True)[0, 0].permute(2, 1, 0)
        import os
        self.shell = float(os.environ.get("SIM_SHELL", "1.4"))  # scan hook: shell at r_env = shell
        ej = torch.sigmoid((r_env - self.shell) / 0.05)
        self.p_n = 0.2
        # Ejecta density. x10 makes the nebula grow at the real Crab's ~0.1-0.2% a year (Nugent 1998); at the
        # old 30-300 it grew ~1% a year (PHYSICS.md 19). Dense gas is slow, so this costs no time steps.
        chi = U(30.0, 300.0) * float(os.environ.get("SIM_CHI_X", "10"))
        rho = 1 + (chi - 1) * ej
        self.ej, self.chi = None, float(chi)  # ejecta share for the 3D jets (ejecta_at), set after the run
        # Wind sphere and jets, in cells.
        r = torch.sqrt((P ** 2).sum(-1)) / dx
        R_ts = sky.R_ts / dx
        R_inj = max(0.6 * R_ts, 1.5)
        R_eff = max(R_ts, 1.3 * R_inj)
        rhat = P / dx / r.clamp(min=1e-3)[..., None]
        cth = rhat @ a3
        A = self.p_n * R_eff ** 2 / 1.1
        rho_w = A * (1 - cth ** 2 + 0.1) / r.clamp(min=0.5) ** 2
        L = 2 * np.pi * A * (2 / 3 + 0.1) * 2  # 0.5 rho v^3 4 pi r^2, angle-averaged
        m = (r < R_inj).float()
        W = torch.zeros((7, G, G, G), device=dev)
        W[0] = rho
        # Ejecta pressure. Young nebulae (the Crab) expand into free ejecta at about their own pressure. Ones the
        # remnant's reverse shock has reached (Vela; the "crushed" archetype; Blondin et al. 2001) are held in by
        # a higher pressure: x1.5 brings Vela's half-light radius from 45" to 28" (real 21"); x2 gave 18" but flattened its
        # hardness gradient, and x4 made it slosh by 50% within years (PHYSICS.md 19).
        # Scan hook SIM_EJ_P.
        crushed = getattr(sky, "kind", "") == "vela" or getattr(sky, "arch", "") == "crushed"
        q_ej = float(os.environ.get("SIM_EJ_P", "1.5" if crushed else "1"))
        W[4] = self.p_n * (1 + (q_ej - 1) * ej)
        W[6] = ej
        Wi = torch.zeros_like(W)
        Wi[0] = rho_w
        Wi[1:4] = rhat.permute(3, 0, 1, 2)
        Wi[4] = 0.01 * self.p_n
        Wi[5] = 1.0
        sin_i = max(np.sin(sky.inc), 0.2)
        self.jet_info = []
        for j in sky.jets:
            side = j["side"]
            ax3 = a3 * side
            s_al = (P / dx) @ ax3
            d_ax = torch.sqrt(((P / dx - s_al[..., None] * ax3) ** 2).sum(-1))
            # Light jets (density 0.1-0.3 of the nebula, as real pair-plasma jets are): a jet as heavy as the
            # ejecta punches straight out of the nebula. The radius then follows from the power share.
            rho_j = U(0.1, 0.3)
            if os.environ.get("SIM_JETFLOOR", "1") == "1":
                # The solver's density floor (rho >= F p, F = 5/3: sound speed <= c) applied to the jet's own
                # gas: at 0.1-0.3 and the nebula's pressure its sound speed was 1.2-1.4 c, which set the whole
                # grid's time step. F = 4 (enthalpy inertia) was faster still but dimmed the nebula's centre
                # (Crab profile error +0.031 +- 0.012 over 8 paired skies); F = 5/3 costs nothing measurable.
                rho_j = max(rho_j, float(os.environ.get("SIM_FLOOR_F", "1.6667")) * self.p_n)
            s_end = max(0.6 * j["inner"][1] / sin_i / dx, R_inj + 2.0)
            f_j = U(0.03, 0.1) * max(float(j.get("inner_weak", 1.0)), 0.2)
            vj = float(j["beta"])
            rj = float(np.clip(np.sqrt(2 * f_j * L / (np.pi * rho_j * vj ** 3)), 1.0, max(1.5, 0.5 * j["width"] / dx)))
            mj = ((d_ax < rj) & (s_al > 0) & (s_al < s_end)).float()
            Wi[0] = torch.where(mj > 0, torch.full_like(rho, rho_j), Wi[0])
            for k in range(3):
                Wi[1 + k] = torch.where(mj > 0, torch.full_like(rho, vj) * ax3[k], Wi[1 + k])
            Wi[4] = torch.where(mj > 0, torch.full_like(rho, self.p_n), Wi[4])
            m = torch.maximum(m, mj)
            self._jm = mj if not hasattr(self, "_jm") else torch.maximum(self._jm, mj)
            self.jet_info.append(dict(f=round(f_j, 3), rho=round(rho_j, 3), r=round(rj, 2), s_end=round(s_end, 1)))
        Wi = Wi * m  # outside the masks the reset adds nothing
        W = W * (1 - m) + Wi
        # Stirring: the termination shock is never still (Camus et al. 2009; PHYSICS.md 12). The wind's
        # density is modulated by f = 1 + sum_i A_i P2(n . d_i), six random axes d_i with amplitudes A_i
        # wandering on 0.3-2 yr (Ornstein-Uhlenbeck, spread a_st). The shock then tilts and bulges and
        # sheds eddies into the nebula: the stirring the field lines need.
        self._Wi = Wi
        self._wind_only = (r < R_inj) & (self._jm <= 0) if hasattr(self, "_jm") else (r < R_inj)
        dd = rng.normal(0, 1, (6, 3))
        self._d = torch.tensor((dd / np.linalg.norm(dd, axis=1, keepdims=True)).astype(np.float32), device=dev)
        self._A = np.zeros(6)
        self._T_st = U(0.3, 2.0)
        self.a_st = U(0.2, 0.5)
        self._rhat = rhat
        self._rng = rng
        self.dev = dev
        # Arrays (7, B=1, z, y, x).
        sim = _Sim.make(W[:, None].contiguous(), h3.prim2cons(Wi[:, None]).contiguous(), m[None, None].contiguous())
        sim.capture(2)  # substeps here are only ~6-20 steps: 8-step blocks were too coarse to fit them
        self.sim = sim
        self.yr = px_per_yr(C_KMS, sky.d) / dx  # code time per year
        # Settle: the wind fills its bubble and the jets cross the nebula.
        R_neb = float(h["ax"].max()) * h["elong"] * 1.4 / dx
        t_set = max(3 * R_neb / 0.58, 2.5 * R_neb / max(min(j["beta"] for j in sky.jets) * 0.5, 0.05)) if sky.jets else 3 * R_neb / 0.58
        sim.advance(t_set)
        # Field lines (pipeline/sim/fieldlines.py): the haze. They mix for T_mix years before the
        # reference-map run starts, with new loops born at the shock all the while.
        import os
        self.lines = None
        if os.environ.get("SIM_HAZE", "texture") == "lines":
            from pipeline.sim.fieldlines import Lines
            pc = -torch.tensor(self.c0, device=dev) / dx + (G - 1) / 2
            envG = torch.nn.functional.interpolate(torch.from_numpy(h["env"]).to(dev)[None, None], size=(G, G, G),
                                                   mode="trilinear", align_corners=True)[0, 0].permute(2, 1, 0)  # [x,y,z] -> [z,y,x]
            tf = lambda rc: torch.tensor(np.asarray(sky._flow_time(np.maximum(rc.cpu().numpy() * dx, sky.R_ts)), np.float32),
                                         device=dev)
            self.lines = Lines(rng, G, np.asarray(sky.a3, float), pc.cpu().numpy(), R_inj, (torch.ones_like(envG) if os.environ.get("SIM_SEED_UNIFORM") == "1" else envG.clamp(min=0)) * (1 - ej), tf,
                               n_seed=int(os.environ.get("SIM_NSEED", "2500")), B_inj=U(0.8, 1.6), t1=float(sky.t1_syn),
                               g0=float(sky.halo_g0))
            # Lines inside 1.2 R_ts are in (or at) the free wind, moving at ~c, with no haze. They do not set
            # the substep length; their moves are capped at 2 cells a substep instead (pipeline/sim/fieldlines.py).
            self.lines.r_free = 1.2 * R_ts
            # Births and newborn field fitted to the real Crab torus profile (PHYSICS.md 16): 2-4x field and
            # 20-50 loops a year made the centre twice too bright (inner bump 1.75-1.97, real 1.24).
            self.n_in = U(8.0, 20.0)  # loops born per year
            self.T_mix = U(30.0, 50.0)
            if os.environ.get("SIM_TMIX"):
                self.T_mix = float(os.environ["SIM_TMIX"])  # scan hook (optimisation run)
            # Mixing run capped at 4 flow crossings of R2, the Crab's own (32 yr / 7.6 yr): in years alone, nearby
            # nebulae (Vela, flow time 0.4 yr) mixed for ~100 crossings and blew out to the box (PHYSICS.md 19).
            n_cross = float(os.environ.get("SIM_TMIX_CROSS", "4"))
            if n_cross > 0:
                self.T_mix = min(self.T_mix, n_cross * float(sky._flow_time(sky.R2)))
        t_code = float(sim.t[0])
        if self.lines is not None:
            t_code = self._run(t_code, self.T_mix * self.yr, births=True)
        # Reference maps, run from Y0 - T_r so both are aged by Y0. Snapshots every T_r / 16 years, resets on
        # snapshot times: map a at multiples of 16, map b at 8 + multiples of 16.
        self.T_r = U(6.0, 12.0)
        self.ds = self.T_r / 16
        n0 = 16
        nsnap = n0 + int(np.ceil((Y1 - Y0) / self.ds)) + 1
        self.t_first = Y0 - n0 * self.ds
        self.ph = int(rng.integers(16))  # reset phase, in snapshots
        Dc = torch.zeros((2, 3, G, G, G), device=dev)  # displacement xi - x, cells, (x, y, z) components
        self.snaps = []
        self.vx = []  # flow velocity (sky axes, units of c) per snapshot, kept coarse for the jets
        base = torch.stack(torch.meshgrid(idx, idx, idx, indexing="ij")[::-1], -1)  # (z, y, x, 3) as (x, y, z)
        nrm = lambda c: c / ((G - 1) / 2)
        for k in range(nsnap):
            for which in (0, 1):
                if (k + self.ph + 8 * which) % 16 == 0:
                    Dc[which].zero_()
            if k * self.ds + self.t_first >= Y0 - self.ds and self.lines is None:
                self.snaps.append(torch.nn.functional.avg_pool3d(Dc, 2).half().cpu())
            else:
                self.snaps.append(None)
            if k == nsnap - 1:
                break
            t_yr = self.t_first + k * self.ds
            snap = self.lines is not None and t_yr >= Y0 - self.ds
            if self.lines is not None:
                Wn = h3.cons2prim(sim.U)[:, 0]
                self.lines.resample()
                self.lines.inject(int(self._rng.poisson(self.n_in * self.ds)), Wn)
                if snap:
                    self.lines.snapshot_start(Wn, float(sky.halo_g0))

            def refmap(v, dt):
                nonlocal Dc
                # Semi-Lagrangian: D(x, t + dt) = D(x - v dt, t) - v dt.
                back = base - (v * dt).permute(1, 2, 3, 0)
                g = nrm(back)[None]
                D2 = torch.nn.functional.grid_sample(Dc, g.expand(2, -1, -1, -1, -1), mode="bilinear",
                                                     padding_mode="border", align_corners=True)
                Dc = D2 - (v * dt)[None]
            # The reference maps carry only the texture haze; field-line haze never reads them.
            t_code = self._run(t_code, self.ds * self.yr, refmap=refmap if self.lines is None else None)
            if snap:
                self.lines.snapshot_end(h3.cons2prim(sim.U)[:, 0], float(sky.halo_g0), t_yr, t_yr + self.ds)
            Wp = h3.cons2prim(sim.U)[:, 0]
            self.vx.append(torch.nn.functional.avg_pool3d(Wp[1:4][None], 4)[0].cpu().numpy())
        self.vmax = float(np.max([np.abs(v).max() for v in self.vx])) if self.vx else 0.0
        # Ejecta tracer after the mixing run and the epochs: the nebula has grown into its shell by then.
        self.ej = h3.cons2prim(sim.U)[6, 0].clamp(0, 1).half()
        self.info = dict(G=G, dx=round(dx, 2), R_ts=round(R_ts, 2), R_inj=round(R_inj, 2), chi=round(chi, 1),
                         T_r=round(self.T_r, 1), yr_code=round(self.yr, 2), t_set=round(t_set, 1),
                         jets=self.jet_info, steps=sim.steps, seconds=round(time.time() - t0, 1))
        if verbose:
            print("NebFlow", self.info, flush=True)
        if self.lines is not None:
            self.info["loops"] = int(self.lines.m.shape[0])
            if verbose:
                print("loops", self.info["loops"], flush=True)
        self.sim = None
        del sim
        torch.cuda.empty_cache()
        self.dev = dev
        self._cache = {}

    def _stir(self, dt_yr):
        """Advance the wind's modulation amplitudes and rewrite the wind cells' reset state."""
        f = np.exp(-dt_yr / self._T_st)
        self._A = self._A * f + np.sqrt(1 - f * f) * self.a_st * self._rng.normal(0, 1, 6)
        sim = self.sim
        if not hasattr(self, "_P2"):
            # Only the reset cells use the reset state: keep P2(n . d_i), the wind flag and Wi for those.
            k = sim.ridx
            c = self._rhat.reshape(-1, 3).index_select(0, k) @ self._d.T  # (cells, 6)
            self._P2 = 0.5 * (3 * c ** 2 - 1)
            self._wsel = self._wind_only.reshape(-1).index_select(0, k)
            self._Wsel = self._Wi.reshape(self._Wi.shape[0], -1).index_select(1, k)
        A = torch.tensor(self._A.astype(np.float32), device=self.dev)
        mod = (1 + self._P2 @ A).clamp(0.3, 3.0)
        W = self._Wsel.clone()
        W[0] = torch.where(self._wsel, W[0] * mod, W[0])
        sim.inj.copy_(h3.prim2cons(W[:, None])[:, 0])

    def _run(self, t_code, span, births=False, refmap=None):
        """Advance the flow by span code time in substeps of at most ~2 cells of travel and 0.25 yr,
        stirring the wind and moving the field lines and reference maps."""
        sim = self.sim
        t_end = t_code + span
        import os
        if refmap is None and os.environ.get("SIM_PIPE", "1") == "1":
            t_code = self._run_pipelined(t_code, t_end, births)  # most of the span; the rest below, exactly
        Wn = None
        while t_code < t_end * (1 - 1e-6):
            Wp = Wn if Wn is not None else h3.cons2prim(sim.U)[:, 0]  # U unchanged since Wn was taken
            v = Wp[1:4] * (Wp[5] < 0.5)  # the maps ignore the fast wind and jet cells: no haze there
            # Substep: field lines and maps move at most 2 cells (lines are born outside the wind sphere).
            if self.lines is not None and refmap is None:
                vm = self.lines.vmax_t(Wp)  # no maps: only the lines limit the substep
            else:
                vm = v.abs().amax()
                if self.lines is not None:
                    vm = torch.maximum(vm, self.lines.vmax_t(Wp))
            vs = torch.stack([vm, sim.smax[0]]).tolist()  # one GPU sync: flow speed, and the solver's wave speed
            vmax = max(vs[0], 1e-6)
            dt = min(t_end - t_code, 2.0 / vmax, 0.25 * self.yr)
            self._stir(dt / self.yr)
            # Whole 8-step graphs that fit in dt at the current wave speed run with no end check: checking
            # every 8 steps ran ~4 empty (dt = 0) steps a substep, ~20% of the solver's time. The last piece
            # before t_end (a snapshot time) stops exactly, as before.
            K = int(0.9 * dt * vs[1] / sim.cfl) // sim.per_graph  # 0.9: room if the wave speed falls
            if dt < t_end - t_code and K >= 1:
                sim.t_stop.fill_(3e38)
                for _ in range(K):
                    sim.graph.replay()
                sim.steps += K * sim.per_graph
            else:
                sim.advance(t_code + dt, check_every=8)
            dt = float(sim.t[0]) - t_code
            if dt <= 0:
                break
            t_code += dt
            Wn = h3.cons2prim(sim.U)[:, 0]
            if self.lines is not None:
                self.lines.advance(Wn, dt, dt / self.yr)
                if births:
                    self.lines.inject(int(self._rng.poisson(self.n_in * dt / self.yr)), Wn)
                    if self._rng.random() < 0.1:
                        self.lines.resample()
            if refmap is not None:
                refmap(v, dt)
        return t_code

    def _run_pipelined(self, t_code, t_end, births):
        """The substep loop of _run with no GPU sync per substep (field-line haze only, no reference maps).

        Why. Each synced substep left the GPU idle while Python planned the next (~2 ms x ~1800 substeps,
        a third of the flow's time). Here the CPU plans substep i + 1 while the GPU runs substep i:
          - the plan (flow speed for the 2-cell limit, wave speed for the step count) comes from a state 1-2
            substeps old, read back without waiting; the limit is 1.8 cells instead of 2 to cover that;
          - the lines move by the substep's real length, kept on the GPU (no read-back);
          - the CPU keeps an estimate of the time, corrected by each measured time as it arrives.
        Stops one substep or more short of t_end; _run finishes exactly. Returns the solver's time."""
        sim, yr = self.sim, self.yr
        if self.lines is None:
            return t_code
        bufs = [torch.empty(3, pin_memory=True) for _ in range(4)]
        pend = []  # (event, buffer index, estimated time at that substep's end)

        def measure(vm, k):
            # Only the lines limit the substep here (no reference maps): their fastest point speed, which
            # lines.advance leaves in lines.vm. No full-grid pass.
            bufs[k].copy_(torch.stack([vm, sim.smax[0], sim.t[0]]), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            return ev

        measure(self.lines.vmax_t(h3.cons2prim(sim.U)[:, 0]), 0).synchronize()
        vmax, smax, t_est = bufs[0].tolist()
        n = 1
        while True:
            dt = min(1.8 / max(vmax, 1e-6), 0.25 * yr)
            K = int(0.9 * dt * smax / sim.cfl) // sim.per_graph
            dt_est = K * sim.per_graph * sim.cfl / max(smax, 1e-6)
            if K < 1 or t_est + dt_est >= t_end * (1 - 1e-6) - 0.3 * dt_est:  # the exact loop does the rest
                break
            self._stir(dt_est / yr)
            t0 = sim.t[0].clone()
            sim.t_stop.fill_(3e38)
            for _ in range(K):
                sim.graph.replay()
            sim.steps += K * sim.per_graph
            dtc = sim.t[0] - t0  # the substep's real length, on the GPU
            Uc = sim.U[:, 0]  # conserved state: the lines need only rho and momentum at their points
            self.lines.advance(Uc, dtc, dtc / yr, cons=True)
            if births:
                self.lines.inject(int(self._rng.poisson(self.n_in * dt_est / yr)), Uc)  # inject reads rho only
                if self._rng.random() < 0.1:
                    self.lines.resample()
            t_est += dt_est
            k = n % len(bufs)
            n += 1
            pend.append((measure(self.lines.vm, k), k, t_est))
            # Plan from the measurement taken 2 substeps back (by then it is almost always finished).
            while len(pend) > 2:  # always the measurement 2 substeps back: deterministic, unlike "whichever is done"
                ev, k0, te = pend.pop(0)
                ev.synchronize()
                vmax, smax, t_meas = bufs[k0].tolist()
                corr = t_meas - te
                t_est += corr
                pend = [(e, kk, tt + corr) for e, kk, tt in pend]  # their estimates shift too
        torch.cuda.synchronize()
        return float(sim.t[0])

    # ---------------------------------------------------------------- haze
    def _snap(self, k):
        k = int(np.clip(k, 0, len(self.snaps) - 1))
        if k not in self._cache:
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
            s = self.snaps[k]
            self._cache[k] = None if s is None else s.to(self.dev).float()
        return self._cache[k]

    def weights(self, t):
        """(w_a, w_b) at year t: each map ramps in over its first 1/8 period and out at 1/2 - 5/8."""
        out = []
        for which in (0, 1):
            ph = (((t - self.t_first) / self.ds + self.ph + 8 * which) % 16) / 16
            out.append(float(np.clip(ph / 0.125, 0, 1) * np.clip((0.625 - ph) / 0.125, 0, 1)))
        s = out[0] + out[1]
        return out[0] / s, out[1] / s

    def warp(self, P, t, which):
        """Sky points P (..., 3) px -> where their gas was at map `which`'s start, px."""
        s = (t - self.t_first) / self.ds
        k = int(np.floor(s))
        f = float(s - k)
        A, B = self._snap(k), self._snap(k + 1)
        # A reset at k + 1 means snapshot k + 1 is fresh: this map's weight is 0 there anyway; use k.
        if B is None or ((k + 1 + self.ph + 8 * which) % 16 == 0):
            B, f = A, 0.0
        D = A[which] if f == 0 else (1 - f) * A[which] + f * B[which]
        shp = P.shape
        Pf = P.reshape(-1, 3)
        G2 = D.shape[-1]
        # Coarse index: fine cell i (centre) -> coarse (i - 0.5) / 2.
        fi = (Pf - torch.tensor(self.c0, device=P.device)) / self.dx + (self.G - 1) / 2
        ci = (fi - 0.5) / 2
        g = (ci / (G2 - 1) * 2 - 1).view(1, -1, 1, 1, 3)
        d = torch.nn.functional.grid_sample(D[None], g, mode="bilinear", padding_mode="border",
                                            align_corners=True).view(3, -1).T
        return (Pf + d * self.dx).view(shp)

    # ---------------------------------------------------------------- jets
    def ejecta_at(self, P):
        """Ejecta share (0 nebula .. 1 ejecta) at sky points P (torch (..., 3), px from the pulsar), from the
        tracer at the end of the run (the edge moves ~0.1-0.2% a year over the epochs). Outside the box: nebula."""
        shp = P.shape[:-1]
        fi = (P.reshape(-1, 3) - torch.tensor(self.c0, device=P.device)) / self.dx
        g = (fi / ((self.G - 1) / 2)).view(1, -1, 1, 1, 3)
        e = torch.nn.functional.grid_sample(self.ej.float()[None, None], g, mode="bilinear", padding_mode="zeros",
                                            align_corners=True)
        return e.view(shp)

    def crosswind(self, origin, axis, length, radius, years):
        """Mean flow (units of c, sky axes) across a jet's axis over its outer length, per year in years."""
        out = []
        G4 = self.vx[0].shape[-1] if self.vx else 0
        if G4 == 0:
            return np.zeros((len(years), 3))
        cell4 = self.dx * self.G / G4
        idx = (np.arange(G4) - (G4 - 1) / 2) * cell4
        Z, Y, X = np.meshgrid(idx, idx, idx, indexing="ij")
        P = np.stack([X, Y, Z], -1) + self.c0
        q = P - origin
        s = q @ axis
        d = np.sqrt(np.maximum((q ** 2).sum(-1) - s ** 2, 0))
        sel = (s > 0) & (s < length) & (d < max(radius, 1.5 * cell4))
        if not sel.any():
            return np.zeros((len(years), 3))
        for y in years:
            k = int(np.clip(round((y - self.t_first) / self.ds) - 1, 0, len(self.vx) - 1))
            v = self.vx[k][:, sel].mean(1)
            out.append(v - (v @ axis) * axis)
        return np.array(out)
