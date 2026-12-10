"""3D jet simulations (pipeline/sim/hydro3d.py) placed inside a pulsar wind nebula sky.

Each outer jet of a nebula can be a 3D hydrodynamic simulation instead of a drawn shape:
    free      the jet runs out through the rough nebula gas; it wanders (nozzle sway), kinks, grows
              Kelvin-Helmholtz vortices at its edges and frays
    confined  the jet runs into dense gas a short way out (PSR B1509-58 and RCW 89): it splits, turns
              back, and shocks and heats the gas it hits (thermal X-rays)

Geometry. The box's x axis is the jet's 3D direction (the spin axis, on that jet's side). The nozzle
sits where the drawn inner jet ends. Box size is set by the jet itself:
    cell size   the jet radius spans 5 cells (needed to resolve the shear layer)
    length      the outer jet's length (free), or the wall distance / 0.4 (confined)
    cells       128 to 384 along x; the box is 1/3 (free) or 1/2 (confined) as wide
The cloud face (confined) is tilted by a random contact angle (0-60 deg).

Time. The jet enters at v_j code units (cells per code time). Physically it moves at beta_j c, i.e.
px_per_yr(beta_j c) / cell_px cells per year, so one year is
    yr_code = px_per_yr(beta_j c, d) / cell_px / v_j
code time. The sim starts with the jet already running through its channel (a jet that has been on
for centuries has cleared its path), settles, then records one snapshot per year across 1999-2028.
Each snapshot is projected onto the sky (line-of-sight sum, X-rays are optically thin) as one
synchrotron image and one image per thermal temperature bin; frames in between are blended.

Brightness. The sky sets the mean totals (the drawn jet's flux, the clumps' share); around that, bursts
and fades are the sim's own. Not included: relativistic beaming and light-travel delays across the box
(the sim is Newtonian), and ordered magnetic field (B^2 is taken proportional to gas pressure).
"""
from __future__ import annotations

import os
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


MIN_CELL_PX = 0.25
MAX_CROSS_PER_YR = 0.5


def _r32(x, lo, hi):
    return int(np.clip(int(np.ceil(x / 32.0)) * 32, lo, hi))


class SimJet:
    def __init__(self, sky, rng, j, mode="free", verbose=False, r_cells=5.0, max_nx=256, flow=None):
        t0 = time.time()
        U = rng.uniform
        side = j["side"]
        a1 = j["inner"][1]
        sin_i = max(np.sin(sky.inc), 0.2)
        self.mode = mode
        if mode == "confined":
            # Light jet into dense gas (B1509 into RCW 89).
            self.eta = float(np.exp(U(np.log(0.02), np.log(0.2))))
            self.mach = U(3.0, 8.0)
        else:
            # Real outer jets stay narrow (Vela: ~7" wide over ~100") because the wound-up field's hoop stress
            # pinches them. This solver has no field: a jet with density ratio ~1 and Mach ~2 (what the pair
            # plasma alone suggests) flaps and spreads to fill its box within ~1.5 crossings. A stiffer jet
            # stands in for the magnetic pinch: density ratio 2-10, Mach 4-10, nozzle swing <= 3 deg. Measured
            # spread: rms width ~2-3 jet radii after 3 crossings (density 0.7 / Mach 2 / 5 deg: ~4x more).
            # Density ratio 2-4 (was 2-10): with driven turbulence a jet's sideways push scales as 1/eta, and
            # eta ~10 jets stayed rods (B1509:0). 2-4: wander +15%, width unchanged (PHYSICS.md 20).
            e0, e1 = (float(v) for v in os.environ.get("SIM_JET_ETA", "2,4").split(","))  # scan hook
            m0, m1 = (float(v) for v in os.environ.get("SIM_JET_MACH", "4,10").split(","))  # scan hook
            self.eta = float(np.exp(U(np.log(e0), np.log(e1))))
            self.mach = U(m0, m1)
        r_px = 0.5 * j["width"]
        if mode == "confined":
            dist = 0.4
            d_w = sky.wall.d if sky.wall is not None else a1 + 0.3 * j["L"]
            len3d = max(d_w - a1, 8.0) / sin_i / dist
            spec = dict(angle=U(0.0, 60.0), dist=dist, chi=float(np.exp(U(np.log(10), np.log(100)))),
                        sway_deg=3.0, T_sway_x=0.3)
            wide = 2
        else:
            dist = 1.0
            len3d = 1.1 * j["L"] / sin_i
            spec = dict(angle="free", dist=1.0, chi=1.0,
                        sway_deg=float(min(np.degrees(j["cone"]), float(os.environ.get("SIM_JET_SWAYCAP", "3")))),
                        T_sway_x=U(0.3, 1.0) * float(os.environ.get("SIM_JET_TSWAY", "1")),
                        flick=float(os.environ.get("SIM_JET_FLICK", "0.05")))  # scan hooks
            # Box 4.5x longer than wide (was 3x), cells capped at 256 along the jet (was 384): measured on the
            # Vela 500/501 jets (PHYSICS.md 17), the jets' sky images change 3-5x less than between two random
            # seeds; length, width and peak stay inside the seed-to-seed spread (width +5-9%). Build 83 -> 24 s.
            wide = float(os.environ.get("SIM_JET_WIDE", "4.5"))  # scan hook
        # Cells no finer than 1/4 sky pixel: Chandra's blur is ~1 px, finer cells only cost time.
        max_nx = int(os.environ.get("SIM_JET_MAXNX", max_nx))  # scan hook
        nx = _r32(len3d / max(r_px / r_cells, MIN_CELL_PX), 128, max_nx)
        ny = nz = _r32(nx / wide, 64, 192)
        self.cell_px = len3d / nx
        r_jet = float(np.clip(r_px / self.cell_px, 3.0, 8.0))
        spec.update(seed=int(rng.integers(1 << 30)), eta=self.eta, mach=self.mach, r_jet=r_jet,
                    channel=max(dist - 3 * r_jet / nx, 0.0) if mode == "confined" else float(os.environ.get("SIM_JET_CHANNEL", "0.95")))
        self.spec, self.shape = spec, (nx, ny, nz)
        # Box axes in sky coordinates (x, y on the sky, z toward us).
        ex = sky.a3 * side
        tmp = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ey = np.cross(ex, tmp)
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        self.axes = np.stack([ex, ey, ez])
        self.origin = ex * (a1 / sin_i)
        # The nebula's edge. The jet box used to hold nebula gas everywhere, so a jet never met the contact
        # discontinuity with the ejecta. 2D MHD jets drill through it, 3D ones mostly dissolve before it (Porth
        # et al. 2013), and a jet that does reach it can stall and light it up (RCW 89: Del Zanna et al. 2006).
        # Now the box holds the ejecta share from the nebula flow's starting shell, at its density contrast.
        spec["env"] = None
        if flow is not None and getattr(flow, "ej", None) is not None and os.environ.get("SIM_JET_EDGE", "0") == "1":
            dev = torch.device("cuda")
            ax = torch.tensor(np.stack([ex, ey, ez]), dtype=torch.float32, device=dev)
            cx = (torch.arange(nx, device=dev, dtype=torch.float32) + 0.5) * self.cell_px
            cy = (torch.arange(ny, device=dev, dtype=torch.float32) - ny / 2 + 0.5) * self.cell_px
            cz = (torch.arange(nz, device=dev, dtype=torch.float32) - nz / 2 + 0.5) * self.cell_px
            Z, Y, X = torch.meshgrid(cz, cy, cx, indexing="ij")
            P = torch.tensor(self.origin, dtype=torch.float32, device=dev) + X[..., None] * ax[0] + Y[..., None] * ax[1] + Z[..., None] * ax[2]
            ej = flow.ejecta_at(P)
            self.edge_frac = float((ej > 0.5).float().mean())
            on_axis = ej[nz // 2, ny // 2]
            hit = torch.nonzero(on_axis > 0.5)
            self.edge_x = float(hit[0, 0]) / nx if len(hit) else None  # where the axis meets the ejecta, box units
            if self.edge_frac > 0:
                spec["env"] = (ej, flow.chi)
        sim = build_one(spec, nx, ny, nz)
        spec["env"] = None  # do not keep the field
        v_j = float(sim.jet["v_j"][0])
        self.yr_code = px_per_yr(j["beta"] * C_KMS, sky.d) / self.cell_px / v_j
        # Nearby fast jets cross their box several times a year; following that for 36 years costs ~1e5
        # steps. Cap a sky year at half a box crossing. Above the cap the jet changes more slowly than in
        # reality (yr_code_true / yr_code times); yearly snapshots could not follow it anyway.
        self.yr_code_true = self.yr_code
        self.yr_code = min(self.yr_code, MAX_CROSS_PER_YR * nx / v_j)
        if mode == "confined":
            head = v_j / (1 + 1 / np.sqrt(self.eta))
            t_dev = 0.6 * nx / head  # the splash against the cloud develops
        else:
            t_dev = 2.5 * nx / v_j  # sway and edge vortices travel down the jet and grow
        sim.capture(8)
        # Burn-off along a free jet: X-ray electrons cool, so jet material fades on a flow length. Without
        # it, old jet gas carried back in the cocoon fills the box and the whole box glows. Old jet gas is
        # part of the haze, not the jet. The tracer s decays as exp(-t / tau), tau = 0.7-2 box crossings.
        # (Confined jets keep s: their splash is fed fresh within a fraction of a crossing.)
        self.tau = U(0.7, 2.0) * nx / v_j if mode == "free" else None
        tau = self.tau
        # Crosswind from the nebula's coarse flow (pipeline/sim/nebflow.py): the flow across this jet's
        # axis, averaged over its outer length, per year. In box units a crosswind v_c (units of c) is
        # v_c / beta_j * v_j. The ambient gas (not jet, tracer s < 1/2) is relaxed toward it over a third of
        # a crossing, so the whole box drifts sideways and the jet bends in it.
        self.vcross = None
        if flow is not None:
            vc = flow.crosswind(self.origin, ex, len3d, 2 * r_px, np.arange(Y0 - 3, Y1 + 1e-6))
            self.vcross = np.stack([vc @ ey, vc @ ez], -1) / j["beta"] * v_j  # (years, 2) box y, z
        T_rel = 0.33 * nx / v_j
        # Turbulent nebula flow. The ambient gas is relaxed toward the crosswind plus a driven turbulent
        # velocity field: eddies the size of the box width and smaller (Kolmogorov), rms f_turb x the jet
        # speed, each pattern turning over in one eddy crossing (box width / rms). The jet (tracer s > 1/2) is
        # never forced: it is pushed and bent only through pressure and shear, so bends, kinks and fraying are
        # the sim's own. PWN interiors are turbulent at a sizeable fraction of the jet speed in 3D MHD
        # (Porth et al. 2014); the fraction here is a scan value.
        self.f_turb = float(os.environ.get("SIM_JET_TURB", "0.25")) if mode == "free" else 0.0
        # Confined jets get none: their light, fast jet makes 0.25 v_j supersonic, and on B1509 it shredded the
        # jet and its splash on RCW 89 (user review, 2026-12-08).
        turb = None
        if self.f_turb > 0:
            gt = torch.Generator(device="cuda").manual_seed(int(spec["seed"]) + 17)
            A = [h3.grf3(gt, (nz, ny, nx), kmin=1.5) for _ in range(6)]
            v_rms = self.f_turb * v_j
            v_t = v_rms / np.sqrt(3)  # per component
            T_eddy = ny / max(v_rms, 1e-6)
            turb = (A, v_t, T_eddy)
        chunk = 0.1 * (tau if tau is not None else nx / v_j)
        yrs_vc = np.arange(Y0 - 3, Y1 + 1e-6)

        def wind(t_a, t_b):
            if self.vcross is None and turb is None:
                return
            tgt = (0.0, 0.0)
            if self.vcross is not None:
                yr = Y0 + (0.5 * (t_a + t_b) - t_dev) / self.yr_code
                k = int(np.clip(np.searchsorted(yrs_vc, yr), 0, len(yrs_vc) - 1))
                tgt = self.vcross[k]
            Uc = sim.U
            r = Uc[0].clamp(min=1e-6)
            # Ambient nebula gas only: not the jet (tracer s), not ejecta or cloud (tracer c).
            amb = ((Uc[5] / r < 0.5) & (Uc[6] / r < 0.5)).float() * (1 - float(np.exp(-(t_b - t_a) / T_rel)))
            ke0 = 0.5 * (Uc[1] ** 2 + Uc[2] ** 2 + Uc[3] ** 2) / r
            if turb is None:
                for c, v in ((2, tgt[0]), (3, tgt[1])):
                    Uc[c].add_(amb * (r * float(v) - Uc[c]))
            else:
                A, v_t, T_eddy = turb
                ph = 0.5 * np.pi * (0.5 * (t_a + t_b)) / T_eddy
                ca, sa = float(np.cos(ph)), float(np.sin(ph))
                for c, v0 in ((1, 0.0), (2, tgt[0]), (3, tgt[1])):
                    vt = float(v0) + v_t * (ca * A[c - 1] + sa * A[c + 2])
                    Uc[c].add_(amb * (r * vt - Uc[c]))
            Uc[4].add_(0.5 * (Uc[1] ** 2 + Uc[2] ** 2 + Uc[3] ** 2) / r - ke0)

        def adv(t_end):
            if tau is None and self.vcross is None and turb is None:
                sim.advance(t_end)
                return
            # Sim time is float32 (~3e-5 resolution at t ~ 300): stop within a relative 1e-5, and never
            # loop on a chunk that made no progress.
            while float(sim.t[0]) < t_end * (1 - 1e-5):
                t_a, sm = torch.stack([sim.t[0], sim.smax[0]]).tolist()
                tgt = min(t_end, t_a + chunk)
                # Whole 8-step graphs that fit before tgt run without end checks (each check let ~4 empty
                # dt = 0 steps run); the last piece before t_end, a snapshot time, stops exactly.
                K = int(0.9 * (tgt - t_a) * sm / sim.cfl) // sim.per_graph
                if tgt < t_end and K >= 1:
                    sim.t_stop.fill_(3e38)
                    for _ in range(K):
                        sim.update_window(sim.per_graph)
                        sim.graph.replay()
                    sim.steps += K * sim.per_graph
                else:
                    sim.advance(tgt, check_every=8)
                t_b = float(sim.t[0])
                if t_b <= t_a:
                    break
                wind(t_a, t_b)
                if tau is not None:
                    f = float(np.exp(-(t_b - t_a) / tau))
                    for b in sim.Ub:
                        b[5].mul_(f)
        adv(t_dev)
        years = np.arange(Y0, Y1 + 1e-6, 1.0)
        self.years = years
        imgs = []
        for y in years:
            adv(t_dev + (y - Y0) * self.yr_code)
            imgs.append(self._project(sim.prim()[:, 0], nx, ny, nz))
        imgs = torch.stack(imgs)  # (T, 1 + nbins, H, W)
        # Unit mean total over the years for synchrotron, and for all thermal bins together (keeps the
        # temperature mix); the sky sets the absolute flux.
        tot_s = imgs[:, 0].sum((-1, -2)).mean().clamp(min=1e-30)
        tot_t = imgs[:, 1:].sum((-1, -2, -3)).mean()
        self.has_th = bool(tot_t > 0) and mode == "confined"
        imgs[:, 0] /= tot_s
        imgs[:, 1:] /= tot_t.clamp(min=1e-30)
        peak = imgs.amax(0).sum(0)
        self.keep = (peak > 1e-5 * peak.max()).flatten().cpu().numpy()
        self.imgs = imgs.flatten(2)[:, :, torch.as_tensor(self.keep, device=imgs.device)].cpu().numpy()
        self.info = dict(mode=mode, shape=self.shape, eta=round(self.eta, 3), mach=round(self.mach, 2),
                         cell_px=round(self.cell_px, 3), r_jet=round(r_jet, 1), yr_code=round(self.yr_code, 3), slow=round(self.yr_code_true / self.yr_code, 2),
                         t_dev=round(float(t_dev), 1), vcross=None if self.vcross is None else round(float(np.abs(self.vcross).max() / v_j), 4), tau=None if tau is None else round(float(tau), 1), steps=sim.steps, seconds=round(time.time() - t0, 1),
                         edge_x=getattr(self, "edge_x", None), edge_frac=round(getattr(self, "edge_frac", 0.0), 3))
        if verbose:
            print("SimJet", self.info, flush=True)
        del sim
        torch.cuda.empty_cache()

    def _project(self, W, nx, ny, nz):
        """Emission cubes to a sky image grid (spacing g pixels) by line-of-sight sum."""
        sync, therm = h3.emission(W, kT_bins=h3.KT_BINS)
        cubes = torch.cat([sync[None], therm])
        dev = W.device

        def ramp(n, w):
            i = torch.arange(n, device=dev, dtype=torch.float32)
            return torch.clamp(torch.minimum(i, n - 1 - i) / w, 0, 1) ** 2
        # Soft taper near the box sides and far end, so no box outline shows on the sky.
        tz, ty = ramp(nz, 0.15 * nz), ramp(ny, 0.15 * ny)
        tx = torch.clamp((nx - 1 - torch.arange(nx, device=dev, dtype=torch.float32)) / (0.1 * nx), 0, 1) ** 2
        cubes = cubes * tz[:, None, None] * ty[None, :, None] * tx[None, None, :]
        C = cubes.shape[0]
        z, y, x = torch.meshgrid(torch.arange(nz, device=dev, dtype=torch.float32) - nz / 2,
                                 torch.arange(ny, device=dev, dtype=torch.float32) - ny / 2,
                                 torch.arange(nx, device=dev, dtype=torch.float32), indexing="ij")
        A = torch.tensor(self.axes, dtype=torch.float32, device=dev) * self.cell_px
        o = torch.tensor(self.origin, dtype=torch.float32, device=dev)
        sx = o[0] + x * A[0, 0] + y * A[1, 0] + z * A[2, 0]
        sy = o[1] + x * A[0, 1] + y * A[1, 1] + z * A[2, 1]
        if not hasattr(self, "grid"):
            g = max(1.0, 0.7 * self.cell_px)
            x0, x1 = float(sx.min()) - 2 * g, float(sx.max()) + 2 * g
            y0, y1 = float(sy.min()) - 2 * g, float(sy.max()) + 2 * g
            self.grid = (x0, y0, g, int((y1 - y0) / g) + 1, int((x1 - x0) / g) + 1)
        x0, y0, g, H_, W_ = self.grid
        fx, fy = (sx - x0) / g, (sy - y0) / g
        ix, iy = fx.floor(), fy.floor()
        wx, wy = fx - ix, fy - iy
        img = torch.zeros((C, H_ * W_), device=dev)
        vals = cubes.reshape(C, -1)
        for dx, dy, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
            jx, jy = (ix + dx).long().clamp(0, W_ - 1), (iy + dy).long().clamp(0, H_ - 1)
            img.index_add_(1, (jy * W_ + jx).flatten(), vals * w.flatten()[None])
        return img.view(C, H_, W_)

    def frame(self, t):
        """Weights at year t: (1 + nbins, kept points), linear between yearly snapshots."""
        s = float(np.clip(t, self.years[0], self.years[-1]))
        k = min(int(np.searchsorted(self.years, s, side="right") - 1), len(self.years) - 2)
        f = (s - self.years[k]) / (self.years[k + 1] - self.years[k])
        return (1 - f) * self.imgs[k] + f * self.imgs[k + 1]

    def points(self, t):
        """Sky positions (pixels from the pulsar), weights per component, and grid spacing."""
        x0, y0, g, H_, W_ = self.grid
        if not hasattr(self, "_xy"):
            yy, xx = np.mgrid[0:H_, 0:W_]
            self._xy = ((x0 + xx * g).ravel()[self.keep], (y0 + yy * g).ravel()[self.keep])
        return self._xy[0], self._xy[1], self.frame(t), g


def build_one(spec, nx, ny, nz):
    """The scene, run by the fused one-kernel solver (pipeline/sim/hydro3d_fused.py, ~1.6x faster)."""
    from pipeline.sim import hydro3d_fused as hf
    h3.SCENES["_custom"] = dict(angle=spec["angle"], dist=spec["dist"], chi=spec["chi"])
    return hf.from_sim(h3.build([dict(spec, name="_custom")], nx, ny, nz))
