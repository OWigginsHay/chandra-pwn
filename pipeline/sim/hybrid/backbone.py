"""Hybrid system 1: the physics backbone. One 3D MHD run of a young pulsar wind nebula. Prototype.

Setup (code units; box [-1, 1]^3, spin axis along z; wind speed 1 = c):
    wind      inside r_inj: cold radial wind, speed 1, energy flux F(theta) ~ sin^2 theta + b (Porth et al. 2014
              use the same latitude law), toroidal field B_phi^2 = sigma rho v^2 with the sign flipping across the
              equator and dying out in a striped band |theta - pi/2| < ~0.15 (dissipated stripes; Del Zanna
              et al. 2004, Porth et al. 2013). Reset every step.
    nebula    r < R_n: hot old pair plasma, pressure p_n, sound speed ~0.4, weak toroidal field (beta ~ 20).
              Its electrons are old (cooling tracer large): radio-bright, X-ray dark.
    ejecta    r > R_n: density chi x nebula, same pressure, homologous expansion v = v_ej r / R_n.
Nothing about torus, jets, wisps or kinks is put in: they have to come out of the flow.

Tracers (passive, per unit mass):
    s_w       wind material share (1 = pulsar wind, 0 = ejecta)
    tau       integral of B^2 dt along the flow since the electrons left the termination shock (0 in the wind).
              Synchrotron cooling is applied in the renderer from tau, so its strength is a render-time choice.

Output: data/hybrid/<name>/cube_###.npy, float16 (10, n, n, n): p, vx, vy, vz, Bx, By, Bz, s_w, tau, rho,
plus meta.json. Usage: python -m pipeline.sim.hybrid.backbone --n 128 --name crab-proto
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.sim.hybrid.mhd import MHD, NB

OUT = Path(__file__).resolve().parents[3] / "data" / "hybrid"
TAU_OLD = 1e3


def setup(n=128, R_n=0.5, r_inj_cells=4.0, R_ts=0.15, sigma=0.05, b_lat=0.03, stripe=0.15, p_n=1.0, cs_n=0.4,
          chi=100.0, v_ej=0.005, beta_n=20.0, tilt_deg=0.0, tilt_az_deg=0.0, breg=0, world=None, diss=0, half=1.0, rel=0, gamma_w=5.0, p_ej=1.0, dev="cuda"):
    """rel=1: special-relativistic MHD (c = 1, the old wind speed). The wind moves at Lorentz factor gamma_w with the
    same momentum flux A F(theta) / r^2 and the same sigma (so B_lab is unchanged). Code units are unchanged.
    world (optional dict) puts the nebula in a messy, random surrounding, all in the same solver (GOALS.md):
        seed        random seed for the fields below
        neb_off     (3,) nebula centre relative to the pulsar, code units (the pulsar sits off-centre)
        clump_ln    std of ln(density) of the ejecta (clumps and filaments); clump_slope power index; clump_kmin
        grad        ln(density) gradient of the ejecta along rs_dir (lopsided surroundings)
        p_asym      reverse-shock push: ejecta pressure p_n (1 + p_asym rhat.rs_dir) outside the nebula
        kick        (3,) bulk velocity of all gas outside the nebula (the pulsar moves through it)
        clouds      list of (centre (3,), radius, density contrast): cold dense clouds in pressure balance
    p_ej: ejecta pressure / p_n (1 = pressure balance, the old default). A newborn start is a small R_n with cold
    ejecta (p_ej << 1): the wind then inflates the nebula and sweeps up a shell (birth.py --newborn).
    Placements are inputs. What the flow does with them is the result."""
    dx = 2.0 * half / n  # half: box half-width (1 = whole nebula; < 1 = a nested fine grid, nest.py)
    c = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * dx - half
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    r = torch.sqrt(x * x + y * y + z * z).clamp(min=1e-6)
    # Spin axis a: z by default; tilt_deg away from z toward azimuth tilt_az_deg, to test grid-alignment artifacts.
    t, az = np.radians(tilt_deg), np.radians(tilt_az_deg)
    ax, ay, az_ = float(np.sin(t) * np.cos(az)), float(np.sin(t) * np.sin(az)), float(np.cos(t))
    cx, cy, cz = ay * z - az_ * y, az_ * x - ax * z, ax * y - ay * x  # a x r, along phi
    varpi = torch.sqrt(cx * cx + cy * cy + cz * cz).clamp(min=1e-6)
    cth = (ax * x + ay * y + az_ * z) / r
    sin2 = 1 - cth ** 2
    phx, phy, phz = cx / varpi, cy / varpi, cz / varpi
    g = torch.tanh(cth / stripe)  # toroidal field sign and striped-zone dissipation
    gam = 4 / 3
    rho_n = gam * p_n / cs_n ** 2
    # Wind: ram pressure A F(theta) / r^2 equals p_n at R_ts on the equator.
    A = p_n * R_ts ** 2 / (1 + b_lat)
    r_inj = r_inj_cells * dx
    W = torch.zeros((NB + 2 + (1 if diss else 0) + (1 if diss == 2 else 0), n, n, n), device=dev)
    wd = world or {}
    off = [float(v) for v in wd.get("neb_off", (0.0, 0.0, 0.0))]
    rn = torch.sqrt((x - off[0]) ** 2 + (y - off[1]) ** 2 + (z - off[2]) ** 2)
    neb = (rn < R_n).float()
    ej = 1 - neb
    lnrho = torch.zeros_like(r)
    if wd.get("clump_ln", 0) > 0:
        lnrho += wd["clump_ln"] * _grf(n, wd.get("clump_slope", 11 / 3), wd.get("clump_kmin", 2.0), wd.get("seed", 0), dev)
    d = [float(v) for v in wd.get("rs_dir", (1.0, 0.0, 0.0))]
    rhat_d = (x * d[0] + y * d[1] + z * d[2]) / r
    if wd.get("grad", 0):
        lnrho += wd["grad"] * (x * d[0] + y * d[1] + z * d[2])
    W[0] = rho_n * (neb + chi * torch.exp(lnrho) * ej)
    vr = v_ej * r / R_n * ej
    kick = [float(v) for v in wd.get("kick", (0.0, 0.0, 0.0))]
    W[1], W[2], W[3] = vr * x / r + kick[0] * ej, vr * y / r + kick[1] * ej, vr * z / r + kick[2] * ej
    W[4] = p_n * (1 + wd.get("p_asym", 0.0) * rhat_d * ej) * (neb + p_ej * ej)
    for (cc, rc, con) in wd.get("clouds", []):
        dc = torch.sqrt((x - cc[0]) ** 2 + (y - cc[1]) ** 2 + (z - cc[2]) ** 2)
        f = 0.5 * (1 - torch.tanh((dc - rc) / (1.5 * dx))) * ej  # soft edge, 1.5 cells
        W[0] = W[0] * (1 + (con - 1) * f)
        W[1], W[2], W[3] = W[1] * (1 - f), W[2] * (1 - f), W[3] * (1 - f)  # clouds sit still
    Bn = np.sqrt(2 * p_n / beta_n) * g * neb
    if breg:  # axis-regular nebula field: B ~ sin(theta), same mean B^2 (<sin^2> = 2/3)
        Bn = Bn * np.sqrt(1.5) * varpi / r
    W[5], W[6], W[7] = Bn * phx, Bn * phy, Bn * phz
    W[NB] = neb
    W[NB + 1] = TAU_OLD * neb
    wind = r < r_inj
    rw = r.clamp(min=0.5 * dx)
    vw = float(np.sqrt(1 - 1 / gamma_w ** 2)) if rel else 1.0
    rho_w = A * (sin2 + b_lat) / rw ** 2 / ((gamma_w * vw) ** 2 if rel else 1.0)  # rest density: rho g^2 v^2 = ram
    Bw = torch.sqrt(sigma * rho_w) * g
    if breg:  # axis-regular wind field B = C T sin(theta) / r, same total Poynting flux (agent derivation)
        Bw = 1.02425150 * float(np.sqrt(sigma * A)) * g * (varpi / rw) / rw
    Ww = torch.zeros_like(W)
    Ww[0] = rho_w
    Ww[1], Ww[2], Ww[3] = vw * x / rw, vw * y / rw, vw * z / rw
    # Cold wind. Relativistic: p / rho sets the enthalpy and a warm wind accelerates past gamma_w, so keep
    # p / rho_w = 1e-3 (just above the pressure floor where the polar wind is thin).
    Ww[4] = (1e-3 * rho_w).clamp(min=2e-5 * p_n) if rel else 1e-3 * p_n
    Ww[5], Ww[6], Ww[7] = Bw * phx, Bw * phy, Bw * phz
    Ww[NB] = 1.0
    if diss:  # adiabatic entropy tracer s_a = p / rho^gam (particle energisation rule)
        Ww[-1] = Ww[4] / Ww[0].clamp(min=1e-30) ** gam  # last row; with diss=2, row NB+2 is the radiating
        # share f: 0 in the unshocked wind (cold), 1 in the starting nebula
    if diss:
        W[-1] = W[4] / W[0] ** gam
    if diss == 2:
        W[NB + 2] = W[NB]
    W = torch.where(wind[None], Ww, W)
    info = dict(n=n, dx=dx, R_n=R_n, r_inj=r_inj, R_ts=R_ts, sigma=sigma, b_lat=b_lat, stripe=stripe, p_n=p_n,
                rho_n=rho_n, chi=chi, v_ej=v_ej, beta_n=beta_n, A=A, gam=gam, tilt_deg=tilt_deg,
                tilt_az_deg=tilt_az_deg, axis=[ax, ay, az_], breg=breg, world=_jsonable(wd), diss=diss, half=half,
                rel=rel, gamma_w=gamma_w if rel else None, p_ej=p_ej)
    return W, Ww, wind, info


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def _grf(n, slope, kmin, seed, dev):
    """Gaussian random field on the n^3 grid, power spectrum k^-slope above kmin (box wavenumbers), unit std."""
    g = torch.Generator().manual_seed(int(seed))
    F = torch.fft.rfftn(torch.randn((n, n, n), generator=g).to(dev))
    k1 = torch.fft.fftfreq(n, device=dev) * n
    k3 = torch.fft.rfftfreq(n, device=dev) * n
    K = torch.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + k3[None, None, :] ** 2)
    amp = torch.where(K >= kmin, K.clamp(min=1e-6) ** (-slope / 2), torch.zeros_like(K))
    f = torch.fft.irfftn(F * amp, s=(n, n, n))
    return (f - f.mean()) / f.std()


CFL = 0.3  # time step / (dx / max signal speed); fastgen tests 0.4 (2026-12-09)


def make_sim(fast=True, vlim=0, wsm=0.0, ptot=0, hlld=0, **kw):
    if fast:
        from pipeline.sim.hybrid.mhd import prim2cons
        from pipeline.sim.hybrid.mhd_cuda import MHDFast
        from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons
        W, Ww, wind, info = setup(**kw)
        rel = kw.get("rel", 0)
        Uw = (rel_prim2cons if rel else prim2cons)(Ww, info["gam"])
        sim = MHDFast(W, info["dx"], gam=info["gam"], cfl=CFL, rho_floor=1e-4 * info["rho_n"], p_floor=1e-5 * info["p_n"],
                      wind=(Uw, info["r_inj"], -info["half"]), cool_idx=NB + 1, vlim=vlim, wsm=wsm, ptot=ptot,
                      hlld=hlld, diss=kw.get("diss", 0), rel=rel)
        return sim, info
    W, Ww, wind, info = setup(**kw)
    sim = MHD(W, info["dx"], gam=info["gam"], cfl=0.3, rho_floor=1e-4 * info["rho_n"], p_floor=1e-5 * info["p_n"])
    from pipeline.sim.hybrid.mhd import prim2cons
    Uw = prim2cons(Ww, info["gam"])
    m = wind[None].float()

    def inject(s, dt):
        s.U = s.U * (1 - m) + Uw * m  # the wind is reset inside r_inj

    def cool(s, dt):
        B2 = (s.U[5:8] ** 2).sum(0)
        s.U[NB + 1] += s.U[0] * B2 * dt  # rho tau gains rho B^2 dt
        if info.get("diss"):  # same rule as diss_age in mhd_cuda.py
            U, g = s.U, info["gam"]
            r = U[0].clamp(min=s.rho_floor)
            p = ((g - 1) * (U[4] - 0.5 * (U[1:4] ** 2).sum(0) / r - 0.5 * B2)).clamp(min=s.p_floor)
            rg = r ** g
            sv, sa = p / rg, U[-1] / r
            pa = (sa * rg).clamp(min=0)
            if info["diss"] == 2:
                from pipeline.sim.hybrid.mhd_cuda import DISS_PAR
                sig = 0.5 * B2 * (g - 1) / (g * p)
                c2 = (U[1:4] * U[5:8]).sum(0) ** 2 / ((U[1:4] ** 2).sum(0) * B2).clamp(min=1e-30)
                eta = torch.maximum(torch.exp(-sig / DISS_PAR[0]), (c2 > 0.687).float() * DISS_PAR[1])
                if len(DISS_PAR) > 3 and DISS_PAR[3] > 1:  # strong-jump selection, as in mhd_cuda
                    vm = torch.maximum((U[1:4] ** 2).sum(0).sqrt() / r, (g * p / r).sqrt())
                    lnJ = torch.log(sv / sa.clamp(min=1e-30)) * 3 * info["dx"] / (vm.clamp(min=0.05) * dt)
                    wj = (lnJ / np.log(DISS_PAR[3]) - 1).clamp(0, 1)
                    eta = eta * (wj + (1 - wj) * (DISS_PAR[4] if len(DISS_PAR) > 4 else 0.0))
                ex = U[NB + 2] / r * pa
                add = eta * (U[NB] / r).clamp(0, 1) * (p - pa)
                new = torch.where(ex + add > 0, U[NB + 1] * ex / (ex + add).clamp(min=1e-30), U[NB + 1])
                U[NB + 2] = torch.where(sv > sa, r * (ex + add) / p, U[NB + 2])
            else:
                new = U[NB + 1] * pa / p
            U[NB + 1] = torch.where(sv > sa, new, U[NB + 1])
            U[-1] = r * sv

    sim.sources = [cool, inject]
    return sim, info


def state(sim):
    """Render fields (10, n, n, n) on the device: p, v, B, s_w, tau, rho."""
    W = sim.W()
    f = [W[NB + 2]] if W.shape[0] == NB + 4 else []  # radiating share (diss=2)
    return torch.stack([W[4], W[1], W[2], W[3], W[5], W[6], W[7], W[NB], W[NB + 1], W[0]] + f)


def save_state(sim, path):
    """Full float32 solver state: a history can be branched or tested from here (quick.py)."""
    U = sim.U_full() if hasattr(sim, "U_full") else sim.U  # always all NV fields on disk
    torch.save(dict(U=U.cpu(), t=sim.t, steps=sim.steps, smax=sim.smax_host, rel=getattr(sim, "rel", 0)), path)


def load_state(sim, path):
    S = torch.load(path)
    U = S["U"]  # copied straight from host memory: no temporary full array on the device
    if getattr(sim, "cpack", False):  # packed conserved storage: B and psi go to the primitives
        assert U.shape[0] == sim.nv and S.get("rel", 0), "packed storage loads full relativistic states only"
        sim.set_U_full(U)
        sim.t, sim.steps, sim.smax_host = S["t"], S["steps"], S["smax"]
        sim.refresh()
        return sim
    sim.U[:U.shape[0]].copy_(U)
    if U.shape[0] == NB + 2 and sim.U.shape[0] == NB + 4:  # radiating share starts as the wind material
        sim.U[NB + 2] = U[NB]
    if U.shape[0] == NB + 2 and sim.U.shape[0] >= NB + 3:  # branch an old state with the energisation rule on:
        r = U[0].clamp(min=sim.rho_floor)                  # start the adiabatic entropy at the current entropy
        p = ((sim.gam - 1) * (U[4] - 0.5 * (U[1:4] ** 2).sum(0) / r - 0.5 * (U[5:8] ** 2).sum(0))).clamp(min=sim.p_floor)
        sim.U[-1] = p / r ** (sim.gam - 1)
    sim.t, sim.steps, sim.smax_host = S["t"], S["steps"], S["smax"]
    if getattr(sim, "rel", 0) and not S.get("rel", 0):  # branch a Newtonian state into relativistic MHD:
        from pipeline.sim.hybrid.mhd import cons2prim     # same primitives, |v| capped at 0.99 (the wind region
        from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons  # is reset by the injection anyway)
        W = cons2prim(sim.U, sim.gam, sim.rho_floor, sim.p_floor)
        v = W[1:4].norm(dim=0, keepdim=True)
        W[1:4] *= (0.99 / v.clamp(min=0.99)).clamp(max=1.0)
        sim.U.copy_(rel_prim2cons(W, sim.gam))
        sim.Wb = W.contiguous()
        sim.smax_host = 1.0
        sim._w_stale = False
        return sim
    sim._w_stale = True
    if getattr(sim, "rel", 0):
        sim.refresh()
    return sim


def snapshot(sim):
    return state(sim).half().cpu().numpy()


def run(name, n=128, t_spin=12.0, t_rec=10.0, dt_rec=0.32, log_every=200, wsm=0.0, ptot=0, hlld=0, keep_every=1,
        memory=None, store="f16", frame_dt=None, on_frame=None, checkpoint=False, nest=None, nest_rinj=None, two_way=False, nest_n=None, pert=None,
        spin_n=None, nest_settle=0.0, **kw):
    """keep_every: write every k-th cube to disk (the SATA SSDs here sustain only ~10-40 MB/s, measured
    2026-12-09). memory: a dict that receives every cube in RAM, {k: array}, for rendering without the disk.
    store: "f16" (cube_###.npy) or "q8" (cube_###.npz, 8-bit, render.save_q).
    on_frame(sim, t_since_spin_up, info) is called every frame_dt during recording, to render frames live.
    nest: list of half-widths of nested fine levels (nest.py), switched on when recording starts (the spin-up runs
    on the coarse grid only). Frames see all levels through sim._levels(); stored cubes are the coarse grid."""
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    with torch.no_grad():
        t0 = time.time()
        sim, info = make_sim(n=n, wsm=wsm, ptot=ptot, hlld=hlld, **kw)
        info["wsm"], info["ptot"], info["hlld"] = wsm, ptot, hlld
        if spin_n and spin_n < n and t_spin > 0:
            # Spin-up on a coarse grid (2026-12-09, fastgen): the first t_spin is only there to fill the nebula, and at
            # half resolution it costs 1/16. The spun state is then interpolated (trilinear, primitives) onto the full
            # grid. The fine grid's own random world is replaced by the coarse one (same seed, coarser clumps).
            ks = dict(kw, r_inj_cells=kw.get("r_inj_cells", 4.0) * spin_n / n)
            cs, _ = make_sim(n=spin_n, wsm=wsm, ptot=ptot, hlld=hlld, **ks)
            cs.advance(t_spin)
            Wf = torch.nn.functional.interpolate(cs.W()[None], size=(n, n, n), mode="trilinear", align_corners=False)[0]
            info["spin_n"], info["spin_steps"] = spin_n, cs.steps
            del cs
            from pipeline.sim.hybrid.mhd import prim2cons as _p2c
            from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons as _r2c
            sim.set_U_full((_r2c if getattr(sim, "rel", 0) else _p2c)(Wf, info["gam"]))
            del Wf
            sim.W()
            sim.t = float(t_spin)
            torch.cuda.empty_cache()
            print(f"spun up on {spin_n}^3 in {time.time() - t0:.1f} s ({info['spin_steps']} steps)", flush=True)
        times = []
        t_step = t_log = t_snap = 0.0
        from concurrent.futures import ThreadPoolExecutor
        writer, pending = ThreadPoolExecutor(max_workers=1), []
        k = 0
        t_next = t_spin
        t_frame = t_spin if on_frame else float("inf")
        t_fr = 0.0
        top = None
        while sim.t < t_spin + t_rec + 1e-9:
            if nest and top is None and sim.t >= t_spin - 1e-9:
                from pipeline.sim.hybrid.nest import Nest
                top = sim
                for i, h in enumerate(nest):
                    top = Nest(top, info, {k: v for k, v in kw.items() if k not in ("n",)}, half=h,
                               n=nest_n[i] if nest_n else None,
                               r_inj=nest_rinj if i == len(nest) - 1 else None, two_way=two_way)
                sim._levels = top.levels
                info["nest"], info["nest_rinj"], info["two_way"] = list(nest), nest_rinj, two_way
                info["nest_n"], info["pert"] = nest_n, pert
                if pert:  # perturbed wind (windpert.py) on every level with a wind sphere
                    from pipeline.sim.hybrid.windpert import WindPert
                    lv = [(sim, 1.0)] + list(top.levels())
                    wpert = WindPert([(f, h) for f, h in lv if f.r_inj > 0], amp=pert[0], kmax=pert[1], tcorr=pert[2])
                import gc
                gc.collect()
                torch.cuda.empty_cache()  # build temporaries: an 8x level needs ~16 GB of the 24 at run time
                if nest_settle > 0:  # let the fine levels grow their own shock before the first frame (fastgen mid)
                    tz, t_end = time.time(), sim.t + nest_settle
                    while sim.t < t_end - 1e-9:
                        if pert:
                            wpert.update(sim.t)
                        top.step(dt_max=t_end - sim.t)
                    t_spin += nest_settle
                    t_next += nest_settle
                    t_frame += nest_settle
                    info["nest_settle"], info["seconds_settle"] = nest_settle, round(time.time() - tz, 1)
                    print(f"nested levels settled for {nest_settle} code in {time.time() - tz:.1f} s", flush=True)
            tgt = min(t_next, t_frame)
            dt_max = tgt - sim.t if tgt - sim.t > 1e-9 else None
            ts = time.time()
            if top is not None and pert:
                wpert.update(sim.t)
            (top or sim).step(dt_max=dt_max)
            t_step += time.time() - ts
            if sim.steps % log_every == 0:
                tl = time.time()
                W = sim.W()
                neb = (W[NB] > 0.5) & (W[NB + 1] < 0.5 * TAU_OLD)
                print(f"t {sim.t:.2f} steps {sim.steps} {time.time() - t0:.0f}s  vmax {float(W[1:4].abs().max()):.2f}  "
                      f"p_med {float(W[4].median()):.3f}  fresh-wind cells {int(neb.sum())}  "
                      f"divB/B {float(_divb(W, info['dx'])):.3f}", flush=True)
                t_log += time.time() - tl
            if sim.t >= t_frame - 1e-9:
                tf = time.time()
                on_frame(sim, sim.t - t_spin, info)
                t_frame += frame_dt
                t_fr += time.time() - tf
            if sim.t >= t_next - 1e-9:
                tw = time.time()
                if checkpoint and k == 0:  # spun-up state, float32, for branching and quick tests
                    pending.append(writer.submit(torch.save, dict(U=(sim.U_full() if hasattr(sim, "U_full") else sim.U).cpu(), t=sim.t, steps=sim.steps,
                                                                  smax=sim.smax_host, rel=getattr(sim, "rel", 0)),
                                                 out / "spun.pt"))
                # Copy to host now (fast), write on a background thread so the solver never waits on the disk.
                if memory is not None:
                    memory[k] = snapshot(sim)
                if store != "none" and k % keep_every == 0:
                    while len(pending) >= 3:
                        pending.pop(0).result()
                    if store == "q8":
                        from pipeline.sim.hybrid.render import quantise, write_q
                        pending.append(writer.submit(write_q, out / f"cube_{k:03d}.npz", *quantise(state(sim))))
                    else:
                        pending.append(writer.submit(np.save, out / f"cube_{k:03d}.npy", snapshot(sim)))
                t_snap += time.time() - tw
                times.append(sim.t)
                k += 1
                t_next += dt_rec
        tw = time.time()
        for f in pending:
            f.result()
        writer.shutdown()
        t_snap += time.time() - tw
        torch.cuda.synchronize()
        info.update(steps=sim.steps, seconds=round(time.time() - t0, 1), seconds_steps=round(t_step, 1),
                    seconds_log=round(t_log, 1), seconds_snap=round(t_snap, 1), seconds_frames=round(t_fr, 1), store=store, t_spin=t_spin, dt_rec=dt_rec, times=times, keep_every=keep_every,
                    fields=["p", "vx", "vy", "vz", "Bx", "By", "Bz", "s_w", "tau", "rho"])
        (out / "meta.json").write_text(json.dumps(info, indent=1))
        print("DONE", name, info["steps"], "steps", info["seconds"], "s", k, "cubes  (steps", info["seconds_steps"],
              "s, log", info["seconds_log"], "s, snapshots", info["seconds_snap"], "s, frames", info["seconds_frames"], "s)", flush=True)


def _divb(W, dx):
    B = W[5:8]
    d = ((B[0][:, :, 2:] - B[0][:, :, :-2])[1:-1, 1:-1] + (B[1][:, 2:] - B[1][:, :-2])[1:-1, :, 1:-1]
         + (B[2][2:] - B[2][:-2])[:, 1:-1, 1:-1]) / (2 * dx)
    Bm = torch.sqrt((B ** 2).sum(0))[1:-1, 1:-1, 1:-1]
    return (d.abs() * dx).mean() / Bm.mean().clamp(min=1e-9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="crab-proto")
    ap.add_argument("--n", type=int, default=224)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--t-spin", type=float, default=12.0)
    ap.add_argument("--t-rec", type=float, default=10.0)
    ap.add_argument("--dt-rec", type=float, default=0.32)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--wsm", type=float, default=0.0, help="smooth wind source edge width in cells (0 = hard reset)")
    ap.add_argument("--breg", type=int, default=1, help="axis-regular wind and nebula field")
    ap.add_argument("--rel", type=int, default=0, help="special-relativistic MHD")
    ap.add_argument("--gamma-w", type=float, default=5.0, help="wind Lorentz factor (rel=1)")
    ap.add_argument("--hlld", type=int, default=0, help="HLLD Riemann solver (measured: more grid locking than HLL)")
    ap.add_argument("--ptot", type=int, default=1, help="total-pressure reconstruction")
    ap.add_argument("--r-inj", type=float, default=None, help="wind sphere radius in cells (default n/24: same physical size)")
    ap.add_argument("--tilt-az", type=float, default=0.0)
    a = ap.parse_args()
    run(a.name, n=a.n, t_spin=a.t_spin, t_rec=a.t_rec, dt_rec=a.dt_rec, sigma=a.sigma, tilt_deg=a.tilt,
        tilt_az_deg=a.tilt_az, r_inj_cells=a.r_inj if a.r_inj is not None else a.n / 24, wsm=a.wsm, breg=a.breg, ptot=a.ptot, hlld=a.hlld,
        **({"rel": 1, "gamma_w": a.gamma_w} if a.rel else {}))
