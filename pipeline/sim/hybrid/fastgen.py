"""Bulk synthetic pulsar wind nebulae for pre-training (2026-12-09): many short histories, fast.

Same physics and random draws as generate.py (relativistic MHD, particle law, random world and view). What changes,
each measured on gen-0014 (224^3, RTX 3090):
    spin-up on a coarse grid      the first 12 code units only fill the nebula. On 128^3 they take 8 s, not ~50 s.
                                  The spun state is interpolated onto the recording grid (backbone.run spin_n).
    256 px frames                 rate_state 0.12 s per frame, not 0.45 s at 512. The nebula fits (R_n <= 0.5 code).
    fewer sight-line samples      LOS per tier; 96 vs 160 changed the total brightness 2.5% and is 30% faster.
    several views per simulation  --views K renders K lines of sight, absorptions, spectra and brightnesses of the
                                  same history (frames_v<k>.npz). A view costs ~0.1 s per frame; the solver ~1 s.
    no per-frame previews         hero.png only, unless --movie; arrays are written on a background thread.
    no 3D cubes                   at 224^3 a history wrote ~1.2 GB of q8 cubes. Training uses the sky frames.
    span in years                 t_rec from the card's own time scale (distance, shock size in pixels).
    several workers               the GPU kernel already fills the card at every size (~6e8 cell-steps/s at 128^3,
                                  160^3 and 224^3), so workers do not speed the solver. They overlap one history's
                                  CPU work (Chandra sampling, tone mapping, PNG) with another's GPU steps.
2026-12-10: MUSCL-Hancock solver (mhd_cuda "mh", 1.25x per step), one fused CUDA kernel for the sight-line
render (render.EMIT_SRC, 30x), batched PSF blurs in observe_torch (2x), deflate level 1 for the arrays, 4 workers.
Fast tier, 4 views: 141 -> 387 histories per hour.
Not used, and why: CFL 0.4 blew up in 3 code units (0.3 is near the 3D limit); fewer Newton iterations in the
primitive recovery gave no speed (60 -> 6: same ms per step). The kernel is limited by occupancy (1 block per SM:
150 registers per thread and 51 KB shared memory; Nsight Compute).

Per history, data/hybrid/fast/<tier>/s<seed>/:
    frames.npz      rate (T, 8, S, S) float16, truth in counts/s per pixel per band (pipeline.ml.epochs EDGES);
                    counts (T, 8, S, S) uint16, one simulated Chandra observation per frame; year (T,)
                    expo (T, S, S) uint16, exposure fraction x 65535 (chip edges, gaps, subarray strips: like the
                    real sets' _exp.bin); livetime (T,) s. Set-ups are drawn from real observations
                    (observe.RealObserver); each frame's set-up is in setups.json. --fixed-obs: old 40 ks frames.
    card.json       every random choice, plus tier, years, timing
    hero.png, timelapse.gif / .mp4   preview: truth | Chandra

Usage: python -m pipeline.sim.hybrid.fastgen 1000 1099 [--tier std] [--years 30] [--years-max 100] [--frames 40]
       [--views 4] [--workers 4] [--movie]
Tiers (recording grid / spin-up grid): hq 224/128, std 160/96, fast 128/64.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid import generate as g
from pipeline.sim.hybrid.render import C_KMS, px_per_yr

TIERS = dict(hq=(224, 128), std=(160, 96), fast=(128, 64), mid=(128, 96))
LOS = dict(hq=160, std=128, fast=96, mid=128)  # samples per sight line: 96 vs 160 changed the total brightness 2.5%, 30% faster
# mid (2026-12-10): the fast grid plus nested levels around the shock (backbone nest, two-way), so the nebula can
# have its published size, ~12 shock radii (generate._physical, preset "physical"). Two-way nesting needs each level
# to halve the cell size, so the levels are fixed boxes (half-widths, cells per side): 2x, 4x, 8x the top grid, the
# finest about 1.5-3 shock radii wide. Wind sphere on the finest level and settling time in shock radii (R_ts / c).
MID = dict(halves=(0.5, 0.25, 0.125), n=(128, 128, 128), rinj=0.33, settle_ts=float(os.environ.get("MID_SETTLE", 12.0)))


def code_per_year(card):
    """Code time per year for this card's view (render.HybridSky): sky px per code length from the shock size."""
    v, f = card["view"], card["flow"]
    ppc = v["ts_px"] / f.get("R_ts", 0.15)
    return px_per_yr(C_KMS, v.get("d_pc", 2000.0)) / ppc


REAL_OBS = True  # real Chandra set-ups per frame (observe.RealObserver, 2026-12-10); --fixed-obs: the old 40 ks


class DataFrames(g.Live):
    """generate.Live that also keeps every frame's truth rates and simulated counts as arrays."""

    def __init__(self, card, name, frames, size, views=1, movie=False, saver=None):
        super().__init__(card, name, frames, size=size)
        self.movie, self.saver = movie, saver  # saver: a 1-thread executor, so writing overlaps the next history
        self.rates, self.counts, self.years = [], [], []
        self.nv = views
        self.extra = []  # views 1..: [view dict, sky, field, rng, rates, counts]
        # Per view: a RealObserver (real set-ups, observe.py) and each frame's exposure fraction and set-up.
        self.obsv = []  # per view: [RealObserver, rng, expo list, set-up list]

    def __call__(self, sim, t, info):
        from PIL import Image, ImageDraw
        from scipy.ndimage import gaussian_filter
        if self.sky0 is None:
            self._setup(info)
            self.h = self.size // 2  # whole frame: the same size for every history (real Chandra pixel scale)
            self._extra_setup(info)
        y = self.sky0.year0 + t * self.yr
        self.lv = [(bb.state(f), h) for f, h in sim._levels()] if hasattr(sim, "_levels") else None
        r = self.field.add_to(self.sky0.rate_state(bb.state(sim), self.lv), y)
        if self.i == self.frames // 2:
            self.mid = (r, y)
        rc = g._crop(r, self.h, out=2 * self.h)
        c = self._observe(0, r, y, self.sky0.nh)
        cc = g._crop(c, self.h, out=2 * self.h)
        self.rates.append(np.asarray(rc, dtype=np.float16))
        self.counts.append(np.clip(np.asarray(cc), 0, 65535).astype(np.uint16))
        self.years.append(y - self.sky0.year0)
        if not self.movie:
            self.i += 1
            self._views(sim, y)
            return
        a, self.ref = g._tone(rc, self.ref)
        b, self.oref = g._tone(np.stack([gaussian_filter(x, 1.0) for x in cc]), self.oref)
        im = Image.new("RGB", (2 * a.shape[1], a.shape[0]))
        im.paste(Image.fromarray(a), (0, 0))
        im.paste(Image.fromarray(b), (a.shape[1], 0))
        ImageDraw.Draw(im).text((4, 3), f"{self.name}  year {y - self.sky0.year0:5.1f}", fill=(255, 255, 255))
        im.save(self.tmp / f"f{self.i:04d}.png")
        self.gif.append(im)
        self.i += 1
        self._views(sim, y)

    def _views(self, sim, y):
        if self.extra:
            C = bb.state(sim)
            for e in self.extra:
                v, sky, field, rng, ra, co = e
                rv = field.add_to(sky.rate_state(C, self.lv), y)
                ra.append(np.asarray(rv, dtype=np.float16))
                cv = self._observe(self.extra.index(e) + 1, rv, y, sky.nh)
                co.append(np.clip(cv, 0, 65535).astype(np.uint16))

    def _observe(self, view, rate, y, nh):
        """One simulated Chandra frame of view `view`. REAL_OBS: a real set-up per frame (observe.RealObserver:
        real chips, subarrays, frame times, livetimes, off-axis angles and background of one real programme), and
        the exposure fraction is kept, since strips and chip edges are only readable with it. Otherwise the old
        fixed 40 ks set-up."""
        from pipeline.sim.observe import RealObserver, observe_torch
        while len(self.obsv) <= view:
            k = len(self.obsv)
            rng = np.random.default_rng(self.card["seed"] * 7919 + 13 * k + 1)
            self.obsv.append([RealObserver(rng), rng, [], []])
        ob, rng, ex, su = self.obsv[view]
        if REAL_OBS:
            ep = ob.next(y)
        else:
            ep = dict(self.ep0, year=float(np.clip(y, 2000, 2025)), livetime=4e4)
        out = observe_torch(rng, rate, ep, nh=nh)
        c, e = out[0], out[1]
        c = c.cpu().numpy() if torch.is_tensor(c) else c
        ex.append(np.round(np.clip(e / max(ep["livetime"], 1.0), 0, 1) * 65535).astype(np.uint16))
        su.append({k: ep[k] for k in ("instrument", "chips", "rows", "frametime", "livetime", "roll_deg", "tgt_px",
                                      "bkg_scale", "like_obsid") if k in ep})
        return c

    def _extra_setup(self, info):
        """More views of the same simulation: a new line of sight, absorption, spectrum, cooling, thermal share and
        brightness, drawn like generate.draw. The shock size in pixels (ts_px, so the time scale) stays the same,
        so every view's frames fall on the same years."""
        from pipeline.sim.hybrid.render import HybridSky
        from pipeline.sim.sky import FieldSources
        base = self.card["view"]
        for k in range(1, self.nv):
            rng = np.random.default_rng(self.card["seed"] * 1000 + k)
            U = rng.uniform
            v = dict(base, inc_deg=U(20, 90), pa_deg=U(0, 360), nh=U(0.2, 1.5), gamma0=U(1.4, 1.9),
                     k_cool=float(np.exp(U(np.log(0.1), np.log(1.5)))), th_share=U(0.1, 0.45),
                     kt0=float(np.exp(U(np.log(0.3), np.log(1.5)))),
                     mixes=rng.choice(g.MIXES, 2, replace=False).tolist(), comp_seed=int(rng.integers(1 << 30)),
                     psr_share=U(0.02, 0.1), rate_total=float(np.exp(U(np.log(5), np.log(80)))))
            if self.card.get("preset") == "young":  # keep the preset's low thermal share (generate._young)
                v["th_share"] = U(0.0, 0.05)
                v["k_cool"] = float(np.exp(U(np.log(1.5), np.log(4.0))))
            sky = HybridSky(self.name, n=self.size, meta=dict(info, times=[0.0]), **v)
            field = FieldSources(np.random.default_rng(int(rng.integers(1 << 30))), self.size, sky.nh, sky.rate_total)
            self.extra.append([v, sky, field, rng, [], []])

    def finish(self):
        yr = np.array(self.years, dtype=np.float32)
        jobs = [(self.out / "frames.npz", np.stack(self.rates), np.stack(self.counts), self.obsv[0])]
        jobs += [(self.out / f"frames_v{k}.npz", np.stack(e[4]), np.stack(e[5]), self.obsv[k])
                 for k, e in enumerate(self.extra, 1)]
        (self.out / "views.json").write_text(json.dumps([self.card["view"]] + [e[0] for e in self.extra], indent=1))
        (self.out / "setups.json").write_text(json.dumps([o[3] for o in self.obsv]))

        def write():  # compressed, deflate level 1 (render.write_q: np.load reads it). Level 6 (np.savez_compressed)
            # took 2.7 s of one CPU core per view, as long as the whole simulation at the fast tier (2026-12-10).
            from pipeline.sim.hybrid.render import write_q
            for f, r, c, o in jobs:
                live = np.array([u["livetime"] for u in o[3]], dtype=np.float32)
                write_q(f, dict(rate=r, counts=c, year=yr, expo=np.stack(o[2]), livetime=live), {})
        if self.saver:
            self.saver.submit(write)
        else:
            write()
        if self.movie:
            return super().finish()
        self.gif = []
        from PIL import Image
        from scipy.ndimage import gaussian_filter
        r, y = self.mid
        t_img, _ = g._tone(g._crop(r, self.h, out=self.size))
        c = self.obs(r, y, 3e5)
        c_img, _ = g._tone(np.stack([gaussian_filter(b, 0.8) for b in g._crop(c, self.h, out=self.size)]))
        hero = Image.new("RGB", (2 * self.size, self.size))
        hero.paste(Image.fromarray(t_img), (0, 0))
        hero.paste(Image.fromarray(c_img), (self.size, 0))
        hero.save(self.out / "hero.png")
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)
        return self.out / "hero.png"


def one(seed, tier, years, frames, out_root, views=1, movie=False, saver=None, preset=None, over=()):
    n, spin_n = TIERS[tier]
    if tier == "mid" and preset is None:
        preset = "physical"
    card = g.draw(seed, 2, preset)
    for kv in over:  # --set flow.sigma=0.1 view.k_cool=2 (tests)
        k, v = kv.split("=", 1)
        *path, key = k.split(".")
        d = card
        for p in path:
            d = d[p]
        d[key] = json.loads(v)
    if card.get("diss_par"):
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(card["diss_par"])
    name = f"{out_root}/{tier}/s{seed:05d}"
    card["view"]["los"] = LOS[tier]
    t_rec = years * code_per_year(card)
    t0 = time.time()
    live = DataFrames(card, name, frames, size=256, views=views, movie=movie, saver=saver)
    nk = {}
    r_inj_cells = n / 24
    if tier == "mid":  # nested levels around the shock (MID); the top grid's wind sphere stays inside the shock
        R = card["flow"]["R_ts"]
        nk = dict(nest=list(MID["halves"]), nest_n=list(MID["n"]), nest_rinj=MID["rinj"] * R,
                  two_way=True, nest_settle=MID["settle_ts"] * R)
        r_inj_cells = min(n / 24, max(2.5, 0.6 * R * n / 2))
        card["nest"] = nk
    bb.run(name, n=n, t_spin=12.0, t_rec=t_rec, dt_rec=t_rec, log_every=10 ** 9, ptot=1, breg=1, r_inj_cells=r_inj_cells,
           store="none", checkpoint=False, frame_dt=t_rec / (frames - 1) * 0.9999, on_frame=live, spin_n=spin_n,
           **nk, **card["flow"])
    with torch.no_grad():
        live.finish()
    sec = time.time() - t0
    card.update(tier=tier, n=n, spin_n=spin_n, years=years, t_rec_code=t_rec, frames=frames, views=views,
                seconds=round(sec, 1))
    (bb.OUT / name / "card.json").write_text(json.dumps(card, indent=1))
    print(f"HISTORY {seed} {tier} {years:.0f} yr ({t_rec:.1f} code) in {sec:.1f} s", flush=True)
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--tier", default="std", choices=list(TIERS))
    ap.add_argument("--years", type=float, default=30.0)
    ap.add_argument("--years-max", type=float, default=0.0, help="> years: draw each history's span uniformly")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--movie", action="store_true", help="also timelapse.gif / .mp4 (slower)")
    ap.add_argument("--views", type=int, default=1, help="views rendered from each simulation (frames_v<k>.npz)")
    ap.add_argument("--workers", type=int, default=4, help="4 measured best at the fast tier: 387/h vs 278 (3), 366 (6)")
    ap.add_argument("--out", default="fast")
    ap.add_argument("--integ", default="mh", choices=["rk2", "vl2", "mh"], help="time integrator (mhd_cuda.INTEG); mh: MUSCL-Hancock, 1.25x faster per step and closer to the 224^3 answer at low resolution (2026-12-10)")
    ap.add_argument("--cfl", type=float, default=0.3, help="Courant number (backbone.CFL; 0.3 is the stability limit)")
    ap.add_argument("--preset", choices=g.PRESETS, help="young: Crab-like, roomy calm nebula with a clean torus and jets (generate._young)")
    ap.add_argument("--fixed-obs", action="store_true", help="old observation: one set-up per view, 40 ks every frame")
    ap.add_argument("--set", nargs="*", default=[], help="override card values, e.g. flow.sigma=0.1 view.k_cool=2")
    ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    global REAL_OBS
    REAL_OBS = not a.fixed_obs
    seeds = list(range(a.first, a.last + 1))
    if a.worker < 0 and a.workers > 1:  # launch workers on interleaved seeds, wait for all
        t0 = time.time()
        log = bb.OUT / a.out
        log.mkdir(parents=True, exist_ok=True)
        ps = []
        for w in range(a.workers):
            cmd = [sys.executable, "-u", "-m", "pipeline.sim.hybrid.fastgen", *map(str, sys.argv[1:]), "--worker", str(w)]
            ps.append(subprocess.Popen(cmd, stdout=open(log / f"worker{w}.log", "w"), stderr=subprocess.STDOUT,
                                       env=dict(os.environ)))
        for p in ps:
            p.wait()
        dt = time.time() - t0
        print(f"BATCH {len(seeds)} histories, {a.workers} workers, {dt:.0f} s: {len(seeds) / dt * 3600:.0f} per hour",
              flush=True)
        return
    import pipeline.sim.hybrid.mhd_cuda as mc
    mc.INTEG = a.integ
    bb.CFL = a.cfl
    mine = seeds if a.worker < 0 else seeds[a.worker::a.workers]
    from concurrent.futures import ThreadPoolExecutor
    saver = ThreadPoolExecutor(max_workers=1)
    for s in mine:
        yrs = a.years if a.years_max <= a.years else float(np.random.default_rng(s + 99).uniform(a.years, a.years_max))
        try:
            one(s, a.tier, yrs, a.frames, a.out, a.views, a.movie, saver, a.preset, a.set)
        except Exception as e:  # one bad draw must not stop the batch
            print(f"FAILED {s}: {e!r}", flush=True)
        torch.cuda.empty_cache()
    saver.shutdown(wait=True)


if __name__ == "__main__":
    main()
