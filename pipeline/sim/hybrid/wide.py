"""Wide nested run (2026-12-09): a top grid wider than the old [-1, 1] box, so the outer nebula, lobes and jets
have room, with the old levels nested inside it and switched on in phases.

Phase A: top grid [-H, H]^3 plus one level at H / 2, run long and cheap (outer shapes grow and settle).
Phase B: add the old coarse box (half 1) and its 2x level (half 0.5).
Phase C: add the 8x levels (half 0.25 and 0.196 with 352 cells) for a short filmed stretch.
Every level has its own wind sphere (finer levels overwrite their parents, two-way). On the outer levels the wind
sphere is bigger than the termination shock (it is under 1 cell there): it injects the right power, not a resolved
shock; the inner levels restore the shock when they are switched on.
Each phase ends with a checkpoint of every level (<phase>-lvl<i>.pt, coarsest first) to branch from.
Frames: live/frame_###.png and live/latest.png as they render (wide X-ray, core X-ray, density and wind-share slices
through the spin axis).

Usage: python -m pipeline.sim.hybrid.wide NAME [--H 4] [--wall 0.45] [--R-bub 2.0] [--tA 40 --tB 8 --tC 2]
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageDraw

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid.generate import _crop, _tone, crab_card
from pipeline.sim.hybrid.mhd import NB
from pipeline.sim.hybrid.nest import Nest
from pipeline.sim.hybrid.windpert import WindPert


def _plane(f, half, H, m, ext):
    """Fields (rho, s_w, p) of solver f on the z = 0 plane, sampled on an m x m grid over [-ext, ext]^2 (code
    units), and a mask of where this level has data."""
    W = f.W()
    k = f.nx // 2
    P = 0.5 * (W[[0, NB, 4, NB + 1], k - 1] + W[[0, NB, 4, NB + 1], k])  # z = 0 lies between the 2 middle planes
    # new pulsar wind (not the old nebula the bubble starts with): wind share times (1 - age / old age)
    P = torch.stack([P[0], P[1] * (1 - P[3] / bb.TAU_OLD).clamp(0, 1), P[2]])
    u = (torch.arange(m, device=W.device, dtype=torch.float32) + 0.5) / m * 2 * ext - ext
    Y, X = torch.meshgrid(u, u, indexing="ij")
    g = torch.stack([X, Y], -1)[None] / half
    S = Fn.grid_sample(P[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0]
    inside = (g[0].abs() < 1 - 3.0 / f.nx).all(-1)
    return S, inside


def _rstate(f, pool_above=256):
    """Render fields (as bb.state) in bfloat16, built row by row (no float32 copy of the whole state); levels with
    more than pool_above cells per side are averaged 2x2x2 (still finer than the panels' pixels): 2.3 -> ~1.4 GB
    with the 8x levels on."""
    W = f.W()
    rows = [4, 1, 2, 3, 5, 6, 7, NB, NB + 1, 0] + ([NB + 2] if W.shape[0] == NB + 4 else [])
    n = W.shape[-1]
    m = n // 2 if n > pool_above else n
    out = torch.empty((len(rows), m, m, m), device=W.device, dtype=torch.bfloat16)
    for j, i in enumerate(rows):
        out[j] = Fn.avg_pool3d(W[i][None, None], 2)[0, 0] if m < n else W[i]
    return out


def _cmap(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return (np.stack([t ** 0.6, t ** 1.5, 0.3 + 0.7 * t ** 3], -1) * 255).astype(np.uint8)


class Run:
    def __init__(self, a):
        self.a = a
        self.d = bb.OUT / "wide" / a.name
        (self.d / "live").mkdir(parents=True, exist_ok=True)
        card = crab_card()
        fl = card["flow"]
        fl.update(R_n=a.R_bub, tilt_deg=90.0, tilt_az_deg=0.0, chi=a.chi)
        fl["world"]["neb_off"] = [a.wall - a.R_bub, 0.0, 0.0]  # spin axis along +x, wall a.wall ahead of it
        self.card = card
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(card["diss_par"])
        n = 224
        self.sim, self.info = bb.make_sim(n=n, ptot=1, breg=1, half=a.H, r_inj_cells=n / 24, **fl)
        (self.d / "card.json").write_text(json.dumps(dict(card, wide=vars(a)), indent=1))
        (self.d / "meta.json").write_text(json.dumps(dict(self.info, times=[0.0]), indent=1, default=str))
        self.top = self.sim
        self.halves = [a.H]
        self.k = 0
        self.t0 = time.time()
        self.add([(a.H / 2, 224, self.info["r_inj"] / 2)])

    def add(self, specs):
        """Nest new levels inside the current finest: [(half, cells, wind sphere radius), ...]."""
        for h, n, ri in specs:
            self.top = Nest(self.top, self.info, self.card["flow"], half=h, n=n, r_inj=ri, two_way=True)
            self.halves.append(h)
        gc.collect()
        torch.cuda.empty_cache()
        lv = [(self.sim, self.a.H)] + list(self.top.levels())
        self.wp = WindPert([(f, h) for f, h in lv if f.r_inj > 0], amp=0.05, kmax=6, tcorr=0.3)
        print(f"levels {self.halves}  GPU {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    def solvers(self):
        """[(solver, half), ...] coarsest first."""
        return [(self.sim, self.a.H)] + list(reversed(self.top.levels()))

    def advance(self, t_end):
        while self.sim.t < t_end - 1e-12:
            self.wp.update(self.sim.t)
            self.top.step(dt_max=t_end - self.sim.t)

    def checkpoint(self, tag):
        for i, (f, h) in enumerate(self.solvers()):
            bb.save_state(f, self.d / f"{tag}-lvl{i}.pt")
        (self.d / f"{tag}.json").write_text(json.dumps(dict(t=self.sim.t, halves=self.halves)))
        print(f"checkpoint {tag} at t {self.sim.t:.2f}", flush=True)

    def frame(self, phase):
        from pipeline.sim.hybrid.render import HybridSky
        H = self.a.H
        size = self.a.size if len(self.halves) <= 4 else self.a.size_c  # 8x levels leave ~5 GB for rendering
        torch.cuda.reset_peak_memory_stats()
        sv = self.solvers()
        # bfloat16 states (float32 range: remnant shells pass float16's 65504; sampled back to float32): 2.3 instead of 4.5 GB with 8x levels
        C = _rstate(self.sim)
        lv = [(_rstate(f), h / H) for f, h in sv[1:]]  # the renderer works in top-box units [-1, 1]
        v = dict(self.card["view"])
        meta = dict(self.info, R_ts=self.info["R_ts"] / H, times=[0.0])
        panels = []
        views = getattr(self.a, "views", None) or [H, self.a.core]  # half-widths of the X-ray panels, code units
        for ext in views:
            zoom = H / ext
            lab = f"X-ray +-{ext:.3g} code units ({0.613 * 2 * ext:.2g} pc across)"
            v.update(ts_px=size / 2 * meta["R_ts"], zoom=zoom, los=128)
            sky = HybridSky(self.a.name, n=size, meta=meta, **v)
            # whole-box view: levels finer than its pixels add nothing visible, so leave them out
            r = sky.rate_state(C, [(s, h) for s, h in lv if h * H >= 0.99 * ext / 4])
            im, _ = _tone(_crop(r, size // 2, size))  # stretch per frame
            panels.append((im, lab))
            del sky, r
            torch.cuda.empty_cache()
        for ext in getattr(self.a, "slices", None) or (H, self.a.core):  # slices through the spin axis (z = 0 plane), finest level wherever it exists
            S = None
            for f, h in sv:
                Sl, ins = _plane(f, h, H, size, ext)
                S = Sl if S is None else torch.where(ins[None], Sl, S)
            S = S.cpu().numpy()
            panels.append((_cmap(np.log10(np.clip(S[0], 1e-6, None)), *getattr(self.a, "rho_range", (-3.0, 3.0)))[::-1], f"log density, +-{ext:g}"))
            panels.append((_cmap(S[1], 0, 1)[::-1], f"new pulsar wind, +-{ext:g}"))
        del C, lv
        torch.cuda.empty_cache()
        ims = [Image.fromarray(p).resize((size, size)) for p, _ in panels]
        sheet = Image.new("RGB", (size * len(ims), size + 20))
        for j, (im, (_, lab)) in enumerate(zip(ims, panels)):
            sheet.paste(im, (j * size, 20))
            ImageDraw.Draw(sheet).text((j * size + 4, 22), lab, fill=(255, 255, 0))
        ImageDraw.Draw(sheet).text((4, 3), f"{self.a.name} phase {phase}  t {self.sim.t:.2f} code units "
                                   f"(~{2 * self.sim.t:.0f} yr)  levels {[round(h, 3) for h in self.halves]}  "
                                   + getattr(self.a, "label", f"wall {self.a.wall} ahead of the jet, at +x (right in slices)")
                                   + f"  {time.time() - self.t0:.0f} s", fill=(255, 255, 255))
        p = self.d / "live" / f"frame_{self.k:03d}.png"
        sheet.save(p)
        sheet.save(self.d / "live" / "latest.png")
        print(f"FRAME {self.k} phase {phase} t {self.sim.t:.2f} -> {p}  ({time.time() - self.t0:.0f} s, "
              f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
        self.k += 1

    def phase(self, name, dur, every):
        t_end = self.sim.t + dur
        tw = time.time()
        self.frame(name)
        while self.sim.t < t_end - 1e-9:
            self.advance(min(self.sim.t + every, t_end))
            bad = int((~torch.isfinite(self.sim.W())).sum())
            if bad:
                print(f"non-finite cells on the top grid: {bad}", flush=True)
            self.frame(name)
        el = time.time() - tw
        print(f"phase {name}: {dur} units in {el:.0f} s", flush=True)
        self.checkpoint(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--H", type=float, default=4.0, help="top box half-width, code units (old box: 1)")
    ap.add_argument("--wall", type=float, default=0.45, help="distance from the pulsar to the wall along the jet")
    ap.add_argument("--R-bub", type=float, default=2.0, help="radius of the bubble the pulsar sits in")
    ap.add_argument("--chi", type=float, default=100.0, help="wall (ejecta) density / bubble density")
    ap.add_argument("--tA", type=float, default=40.0)
    ap.add_argument("--tB", type=float, default=8.0)
    ap.add_argument("--tC", type=float, default=2.0)
    ap.add_argument("--fA", type=float, default=2.0, help="frame interval in phase A")
    ap.add_argument("--fB", type=float, default=0.5)
    ap.add_argument("--fC", type=float, default=0.1)
    ap.add_argument("--core", type=float, default=1.0, help="half-width of the core panels, code units")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--size-c", type=int, default=256, help="panel size once the 8x levels are on (GPU memory)")
    a = ap.parse_args()
    with torch.no_grad():
        R = Run(a)
        ri = R.info["r_inj"] / 4  # wind sphere on the old coarse grid: 9.3 cells of 2 / 224 (as before)
        R.phase("A", a.tA, a.fA)
        if a.tB > 0:
            R.add([(1.0, 224, ri), (0.5, 224, ri)])
            R.phase("B", a.tB, a.fB)
        if a.tC > 0:
            R.add([(0.25, 224, ri), (0.19642857, 352, 0.05)])
            R.phase("C", a.tC, a.fC)
    print(f"done in {time.time() - R.t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
