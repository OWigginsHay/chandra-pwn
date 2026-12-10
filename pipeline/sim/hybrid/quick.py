"""Quick test loop for the hybrid: one still strip in seconds, not a full history in minutes.

Three speeds, pick the one your change needs:
  render   change in the renderer only (light, colours, electrons drawn from existing fields):
           re-render the saved spun-up state. No solver steps.
               python -m pipeline.sim.hybrid.quick gen-0008 --run 0 --view k_cool=0.3
  branch   change in physics near the pulsar (tracers, sources, wind): restart from the saved spun-up state
           (spun.pt) and run a short stretch, e.g. 1 code unit (~3 years).
               python -m pipeline.sim.hybrid.quick gen-0008 --run 1.0 --stills 0 0.5 1.0
  fresh    change in the world or flow set-up (clouds, clumps, magnetisation): spin up a new history at low
           resolution (default 128^3; cost ~ n^4, so 8x less than 224^3).
               python -m pipeline.sim.hybrid.quick gen-0008 --fresh 128 --flow sigma=0.2 world.clump_ln=1.0

Writes data/hybrid/<name>/quick.png: truth stills (top) and simulated Chandra 40 ks (bottom), plus timings.
Overrides: key=value, JSON values, dotted keys into nested dicts (world.clouds=[] ...).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid.generate import Live, _crop, _tone, draw

T0 = time.time()


def _set(d, kv):
    for item in kv or []:
        k, v = item.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        *path, last = k.split(".")
        dd = d
        for p in path:
            dd = dd[p]
        dd[last] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--run", type=float, default=1.0, help="code time to run after the spun-up state (0: render)")
    ap.add_argument("--stills", type=float, nargs="*", help="times (code, after the start) to render")
    ap.add_argument("--fresh", type=int, default=0, help="spin up a new history at this n instead of branching")
    ap.add_argument("--t-spin", type=float, default=12.0)
    ap.add_argument("--flow", nargs="*")
    ap.add_argument("--view", nargs="*")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--nest", type=float, nargs="+", default=[], help="nested fine grids, half-widths (0.5 0.25: 2x, 4x)")
    ap.add_argument("--nest-rinj", type=float, default=None, help="wind sphere radius on the finest level (code)")
    ap.add_argument("--diss-par", type=float, nargs=3, help="sigma scale, subluminal eta, cold age (diss=2)")
    ap.add_argument("--zoom", type=float, default=1.0, help="magnify the centre (inner ring: 3-4)")
    a = ap.parse_args()
    d = bb.OUT / a.name
    card = json.loads((d / "card.json").read_text()) if (d / "card.json").exists() else draw(int(a.name.split("-")[-1]))
    _set(card["flow"], a.flow)
    _set(card["view"], a.view)
    card["view"]["zoom"] = a.zoom  # magnify the sky itself (true resolution), not the pixels
    card["view"]["los"] = int(160 * max(1.0, a.zoom ** 0.5))
    if a.diss_par or card.get("diss_par"):
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(a.diss_par or card["diss_par"])
    stills = a.stills if a.stills is not None else ([0.0] if a.run == 0 else [0.0, a.run / 2, a.run])
    with torch.no_grad():
        t_load = time.time()
        if a.fresh:
            n = a.fresh
            sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **card["flow"])
            sim.advance(a.t_spin)
        else:
            meta = json.loads((d / "meta.json").read_text())
            n = meta["n"]
            sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **card["flow"])
            if (d / "spun.pt").exists():
                bb.load_state(sim, d / "spun.pt")
            else:  # first branch test of an older history: spin it up once and keep the state
                sim.advance(a.t_spin)
                bb.save_state(sim, d / "spun.pt")
        t_setup = time.time() - t_load
        t0 = sim.t
        nest = None
        if a.nest:
            from pipeline.sim.hybrid.nest import Nest
            par = sim
            for i, h in enumerate(a.nest):
                last = i == len(a.nest) - 1
                par = Nest(par, info, card["flow"], half=h, r_inj=a.nest_rinj if last else None)
            nest = par
            card["view"]["los"] = max(card["view"].get("los", 160), int(320 / min(a.nest) * 0.5))
        live = Live(card, a.name + ("-fresh" if a.fresh else ""), frames=10 ** 9, size=a.size)
        live.tmp.rmdir()
        tops, bots = [], []
        t_run = t_ren = 0.0
        for ts in sorted(stills):
            tr = time.time()
            (nest or sim).advance(t0 + ts)
            torch.cuda.synchronize()
            t_run += time.time() - tr
            tr = time.time()
            if live.sky0 is None:
                live._setup(info)
            y = live.sky0.year0 + (sim.t - a.t_spin) / live.sky0.yr_code
            r = live.field.add_to(live.sky0.rate_state(bb.state(sim), [(bb.state(f), h) for f, h in nest.levels()] if nest else None), y)
            im, live.ref = _tone(_crop(r, live.h, a.size), live.ref)
            from scipy.ndimage import gaussian_filter
            c = live.obs(r, y, 4e4)
            ob, live.oref = _tone(np.stack([gaussian_filter(x, 1.0) for x in _crop(c, live.h, a.size)]), live.oref)
            tops.append((Image.fromarray(im), ts))
            bots.append(Image.fromarray(ob))
            t_ren += time.time() - tr
    S = a.size
    W = Image.new("RGB", (S * len(tops), 2 * S + 20))
    for i, ((im, ts), ob) in enumerate(zip(tops, bots)):
        W.paste(im, (i * S, 20))
        W.paste(ob, (i * S, S + 20))
        ImageDraw.Draw(W).text((i * S + 6, 24), f"+{ts:.2f} code = +{ts * 1 / live.sky0.yr_code:.1f} yr", fill=(255, 255, 0))
    msg = (f"{a.name} n={n}{' nest ' + str(a.nest) if a.nest else ''} {'fresh' if a.fresh else 'branch'}  setup {t_setup:.1f}s  run {t_run:.1f}s  "
           f"render {t_ren:.1f}s  total {time.time() - T0:.1f}s  flow {a.flow or ''} view {a.view or ''}")
    ImageDraw.Draw(W).text((6, 4), msg, fill=(255, 255, 255))
    out = d / "quick.png"
    d.mkdir(parents=True, exist_ok=True)
    W.save(out)
    print(msg, "->", out)


if __name__ == "__main__":
    main()
