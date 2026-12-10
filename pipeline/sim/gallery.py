"""Picture check of simulated pulsars, the way Chandra shows them.

For each sky, one row of four panels:
    truth     the model's true brightness at one date, colour (red 0.5-1.4 keV, green 1.4-2 keV,
              blue 2-8 keV), no telescope
    observed  one simulated Chandra epoch at the same date: photon counts with the telescope's blur,
              chip gaps and Poisson noise, same colours, lightly smoothed (0.7 px)
    counts    the same epoch as raw photon density in grey, the usual look of Chandra time-lapses
    stack     every epoch of the run summed (the multi-year stack), grey
and one time-lapse GIF per sky of the grey counts, epoch by epoch.

Usage: python -m pipeline.sim.gallery OUT_DIR kind:seed [kind:seed ...] [--year 2015] [--zoom 0.6]
Runs on the GPU; one sky at a time.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from pipeline.sim.observe import observe_torch, schedule
from pipeline.sim.sky import make_sky

T = 300  # panel size, pixels


def _crop(a, zoom):
    n = a.shape[-1]
    h = int(n * zoom / 2)
    c = n // 2
    return a[..., c - h:c + h, c - h:c + h]


def _rgb(cube, soft=0.03):
    r, g, b = cube[:3].sum(0), cube[3], cube[4:].sum(0)
    rgb = np.stack([r, g, b], -1)
    hi = np.percentile(rgb.sum(-1), 99.7) / 3 + 1e-30
    q = np.arcsinh(rgb / (soft * hi)) / np.arcsinh(1 / soft)
    return Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8)[::-1]).resize((T, T))


def _grey(img, soft=0.05):
    hi = np.percentile(img, 99.8) + 1e-30
    q = np.arcsinh(img / (soft * hi)) / np.arcsinh(1 / soft)
    return Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8)[::-1]).resize((T, T), Image.NEAREST)


def row(kind, seed, out: Path, year=2015.0, zoom=0.6, n=512):
    t0 = time.time()
    sky = make_sky(kind, seed, n)
    rng = np.random.default_rng(seed + 1_000_000)
    eps = schedule(rng, kind)
    k = int(np.argmin([abs(e["year"] - year) for e in eps]))
    stack = None
    frames = []
    for i, ep in enumerate(eps):
        rate = sky.rate(ep["year"])
        counts, *_ = observe_torch(rng, rate, ep, nh=sky.nh)
        c = _crop(np.asarray(counts, np.float32), zoom)
        tot = c.sum(0)
        stack = tot if stack is None else stack + tot
        frames.append((ep["year"], tot))
        if i == k:
            truth, obs = _crop(np.asarray(rate, np.float32), zoom), c
    y = eps[k]["year"]
    panels = [(_rgb(truth), f"{kind} {seed} truth {y:.1f}"),
              (_rgb(gaussian_filter(obs, (0, 0.7, 0.7))), "observed, colour"),
              (_grey(obs.sum(0)), "observed, photon counts"),
              (_grey(stack), f"stack of {len(eps)} epochs {eps[0]['year']:.0f}-{eps[-1]['year']:.0f}")]
    im = Image.new("RGB", (4 * T, T))
    for j, (p, lab) in enumerate(panels):
        p = p.convert("RGB")
        ImageDraw.Draw(p).text((4, 4), lab, fill=(255, 255, 0))
        im.paste(p, (j * T, 0))
    # Time-lapse: grey counts per epoch on one fixed stretch (the stack's, scaled per epoch exposure).
    hi = np.percentile(np.stack([f for _, f in frames]), 99.8) + 1e-30
    gif = []
    for yr, f in frames:
        q = np.arcsinh(f / (0.05 * hi)) / np.arcsinh(1 / 0.05)
        g = Image.fromarray((np.clip(q, 0, 1) * 255).astype(np.uint8)[::-1]).resize((T * 2, T * 2), Image.NEAREST)
        ImageDraw.Draw(g).text((6, 6), f"{kind} {seed}  {yr:.2f}", fill=255)
        gif.append(g)
    gif[0].save(out / f"timelapse-{kind}-{seed}.gif", save_all=True, append_images=gif[1:], duration=250, loop=0)
    print(f"{kind} {seed}: {len(eps)} epochs, {time.time() - t0:.0f} s", flush=True)
    return im


def main():
    import pipeline.sim.sky as sk
    sk.DEVICE = "cuda"  # render on the GPU, as make.py does (the CPU path cost ~0.4 s a frame)
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("skies", nargs="+")
    ap.add_argument("--year", type=float, default=2015.0)
    ap.add_argument("--zoom", type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in a.skies:
        kind, seed = s.split(":")
        rows.append(row(kind, int(seed), out, a.year, a.zoom))
    sheet = Image.new("RGB", (4 * T, T * len(rows)))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * T))
    sheet.save(out / "grid.png")
    print("saved", out / "grid.png")


if __name__ == "__main__":
    main()
