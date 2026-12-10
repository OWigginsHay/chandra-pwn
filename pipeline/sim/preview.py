"""Pictures of simulated sets: truth and simulated photons side by side, and truth animations.

  python -m pipeline.sim.preview sim-vela-0000 [--gif-years 2010 2012 --frames 60]

Writes data/ml/<set>/preview.png (top row: truth at each epoch date; bottom row: the photons of
that epoch) and, with --gif-years, preview.gif of the truth sampled densely in time.
Colours: red 0.5-1.4 keV, green 1.4-2.8 keV, blue 2.8-8 keV, asinh brightness.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from pipeline.ml.epochs import OUT
from pipeline.sim.make import truth_at

GROUPS = ((0, 1, 2), (3, 4), (5, 6, 7))


def rgb(img8: np.ndarray, scale: float) -> np.ndarray:
    ch = np.stack([img8[list(g)].sum(0) for g in GROUPS], -1)
    x = np.arcsinh(ch / scale) / np.arcsinh(50)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)[::-1]  # row 0 is south: flip for display


def tile(arrs, labels, w=256):
    ims = []
    for a, lab in zip(arrs, labels):
        im = Image.fromarray(a).resize((w, w), Image.BILINEAR)
        ImageDraw.Draw(im).text((4, 4), lab, fill=(255, 255, 255))
        ims.append(im)
    out = Image.new("RGB", (w * len(ims), w))
    for i, im in enumerate(ims):
        out.paste(im, (i * w, 0))
    return out


def preview(set_id: str, ncols: int = 6, gif_years=None, frames: int = 60):
    d = OUT / set_id
    meta = json.loads((d / "index.json").read_text())
    eps = meta["epochs"]
    pick = np.unique(np.linspace(0, len(eps) - 1, min(ncols, len(eps))).round().astype(int))
    truths, obs, labs = [], [], []
    for e in pick:
        t = np.load(d / "truth" / eps[e]["file"])["rate"].astype(np.float32)
        z = np.load(d / eps[e]["file"])
        c = z["counts"].astype(np.float32)
        x = z["exposure"]
        truths.append(t)
        # Rate image from photons, lightly smoothed so faint structure shows.
        r = np.stack([gaussian_filter(b, 1.0) for b in c]) / np.maximum(gaussian_filter(x, 1.0), 1e-9 * x.max() + 1)
        r[:, x < 0.05 * x.max()] = 0
        obs.append(r)
        labs.append(f"{eps[e]['year']:.2f}  {eps[e]['photons'] / 1e3:.0f}k ph")
    s = np.percentile(np.concatenate([t.sum(0).ravel() for t in truths]), 99) / 20 + 1e-12
    top = tile([rgb(t, s) for t in truths], ["truth " + l for l in labs])
    bot = tile([rgb(o, s) for o in obs], ["photons " + l for l in labs])
    sheet = Image.new("RGB", (top.width, top.height * 2))
    sheet.paste(top, (0, 0))
    sheet.paste(bot, (0, top.height))
    sheet.save(d / "preview.png")
    paths = [d / "preview.png"]
    if gif_years:
        ys = np.linspace(gif_years[0], gif_years[1], frames)
        ims = []
        for y in ys:
            im = Image.fromarray(rgb(truth_at(set_id, float(y)), s)).resize((384, 384), Image.BILINEAR)
            ImageDraw.Draw(im).text((4, 4), f"{y:.2f}", fill=(255, 255, 255))
            ims.append(im)
        ims[0].save(d / "preview.gif", save_all=True, append_images=ims[1:], duration=80, loop=0)
        paths.append(d / "preview.gif")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set_ids", nargs="+")
    ap.add_argument("--gif-years", nargs=2, type=float)
    ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    for sid in a.set_ids:
        print(preview(sid, gif_years=a.gif_years, frames=a.frames))
