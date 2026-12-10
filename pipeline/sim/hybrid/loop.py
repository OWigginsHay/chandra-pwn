"""Fast iteration loop for the hybrid prototype: render a backbone run into one review sheet.

Sheet rows: truth RGB at 4 epochs (soft red / medium green / hard blue, Chandra bands 0.5-1.2, 1.2-2, 2-7 keV),
one simulated Chandra observation, the real Crab stack for comparison, and mid-plane slices (spin axis up).
Usage: python -m pipeline.sim.hybrid.loop NAME [--k 1.0] [--inc 63] [--out path.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from pipeline.ml.epochs import EDGES, OUT as MLOUT
from pipeline.sim.hybrid.render import HybridSky
from pipeline.sim.hybrid.backbone import OUT

T = 300  # tile size


def _bands3(r):
    """8 model bands -> Chandra soft / medium / hard by band edges (eV)."""
    lo, hi = EDGES[:-1], EDGES[1:]
    mid = np.sqrt(lo * hi)
    return [r[(mid >= a) & (mid < b)].sum(0) for a, b in ((300, 1200), (1200, 2000), (2000, 8000))]


def _rgb(r, crop, ref=None):
    s, m, h = (x[crop] for x in _bands3(r))
    ref = ref or [np.percentile(x, 99.7) + 1e-12 for x in (s, m, h)]
    q = [np.clip(np.arcsinh(x / (0.03 * f)) / np.arcsinh(1 / 0.03), 0, 1) for x, f in zip((s, m, h), ref)]
    return Image.fromarray((np.stack(q, -1) * 255).astype(np.uint8)).resize((T, T)), ref


def _label(im, t):
    ImageDraw.Draw(im).text((4, 4), t, fill=(255, 255, 0) if im.mode == "RGB" else 255)
    return im


def sheet(name, k_cool=1.0, inc=63.0, out=None, years=(2000, 2008, 2016, 2024)):
    sky = HybridSky(name, k_cool=k_cool, inc_deg=inc)
    n = sky.n
    h = int(min(n // 2, 1.2 * sky.ppc * sky.meta["R_n"]))
    crop = (slice(n // 2 - h, n // 2 + h), slice(n // 2 - h, n // 2 + h))
    tiles, ref = [], None
    rates = {}
    for y in years:
        r = sky.rate(float(y))
        rates[y] = r
        im, ref = _rgb(r, crop, ref)
        tiles.append(_label(im, f"{name} truth {y}"))
    # One simulated Chandra observation (photon counts) at the middle epoch.
    from pipeline.sim.observe import observe, schedule
    rng = np.random.default_rng(1)
    ep = schedule(rng, "crab")[len(schedule(np.random.default_rng(1), "crab")) // 2]
    counts, *_ = observe(rng, rates[years[1]], ep, nh=sky.nh)
    c = counts.astype(np.float32)
    if c.ndim == 3:
        im, _ = _rgb(c, crop)
    else:
        a = c[crop]
        im = Image.fromarray((np.clip(np.arcsinh(a / max(np.percentile(a, 99.5), 1)) / 3, 0, 1) * 255).astype(np.uint8)).convert("RGB").resize((T, T))
    tiles.append(_label(im, "observed (counts)"))
    # Real Crab, same crop size in pixels.
    real = _real_crab(2 * h)
    tiles.append(_label(real, "real Crab stack") if real is not None else Image.new("RGB", (T, T)))
    # Slices.
    C = np.load(OUT / name / f"cube_{len(sky.times) // 2:03d}.npy").astype(np.float32)
    p, vx, vy, vz, Bx, By, Bz, sw, tau = C
    hh = C.shape[1] // 2
    B2 = Bx ** 2 + By ** 2 + Bz ** 2
    sl = []
    for nm, f in (("log p", np.log10(p)), ("|v|", np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)), ("log B^2", np.log10(B2 + 1e-8)),
                  ("fresh wind (tau<1)", sw * (tau < 1.0))):
        a = f[:, hh, :]
        a = (a - np.percentile(a, 1)) / (np.percentile(a, 99.5) - np.percentile(a, 1) + 1e-12)
        im = Image.fromarray((np.clip(a[::-1], 0, 1) * 255).astype(np.uint8)).resize((T, T), Image.NEAREST).convert("RGB")
        sl.append(_label(im, nm + " (x-z)"))
    W = Image.new("RGB", (T * 6, T * 2))
    for i, im in enumerate(tiles):
        W.paste(im, (T * i, 0))
    for i, im in enumerate(sl):
        W.paste(im, (T * i, T))
    info = json.loads((OUT / name / "meta.json").read_text())
    ImageDraw.Draw(W).text((T * 4 + 6, T + 6), "\n".join(f"{k}: {info[k]}" for k in ("n", "sigma", "R_ts", "steps", "seconds")) +
                           f"\nk_cool {k_cool}  inc {inc}\nppc {sky.ppc:.0f} px  yr/code {1 / sky.yr_code:.2f}", fill=(255, 255, 255))
    out = Path(out or OUT / name / "sheet.png")
    W.save(out)
    print("sheet", out)
    return out


def _real_crab(w):
    sid = "crab-pulsar-20261206-024641"
    try:
        from pipeline.sim import calibrate as cal
        C, E, years, pix = cal.load(sid)
    except Exception:
        return None
    r = C.sum(0).astype(np.float32)  # (8, N, N) counts
    F = r.sum(0)
    py, px = np.unravel_index(np.argmax(F), F.shape)
    hw = w // 2
    sub = r[:, max(py - hw, 0):py + hw, max(px - hw, 0):px + hw]
    im, _ = _rgb(sub, (slice(None), slice(None)))
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--inc", type=float, default=63.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    with torch.no_grad():
        sheet(a.name, a.k, a.inc, a.out)
