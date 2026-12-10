"""Render one in-between prediction for a whole field, next to the real observations.

  python -m pipeline.ml.render <set> [--i 0 --k K --j J] [--ckpt data/ml/runs/v1/best.pt]

Top row: the real t=0, target and t=1 epochs. Bottom row: the linear baseline, the model's
expected photons, and one random draw of photons from the model (what a "generated" observation
with the target's exposure would look like). Colour: red 0.5-2 keV, green 2-4 keV, blue 4-8 keV.
All panels are counts per pixel with the target's exposure, on one shared stretch.
Runs on the GPU by default (--device cpu also works).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from pipeline.ml.data import FieldData
from pipeline.ml.epochs import OUT
from pipeline.ml.net import UNet, blur, features, poisson_nll
from pipeline.ml.train import to_batch

GROUPS = ((0, 1, 2, 3), (4, 5), (6, 7))  # band indices for R, G, B


def rgb(c, scale, sigma=1.0):
    """[8,H,W] counts -> [H,W,3] image with an asinh stretch."""
    t = torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32))[None]
    t = blur(t, sigma)[0].numpy()
    out = np.stack([t[list(g)].sum(0) for g in GROUPS], -1)
    return np.clip(np.arcsinh(out / scale) / np.arcsinh(40.0), 0, 1)


def year_str(y):
    yr = int(y)
    return f"{yr}-{int((y - yr) * 12) + 1:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--i", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--j", type=int)
    ap.add_argument("--ckpt", default=str(OUT / "runs" / "v1" / "best.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--label", help="name for the model in the title (default: its step)")
    a = ap.parse_args()

    f = FieldData(a.set_id)
    i = 0 if a.i is None else a.i
    j = f.F - 1 if a.j is None else a.j
    if a.k is None:  # the epoch between with the most photons
        ph = [float(f.C[e].sum()) for e in range(i + 1, j)]
        k = i + 1 + int(np.argmax(ph))
    else:
        k = a.k
    size = int(math.ceil(f.n / 16) * 16)
    d = f.crop(i, k, j, f.n // 2, f.n // 2, size)
    t = (f.years[k] - f.years[i]) / (f.years[j] - f.years[i])
    b = to_batch([(d, float(t), float(f.years[j] - f.years[i]),
                   {"i": f.live[i], "k": f.live[k], "j": f.live[j]})])
    dev = a.device
    b = {kk: v.to(dev) for kk, v in b.items()}

    ck = torch.load(a.ckpt, map_location=dev)
    model = UNet().to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        x, lb, usable = features(b)
        delta = model(x)
        m = (b["x_k"] > 0) & ~b["p_k"] & ~b["p_i"] & ~b["p_j"] & usable
        base = poisson_nll(lb, b["c_k"], b["x_k"], m).item()
        mod = poisson_nll(lb + delta, b["c_k"], b["x_k"], m).item()
        nph = (b["c_k"] * m.unsqueeze(1)).sum().item()
        gain = (base - mod) / math.log(2) / max(nph, 1)
        xk = b["x_k"].unsqueeze(1)
        mu_base = (torch.exp(lb) * xk)[0].cpu().numpy()
        mu_mod = (torch.exp(lb + delta) * xk)[0].cpu().numpy()
    gen = np.random.default_rng(0).poisson(mu_mod)

    # Endpoints rescaled to the target's exposure so every panel is on one footing.
    def at_target(e):
        c = d[e][0]
        xe = d[e][1]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(xe > 0, c / xe, 0)
        return r * d["k"][1]

    panels = [
        (at_target("i"), f"t=0 real  {year_str(f.years[i])}"),
        (d["k"][0], f"t={t:.2f} real (hidden)  {year_str(f.years[k])}"),
        (at_target("j"), f"t=1 real  {year_str(f.years[j])}"),
        (mu_base, "linear baseline (expected)"),
        (mu_mod, "model (expected)"),
        (gen, "model: one generated draw"),
    ]
    tot = d["k"][0].sum(0)
    scale = max(float(np.percentile(tot[tot > 0], 50)) if (tot > 0).any() else 1.0, 0.05) / 3
    lo, hi = (size - f.n) // 2, (size - f.n) // 2 + f.n
    P = 480
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        big = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = big = ImageFont.load_default()
    W, H = 3 * P + 40, 2 * (P + 34) + 50
    canvas = Image.new("RGB", (W, H), "black")
    dr = ImageDraw.Draw(canvas)
    dr.text((12, 12), f"{a.set_id.rsplit('-', 2)[0]}   epochs {i}, {k}, {j}   held-out gain on this frame: "
            f"{gain:+.3f} bits/photon over the linear baseline  ({int(nph):,} photons, model {a.label or 'step ' + str(ck['step'])})",
            fill="white", font=big)
    for n, (img, title) in enumerate(panels):
        im = (rgb(img, scale)[lo:hi, lo:hi][::-1] * 255).astype(np.uint8)
        im = Image.fromarray(im).resize((P, P), Image.NEAREST)
        x0, y0 = 10 + (n % 3) * (P + 10), 50 + (n // 3) * (P + 34)
        dr.text((x0, y0), title, fill="white", font=font)
        canvas.paste(im, (x0, y0 + 28))
    out = a.out or str(OUT / "runs" / "v1" / f"example_{a.set_id.split('-2026')[0]}_{i}_{k}_{j}.png")
    canvas.save(out)
    print(out, f"gain {gain:+.4f} bits/photon over {int(nph)} photons; t={t:.3f}; years "
               f"{f.years[i]:.2f} {f.years[k]:.2f} {f.years[j]:.2f}")


if __name__ == "__main__":
    main()
