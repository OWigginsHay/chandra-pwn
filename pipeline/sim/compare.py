"""Side-by-side stacks of real and simulated sets, same colour mapping, for eyeballing realism.

  python -m pipeline.sim.compare crab-pulsar-20261206-024641 sim-crab-0000 sim-crab-0001 --out data/ml/cmp-crab.png
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from pipeline.sim.calibrate import load
from pipeline.sim.preview import GROUPS

W = 400


def stack_rgb(set_id: str, fov_px: int | None = None) -> np.ndarray:
    C, E, _, _ = load(set_id)
    Ct, Et = C.sum(0), E.sum(0)
    ok = Et > 0.3 * Et.max()
    F = np.stack([np.where(ok, Ct[list(g)].sum(0) / np.maximum(Et, 1e-9), 0) for g in GROUPS], -1)
    n = F.shape[0]
    if fov_px and fov_px < n:
        a = (n - fov_px) // 2
        F = F[a:a + fov_px, a:a + fov_px]
    tot = F.sum(-1)
    bg = np.percentile(tot[tot > 0], 5)
    sc = (np.percentile(tot, 99.7) - bg) / 50
    x = np.arcsinh(np.clip(F - bg / 3, 0, None) / sc) / np.arcsinh(50)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--fov", type=int, default=244, help="crop to this many pixels (real Crab set is 244)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = Image.new("RGB", (W * len(a.sets), W))
    for i, s in enumerate(a.sets):
        im = Image.fromarray(stack_rgb(s, a.fov)).resize((W, W), Image.BILINEAR)
        ImageDraw.Draw(im).text((5, 5), s, fill=(255, 255, 0))
        o.paste(im, (W * i, 0))
    o.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
