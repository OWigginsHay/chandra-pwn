"""Known-answer test: one moving knot (A) vs two fixed knots trading brightness (B).

Both have the same total flux and the same centroid at every epoch: in A the knot sits at
x1 + f (x2 - x1); in B knots at x1 and x2 carry 1 - f and f. Only the width along the line differs:
    w_A^2 = s^2,   w_B^2 = s^2 + f (1 - f) (x2 - x1)^2.
Both go through the real observation model (PSF, exposure, pile-up, Poisson). B1509-58's outer arc shifted
1.0 +- 0.2" in 3 years and the observers could not tell which case it was (DeLaney et al. 2006).

  python -m pipeline.sim.knot_test --sep 2 6 --counts 300 3000 --out data/ml/journey/knot-test.png
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from pipeline.sim.observe import observe

N = 96


def scene(xs, ws, n=N):
    yy, xx = np.indices((n, n), dtype=float) - n / 2
    img = np.zeros((n, n))
    for x, w in zip(xs, ws):
        img += w * np.exp(-0.5 * ((xx - x) ** 2 + yy ** 2) / 0.6 ** 2) / (2 * np.pi * 0.6 ** 2)
    return img


def moments(c, n=N):
    yy, xx = np.indices(c.shape, dtype=float) - n / 2
    m = (np.abs(yy) < 4) & (np.abs(xx) < 12)
    w = c * m
    s = w.sum()
    cx = (w * xx).sum() / s
    return cx, np.sqrt((w * (xx - cx) ** 2).sum() / s), s


def run(sep, counts, epochs=9, trials=40, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = -sep / 2, sep / 2
    f = np.linspace(0, 1, epochs)
    spec = np.ones(8) / 8
    out = {"A": np.zeros((trials, epochs, 2)), "B": np.zeros((trials, epochs, 2))}
    live = 20e3
    for case in ("A", "B"):
        for e, fe in enumerate(f):
            img = scene([x1 + fe * sep], [1.0]) if case == "A" else scene([x1, x2], [1 - fe, fe])
            rate = spec[:, None, None] * img[None] * counts / live + 1e-7
            ep = dict(year=2005.0, livetime=live, frametime=3.2, roll_deg=0.0, instrument="S", tgt_px=[0.0, 0.0])
            for k in range(trials):
                c, *_ = observe(rng, rate, ep)
                cx, w, _ = moments(c.sum(0).astype(float))
                out[case][k, e] = (cx, w)
    return f, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sep", type=float, nargs="+", default=[2.0, 6.0], help="x2 - x1 in pixels")
    ap.add_argument("--counts", type=float, nargs="+", default=[300, 3000], help="knot photons per epoch")
    ap.add_argument("--out", default="data/ml/journey/knot-test.png")
    a = ap.parse_args()
    PW, PH, M = 460, 300, 46
    canvas = Image.new("RGB", (PW * len(a.sep), PH * len(a.counts) + 24), "white")
    ImageDraw.Draw(canvas).text((6, 6), "Moving knot (blue) vs two knots trading light (orange), through the Chandra model. "
                                "Same centroid; only width differs. Bands: 16-84%.", fill="black")
    for i, cnt in enumerate(a.counts):
        for j, sep in enumerate(a.sep):
            f, out = run(sep, cnt)
            im = Image.new("RGB", (PW, PH), "white")
            d = ImageDraw.Draw(im)
            allw = np.concatenate([out["A"][:, :, 1].ravel(), out["B"][:, :, 1].ravel()])
            lo, hi = np.percentile(allw, [1, 99])
            X = lambda v: M + v * (PW - 2 * M)
            Y = lambda v: PH - M - (v - lo) / max(hi - lo, 1e-9) * (PH - 2 * M - 30)
            d.rectangle((M, 30, PW - M, PH - M), outline="grey")
            for case, col in (("A", (31, 119, 180)), ("B", (255, 127, 14))):
                w = out[case][:, :, 1]
                p16, p84 = np.percentile(w, [16, 84], 0)
                poly = [(X(x), Y(v)) for x, v in zip(f, p84)] + [(X(x), Y(v)) for x, v in zip(f[::-1], p16[::-1])]
                lite = tuple(int(255 - 0.3 * (255 - c)) for c in col)
                d.polygon(poly, fill=lite)
                d.line([(X(x), Y(v)) for x, v in zip(f, w.mean(0))], fill=col, width=3)
            for v in np.linspace(lo, hi, 4):
                d.text((4, Y(v) - 6), f"{v:.2f}", fill="black")
            d.text((M, PH - M + 6), "f = 0 ... fraction of the way ... 1", fill="black")
            d.text((4, 30 - 12), "width (px)", fill="black")
            mid = len(f) // 2
            gap = out["B"][:, mid, 1].mean() - out["A"][:, mid, 1].mean()
            sd = np.hypot(out["B"][:, mid, 1].std(), out["A"][:, mid, 1].std())
            cdiff = np.abs(out["A"][:, :, 0].mean(0) - out["B"][:, :, 0].mean(0)).max()
            d.text((M + 4, 4), f"{sep:g} px apart ({sep * 0.492:.1f}\"), {cnt:g} photons/epoch", fill="black")
            d.text((M + 4, 16), f"mid-way width gap {gap:.2f} px = {gap / max(sd, 1e-9):.1f} sigma (1 epoch); centroid gap {cdiff:.2f} px", fill="black")
            canvas.paste(im, (PW * j, 24 + PH * i))
            print(f"sep {sep} counts {cnt}: width gap {gap:.3f} px, {gap / max(sd, 1e-9):.2f} sigma, centroid gap {cdiff:.3f}")
    canvas.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
