"""Compare ways of predicting one hidden epoch: one endpoint pair, or every pair around it.

  python -m pipeline.ml.ensemble <set> --k K [--ckpt data/ml/runs/v1/last.pt]

For target epoch k there are A earlier and B later epochs, so A x B endpoint pairs (i, j). Each
pair gives the network's prediction of k's log brightness. Combinations scored here:

  widest pair      i = first epoch, j = last epoch (what render.py shows)
  nearest pair     i = k-1, j = k+1
  all pairs, mean  plain average of log brightness over every pair that covers the pixel
  all pairs, 1/span  the same, weighted by 1 / (years between the pair's endpoints)

The averages are taken in log brightness (a geometric mean), not by multiplying likelihoods. Pairs
that share an endpoint share its photon noise, so they are not independent evidence.

Disagreement map: how much the pairs' expected photon counts differ, in units of the photon noise
at that pixel (std over pairs / sqrt(mean)). Above 1, the pairs disagree by more than counting noise:
something there changed between epochs.

Scores are bits per target photon over the widest pair's linear baseline, all on one pixel mask.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pipeline.ml.data import FieldData
from pipeline.ml.epochs import OUT
from pipeline.ml.net import UNet, blur, features, poisson_nll
from pipeline.ml.render import rgb, year_str
from pipeline.ml.train import to_batch


def heat(v, vmax):
    """Disagreement colour map: black, purple, orange, pale yellow."""
    x = np.clip(v / vmax, 0, 1)[..., None]
    stops = np.array([[0, 0, 0], [0.35, 0.05, 0.55], [0.95, 0.45, 0.1], [1, 1, 0.75]])
    pos = x * (len(stops) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(stops) - 2)
    f = pos - lo
    return stops[lo[..., 0]] * (1 - f) + stops[lo[..., 0] + 1] * f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--ckpt", default=str(OUT / "runs" / "v1" / "last.pt"))
    ap.add_argument("--label", default="step 4000")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"

    f = FieldData(a.set_id)
    k = a.k
    size = int(math.ceil(f.n / 16) * 16)
    model = UNet().to(dev)
    ck = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()

    def run(i, j):
        d = f.crop(i, k, j, f.n // 2, f.n // 2, size)
        t = (f.years[k] - f.years[i]) / (f.years[j] - f.years[i])
        b = to_batch([(d, float(t), float(f.years[j] - f.years[i]),
                       {"i": f.live[i], "k": f.live[k], "j": f.live[j]})])
        b = {kk: v.to(dev) for kk, v in b.items()}
        with torch.no_grad():
            x, lb, usable = features(b)
            delta = model(x)
        return b, lb[0], (lb + delta)[0], usable[0]

    pairs = [(i, j) for i in range(k) for j in range(k + 1, f.F)]
    i0, j0 = 0, f.F - 1
    b, lb_wide, lr_wide, use_wide = run(i0, j0)
    ck_, xk = b["c_k"][0], b["x_k"][0]
    mask = (xk > 0) & ~b["p_k"][0] & ~b["p_i"][0] & ~b["p_j"][0] & use_wide
    nph = float((ck_ * mask).sum())

    def gain(lr):
        base = poisson_nll(lb_wide[None], ck_[None], xk[None], mask[None]).item()
        mod = poisson_nll(lr[None], ck_[None], xk[None], mask[None]).item()
        return (base - mod) / math.log(2) / max(nph, 1)

    # Accumulate every pair: weighted sums of log brightness, and of expected counts for the spread.
    H = size
    s_u = torch.zeros(8, H, H, device=dev); n_u = torch.zeros(H, H, device=dev)
    s_w = torch.zeros(8, H, H, device=dev); n_w = torch.zeros(H, H, device=dev)
    m1 = torch.zeros(H, H, device=dev); m2 = torch.zeros(H, H, device=dev)
    per_pair = []
    nearest = None
    for i, j in pairs:
        _, lb, lr, use = run(i, j)
        span = f.years[j] - f.years[i]
        w = 1.0 / max(span, 0.05)
        u = use.float()
        s_u += lr * u; n_u += u
        s_w += lr * u * w; n_w += u * w
        mu = blur((torch.exp(lr).sum(0) * xk)[None, None], 1.5)[0, 0]
        m1 += mu * u * w; m2 += mu * mu * u * w
        per_pair.append((i, j, span, gain(lr), gain(lb)))
        if (i, j) == (k - 1, k + 1):
            nearest = (lb, lr)
    if nearest is None:  # target is first or last between; use the closest pair that exists
        i, j = max(range(k)), min(range(k + 1, f.F))
        nearest = run(i, j)[1:3]
    fallback = lr_wide
    lr_mean = torch.where(n_u > 0, s_u / n_u.clamp_min(1e-9), fallback)
    lr_w = torch.where(n_w > 0, s_w / n_w.clamp_min(1e-9), fallback)
    mean_mu = m1 / n_w.clamp_min(1e-9)
    var_mu = (m2 / n_w.clamp_min(1e-9) - mean_mu ** 2).clamp_min(0)
    dis = (torch.sqrt(var_mu) / torch.sqrt(mean_mu.clamp_min(0.02))).cpu().numpy()
    dis *= (n_u > 1).cpu().numpy() * (xk > 0).cpu().numpy()

    results = [
        ("widest pair, linear", gain(lb_wide)),
        ("widest pair, model", gain(lr_wide)),
        ("nearest pair, linear", gain(nearest[0])),
        ("nearest pair, model", gain(nearest[1])),
        (f"all {len(pairs)} pairs, mean", gain(lr_mean)),
        (f"all {len(pairs)} pairs, 1/span", gain(lr_w)),
    ]
    print(f"{a.set_id}: target epoch {k} ({f.years[k]:.2f}), {k} earlier x {f.F - k - 1} later = {len(pairs)} pairs, "
          f"{int(nph):,} photons scored")
    for name, g in results:
        print(f"  {name:26s} {g:+.4f} bits/photon")
    print("  per pair (i, j, span yr, model gain, linear gain), nearest spans first:")
    for i, j, s, g, gl in sorted(per_pair, key=lambda r: r[2])[:6]:
        print(f"    {i:2d} {j:2d} {s:6.2f} {g:+.4f} {gl:+.4f}")
    print(f"  disagreement: {100 * float((dis > 1).mean()):.1f}% of covered pixels above photon noise")

    # Render.
    def exp_counts(lr):
        return (torch.exp(lr) * xk[None]).cpu().numpy()
    tot = ck_.sum(0).cpu().numpy()
    scale = max(float(np.percentile(tot[tot > 0], 50)), 0.05) / 3
    lo, hi = (size - f.n) // 2, (size - f.n) // 2 + f.n
    gen = np.random.default_rng(0).poisson(exp_counts(lr_w))
    g = dict(results)
    panels = [
        (rgb(ck_.cpu().numpy(), scale), f"real, hidden  {year_str(f.years[k])}"),
        (rgb(exp_counts(lr_wide), scale), f"1 sample: widest pair  {g['widest pair, model']:+.3f}"),
        (rgb(exp_counts(nearest[1]), scale), f"1 sample: nearest pair  {g['nearest pair, model']:+.3f}"),
        (rgb(exp_counts(lr_mean), scale), f"{len(pairs)} pairs averaged  {g[results[4][0]]:+.3f}"),
        (rgb(exp_counts(lr_w), scale), f"{len(pairs)} pairs, 1/span weights  {g[results[5][0]]:+.3f}"),
        (rgb(gen, scale), "generated draw from 1/span average"),
        (heat(dis, 3.0), "disagreement (x photon noise, 0 to 3)"),
        (rgb(exp_counts(lb_wide), scale), f"widest pair, plain linear  {0:+.3f}"),
    ]
    P = 400
    try:
        font = ImageFont.truetype("arial.ttf", 17)
        big = ImageFont.truetype("arial.ttf", 19)
    except OSError:
        font = big = ImageFont.load_default()
    canvas = Image.new("RGB", (4 * (P + 10) + 10, 2 * (P + 32) + 58), "black")
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 10), f"{a.set_id.rsplit('-', 2)[0]}  target {year_str(f.years[k])}: {k} earlier x {f.F - k - 1} later "
            f"epochs = {len(pairs)} pairs.  Numbers: bits/photon over the widest pair's linear baseline "
            f"(model {a.label})", fill="white", font=big)
    for n, (img, title) in enumerate(panels):
        im = (img[lo:hi, lo:hi][::-1] * 255).astype(np.uint8)
        im = Image.fromarray(im).resize((P, P), Image.NEAREST)
        x0, y0 = 10 + (n % 4) * (P + 10), 46 + (n // 4) * (P + 32)
        dr.text((x0, y0), title, fill="white", font=font)
        canvas.paste(im, (x0, y0 + 26))
    out = a.out or str(OUT / "runs" / "v1" / f"ensemble_{a.set_id.split('-2026')[0]}_{k}.png")
    canvas.save(out)
    print(out)


if __name__ == "__main__":
    main()
