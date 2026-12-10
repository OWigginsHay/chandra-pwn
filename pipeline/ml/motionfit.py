"""Windowed motion fit: one smooth motion field per observing campaign, fitted to all its epochs at once.

  python -m pipeline.ml.motionfit <set> --epochs 14-21 [--grid 8] [--iters 800]

Model for the epochs e in a window, with dt_e = years from the window's centre:

  expected photons_e(x, band) = exposure_e(x) * R_band(x - v(x) dt_e) * exp(g(x) dt_e)

  R  reference brightness at the window centre (8 bands, full resolution)
  v  motion in pixels per year, the same for all bands, on a coarse grid (--grid px) and
     interpolated, so it is smooth; a light penalty on its gradient keeps it from chasing noise
  g  brightness change per year (same coarse grid): fading or brightening without motion
  (no per-epoch sensitivity term: a window spans months, and the detector barely changes)

Everything is fitted by maximising the Poisson likelihood of every photon in every epoch of the
window. Steady motion is assumed only inside the window, so a different campaign can move
differently.

Test (leave one out): for each epoch k inside the window, fit on the others and predict k.
Compared on the same pixels, in bits per photon of k:
  crossfade  linear blend of the nearest epochs before and after k (the old baseline)
  static     this fit with v = 0 (stack plus brightness trend, no motion)
  motion     the full fit
  network    the v1 network on the nearest pair (for reference)
Every method's prediction is blurred by the best of a few smoothing scales, chosen after the fact
per method, so none wins by being sharper or smoother. Gains are against the crossfade.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from pipeline.ml.data import FieldData
from pipeline.ml.epochs import OUT
from pipeline.ml.net import UNet, blur, features
from pipeline.ml.render import rgb

SIGMAS = (0.0, 1.0, 1.5, 2.0, 3.0)
dev = "cuda"


def load(f: FieldData, eps):
    C = torch.stack([torch.from_numpy(np.asarray(f.C[e], dtype=np.float32)) for e in eps]).to(dev)
    X = torch.stack([torch.from_numpy(np.asarray(f.X[e], dtype=np.float32)) for e in eps]).to(dev)
    P = torch.stack([torch.from_numpy(np.asarray(f.P[e])) for e in eps]).to(dev)
    live = torch.tensor(f.live[list(eps)], dtype=torch.float32, device=dev)
    ok = (X >= 0.3 * live.view(-1, 1, 1)) & ~P
    return C, X, ok


def warp(img, v, dt):
    """img [8,H,W] sampled at x - v(x) dt; v [2,H,W] in px/yr (dy, dx)."""
    H, W = img.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    sy, sx = yy - v[0] * dt, xx - v[1] * dt
    grid = torch.stack([sx / (W - 1) * 2 - 1, sy / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(img[None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]


def fit(C, X, ok, dts, motion=True, grid=8, iters=800, smooth_pen=0.01, log=False):
    """Fit R, v, g, s to epochs (C [E,8,H,W], X [E,H,W], ok [E,H,W]) at times dts [E] (years)."""
    E, B, H, W = C.shape
    m = ok.float()
    rate = (C * m[:, None]).sum(0) / (X * m).sum(0).clamp_min(1)[None]
    floor = 0.05 * rate.mean((1, 2), keepdim=True).clamp_min(1e-12)
    R0 = torch.log(blur(rate[None], 1.0)[0] + floor)
    R = R0.clone().requires_grad_(True)
    # Pixels no epoch observes (off the detector, or piled up everywhere) keep the stack's value:
    # with motion, the warp can still reach them, and left free they drift to absurd values.
    obs = ok.any(0)[None]
    lo_, hi_ = float(R0[obs.expand_as(R0)].min()) - 2, float(R0[obs.expand_as(R0)].max()) + 1
    # The brightness map is lightly blurred (0.7 px) before use. Without this, sampling it at
    # fractional positions lets the fit hide a pixel-scale checkerboard that the warp averages
    # away, and the map then over-predicts wherever it is sampled on the pixel grid.
    eff = lambda: torch.log(blur(torch.exp(torch.where(obs, R, R0).clamp(lo_, hi_))[None], 0.7)[0])
    h, w = math.ceil(H / grid), math.ceil(W / grid)
    vc = torch.zeros(2, h, w, device=dev, requires_grad=motion)
    gc = torch.zeros(1, h, w, device=dev, requires_grad=True)
    ls = torch.zeros(E, B, device=dev, requires_grad=True)
    # Per-epoch sensitivity stays fixed at 1 inside a window (months: the detector barely changes).
    # Left free, it trades off against g and the motion and drifts in a way that doesn't predict.
    params = [{"params": [R], "lr": 0.05}, {"params": [gc], "lr": 0.05}]
    if motion:
        params.append({"params": [vc], "lr": 2.0})
    opt = torch.optim.Adam(params)
    nph = float((C * m[:, None]).sum())
    up = lambda z: F.interpolate(z[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    for it in range(iters):
        v, g = up(vc), up(gc)[0]
        s = ls - ls.mean(0, keepdim=True)
        nll = 0.0
        for e in range(E):
            Re = eff()
            lr_ = (warp(Re, v, dts[e]) if motion else Re) + g * dts[e] + s[e].view(B, 1, 1)
            mu = torch.exp(lr_) * X[e]
            nll = nll + ((mu - C[e] * lr_) * m[e]).sum()
        loss = nll / nph
        if motion:
            loss = loss + smooth_pen * ((vc[:, 1:] - vc[:, :-1]).pow(2).mean() + (vc[:, :, 1:] - vc[:, :, :-1]).pow(2).mean()) / 100
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log and it % 200 == 0:
            print(f"    iter {it}  nll/photon {float(nll) / nph:.5f}", flush=True)
    with torch.no_grad():
        return dict(R=eff().detach(), v=up(vc).detach() if motion else torch.zeros(2, H, W, device=dev),
                    g=up(gc)[0].detach(), s=(ls - ls.mean(0, keepdim=True)).detach())


def predict(p, dt):
    """Log brightness [8,H,W] at time dt (no epoch sensitivity: the mean detector)."""
    return warp(p["R"], p["v"], dt) + p["g"] * dt


def nll(log_rate, c, x, mask):
    mu = torch.exp(log_rate) * x
    return float(((mu - c * log_rate) * mask).sum())


def best_nll(log_rate, c, x, mask):
    """Lowest NLL over smoothing scales of the predicted rate (so sharpness alone can't win)."""
    r = torch.exp(log_rate)
    out = []
    for s in SIGMAS:
        rs = blur(r[None], s)[0] if s > 0 else r
        out.append(nll(torch.log(rs.clamp_min(1e-12)), c, x, mask))
    return min(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--epochs", required=True, help="window, e.g. 14-21 (inclusive)")
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--smooth-pen", type=float, default=0.01)
    ap.add_argument("--leave-every", type=int, default=1, help="test only every Nth inner epoch (speed)")
    ap.add_argument("--ckpt", default=str(OUT / "runs" / "v1" / "last.pt"))
    ap.add_argument("--out")
    a = ap.parse_args()

    f = FieldData(a.set_id)
    lo, hi = (int(v) for v in a.epochs.split("-"))
    eps = list(range(lo, hi + 1))
    years = f.years[eps]
    t0 = float(years.mean())
    print(f"{a.set_id}: epochs {lo}-{hi}, {years[0]:.3f} to {years[-1]:.3f} "
          f"(gaps {', '.join(f'{d:.0f}' for d in np.diff(years) * 365.25)} days)", flush=True)
    C, X, ok = load(f, eps)
    H, W = C.shape[-2:]
    inner = torch.zeros(H, W, dtype=torch.bool, device=dev)
    inner[16:-16, 16:-16] = True

    net = UNet().to(dev)
    net.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
    net.eval()

    rows = []
    for q in range(1, len(eps) - 1, a.leave_every):
        keep = [r for r in range(len(eps)) if r != q]
        dts = torch.tensor(years[keep] - t0, dtype=torch.float32, device=dev)
        dtq = float(years[q] - t0)
        mask = ok[q] & ok[q - 1] & ok[q + 1] & inner
        cq, xq = C[q], X[q] * mask
        nph = float((cq * mask).sum())
        Cs, Xs, oks = C[keep], X[keep], ok[keep]
        mot = fit(Cs, Xs, oks, dts, True, a.grid, a.iters, a.smooth_pen)
        sta = fit(Cs, Xs, oks, dts, False, a.grid, a.iters)
        # Crossfade of the nearest neighbours, and the v1 network on that pair.
        i, j = q - 1, q + 1
        t = float((years[q] - years[i]) / (years[j] - years[i]))
        b = {}
        for name, e in (("i", i), ("j", j), ("k", q)):
            b[f"c_{name}"], b[f"x_{name}"] = C[e][None], X[e][None]
            b[f"o_{name}"] = torch.from_numpy(np.asarray(f.O[eps[e]], dtype=np.float32)).to(dev)[None]
            b[f"p_{name}"] = torch.from_numpy(np.asarray(f.P[eps[e]])).to(dev)[None]
            b[f"live_{name}"] = torch.tensor([f.live[eps[e]]], dtype=torch.float32, device=dev)
        b["t"] = torch.tensor([t], device=dev)
        b["span"] = torch.tensor([float(years[j] - years[i])], device=dev)
        with torch.no_grad():
            Hp = math.ceil(H / 16) * 16
            pad = lambda z: F.pad(z, (0, Hp - W, 0, Hp - H))
            bp = {k: (pad(v) if v.dim() >= 3 else v) for k, v in b.items()}
            x, lb, _ = features(bp, 0.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dnet = net(x)
            cross = lb[0, :, :H, :W]
            x3, lb3, _ = features(bp, 3.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d3 = net(x3)
            netlr = (lb3 + d3.float())[0, :, :H, :W]
        # The fits predict the mean detector; give them epoch q's sensitivity as the average of
        # its neighbours' fitted ones (the crossfade gets the same implicitly).
        sq = 0.5 * (mot["s"][q - 1] + mot["s"][q]) if q < len(keep) else mot["s"][q - 1]
        ssq = 0.5 * (sta["s"][q - 1] + sta["s"][q]) if q < len(keep) else sta["s"][q - 1]
        with torch.no_grad():
            r = dict(
                crossfade=best_nll(cross, cq, xq, mask),
                static=best_nll(predict(sta, dtq) + ssq.view(-1, 1, 1), cq, xq, mask),
                motion=best_nll(predict(mot, dtq) + sq.view(-1, 1, 1), cq, xq, mask),
                network=best_nll(netlr, cq, xq, mask),
            )
        g = {k: (r["crossfade"] - v) / math.log(2) / max(nph, 1) for k, v in r.items()}
        vmax = float(mot["v"].norm(dim=0)[mask].quantile(0.99))
        rows.append(dict(epoch=eps[q], year=float(years[q]), photons=int(nph), **{k: round(v, 4) for k, v in g.items()},
                         v99_px_per_yr=round(vmax, 1)))
        print(f"  leave out {eps[q]} ({years[q]:.3f}): {int(nph):,} photons  bits/photon vs crossfade: "
              f"static {g['static']:+.4f}  motion {g['motion']:+.4f}  network {g['network']:+.4f}   "
              f"|v| 99th pct {vmax:.2f} px/yr", flush=True)

    tot = sum(r["photons"] for r in rows)
    summ = {k: round(sum(r[k] * r["photons"] for r in rows) / tot, 4) for k in ("static", "motion", "network")}
    print(f"  photon-weighted mean vs crossfade: {summ}")

    # Fit on every epoch of the window, for the picture.
    dts = torch.tensor(years - t0, dtype=torch.float32, device=dev)
    full = fit(C, X, ok, dts, True, a.grid, a.iters, a.smooth_pen, log=True)
    tag = a.out or str(OUT / "runs" / "motionfit" / f"{a.set_id.split('-2026')[0]}_{lo}-{hi}")
    (OUT / "runs" / "motionfit").mkdir(parents=True, exist_ok=True)
    json.dump(dict(set=a.set_id, epochs=[lo, hi], rows=rows, mean=summ), open(tag + ".json", "w"), indent=1)
    draw(f, full, X, ok, years, t0, a, tag + ".png", summ)
    print(tag + ".png")


def draw(f, p, X, ok, years, t0, a, out, summ):
    """Reference image with the fitted motion as arrows (length = motion over the whole window)."""
    H, W = p["R"].shape[-2:]
    cover = ok.any(0)
    with torch.no_grad():
        mu = (torch.exp(p["R"]) * float(np.median(f.live))).cpu().numpy() * cover.cpu().numpy()
    tot = mu.sum(0)
    scale = max(float(np.percentile(tot[tot > 0], 50)), 0.05) / 3
    P = 900
    img = (rgb(mu, scale)[::-1] * 255).astype(np.uint8)
    im = Image.fromarray(img).resize((P, P), Image.BICUBIC)
    dr = ImageDraw.Draw(im)
    v = p["v"].cpu().numpy()
    span = float(years[-1] - years[0])
    k = P / W
    step = max(6, W // 40)
    m = cover.cpu().numpy()
    bright = tot > np.percentile(tot[m], 60)
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            if not (m[y, x] and bright[y, x]):
                continue
            dy, dx = v[0, y, x] * span, v[1, y, x] * span
            if math.hypot(dx, dy) < 0.5:
                continue
            x0, y0 = x * k, (H - 1 - y) * k
            x1, y1 = x0 + dx * k * 3, y0 - dy * k * 3
            dr.line((x0, y0, x1, y1), fill=(80, 220, 255), width=2)
            dr.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), fill=(80, 220, 255))
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    canvas = Image.new("RGB", (P, P + 70), "black")
    canvas.paste(im, (0, 70))
    d2 = ImageDraw.Draw(canvas)
    d2.text((10, 8), f"{a.set_id.rsplit('-', 2)[0]}  {years[0]:.2f}-{years[-1]:.2f}: fitted motion over the window "
            f"(arrows x3)", fill="white", font=font)
    d2.text((10, 36), "leave-one-out bits/photon vs crossfade: " + ", ".join(f"{k} {v:+.4f}" for k, v in summ.items()),
            fill="#ffb347", font=font)
    canvas.save(out)


if __name__ == "__main__":
    main()
