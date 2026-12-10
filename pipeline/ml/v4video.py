"""Timelapse from a v4 checkpoint: the rate head's prediction at every frame's date, with fresh Poisson photons.

  python -m pipeline.ml.v4video <set> [--ckpt data/ml/runs/v4c/last.pt --years-per-second 1]

Each frame runs the whole field through v4 once (it is convolutional; the field is padded to a
multiple of 16). Context: the nearest 4 registered epochs on each side of the frame's date that cover at
least 20% of the field, as in training. Target: a full-field observation at the deepest epoch's live time,
on axis, unpiled, 3.2 s frames, with the detector sensitivity divided out so colours look as if one
detector took every frame. The expected counts are blended in log over a short Gaussian in frames
(--smooth), then each frame draws fresh Poisson photons at --exposure ks.

Known limits of this first renderer: the context set changes when the date passes an observation, so
there can be a small jump there (the frame blend softens it); real-epoch frames are predictions too
(the epoch itself is not in its own context).
Left: the latest real observation. Right: the model. Colour: red 0.5-2, green 2-4, blue 4-8 keV.
"""
from __future__ import annotations

import argparse
import math
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pipeline.ml.epochs import OUT
from pipeline.ml.v4data import NCTX, DEFAULT_FRAMETIME, V4Field
from pipeline.ml.v4net import V4
from pipeline.ml.video import date_str, to_rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--ckpt", default=str(OUT / "runs" / "v4c" / "last.pt"))
    ap.add_argument("--years-per-second", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--smooth", type=float, default=1.5, help="Gaussian sigma over frames, for the expected counts")
    ap.add_argument("--exposure", type=float, help="ks of exposure for drawn frames (default: median epoch)")
    ap.add_argument("--draw", choices=("fresh", "expected"), default="fresh")
    ap.add_argument("--panel", type=int, default=720)
    ap.add_argument("--note", default="")
    ap.add_argument("--min-cover", type=float, default=0.2, help="context exposure share below which a pixel is left black")
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"

    fld = V4Field(a.set_id)
    f = fld.f
    n = f.n
    S = int(math.ceil(n / 16) * 16)
    idx = fld.idx
    years = fld.years
    ref = int(idx[np.argmax(f.live[idx])])

    model = V4().to(dev)
    ck = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"checkpoint step {ck['step']}, field {n} px -> {S}, {len(idx)} registered epochs "
          f"{years[idx[0]]:.2f}-{years[idx[-1]]:.2f}", flush=True)

    # Epoch arrays once, on the GPU.
    arr = {}
    for e in idx:
        c, x, o, p = fld.epoch_arrays(e, n // 2, n // 2, S)
        arr[int(e)] = tuple(torch.from_numpy(np.ascontiguousarray(v)).to(dev) for v in (c, x, o, p))
    cover = {int(e): float((arr[int(e)][1] > 0).float().mean()) * (S * S) / (n * n) for e in idx}

    def context(T):
        before = [int(e) for e in idx[::-1] if years[e] < T and cover[int(e)] >= 0.2][:NCTX]
        after = [int(e) for e in idx if years[e] >= T and cover[int(e)] >= 0.2][:NCTX]
        return sorted(before + after, key=lambda e: years[e])

    def gain_at(T, ctx):
        lg = np.log(fld.gain[ctx])
        yrs = years[ctx]
        o = np.argsort(yrs)
        return np.exp(np.array([np.interp(T, yrs[o], lg[o, b]) for b in range(8)]))

    N = 2 * NCTX
    Lref = float(f.live[ref])
    xt = torch.zeros(1, S, S, device=dev)
    pad = S // 2 - n // 2  # where window(..., n // 2, n // 2, S) puts the field
    xt[0, pad:pad + n, pad:pad + n] = Lref

    @torch.no_grad()
    def predict(T):
        ctx = context(T)
        b = {
            "c": torch.zeros(1, N, 8, S, S, device=dev), "x": torch.zeros(1, N, S, S, device=dev),
            "o": torch.zeros(1, N, S, S, device=dev), "p": torch.zeros(1, N, S, S, dtype=torch.bool, device=dev),
            "live": torch.ones(1, N, device=dev), "ft": torch.full((1, N), DEFAULT_FRAMETIME, device=dev),
            "g": torch.ones(1, N, 8, device=dev), "dt": torch.zeros(1, N, device=dev),
            "valid": torch.zeros(1, N, dtype=torch.bool, device=dev),
        }
        for k, e in enumerate(ctx):
            c, x, o, p = arr[e]
            b["c"][0, k], b["x"][0, k], b["o"][0, k], b["p"][0, k] = c, x, o, p
            b["live"][0, k], b["ft"][0, k] = float(f.live[e]), float(fld.frametime[e])
            b["g"][0, k] = torch.tensor(fld.gain[e], device=dev, dtype=torch.float32)
            b["dt"][0, k], b["valid"][0, k] = float(years[e] - T), True
        g = gain_at(T, ctx)
        b.update(ct=torch.zeros(1, 8, S, S, device=dev), xt=xt, ot=torch.zeros(1, S, S, device=dev),
                 pt=torch.zeros(1, S, S, dtype=torch.bool, device=dev), livet=torch.tensor([Lref], device=dev),
                 ftt=torch.tensor([DEFAULT_FRAMETIME], device=dev),
                 gt=torch.tensor(g[None], device=dev, dtype=torch.float32))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c4 = model.context(b)
            lam = model.rate(c4)[0].float()
        lam = lam / torch.tensor(g, device=dev, dtype=torch.float32).view(8, 1, 1)  # one detector for all frames
        # Only where the moved context actually has data: elsewhere the model falls back to the crop's mean
        # rate, which training never scored (targets were only pixels the target epoch covered).
        known = c4["cov"][0, 0].float() > a.min_cover
        return torch.log(lam.clamp_min(1e-8)).half(), float(c4["v"].norm(dim=1)[0][xt[0] > 0].median()), known

    t0, t1 = years[idx[0]], years[idx[-1]]
    NF = int((t1 - t0) / a.years_per_second * a.fps)
    frames_T = np.linspace(t0 + 1e-4, t1 - 1e-4, NF)
    L = a.exposure * 1e3 if a.exposure else float(np.median(f.live[idx]))
    r = int(math.ceil(3 * a.smooth)) if a.smooth > 0 else 0
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / max(a.smooth, 1e-9)) ** 2) if r else np.ones(1)

    # Display scale from the deepest epoch.
    c, x, _, _ = arr[ref]
    ref_rate = c / x.clamp_min(1)[None] * (x > 0)[None] * L
    tot = ref_rate.sum(0)
    scale = float(torch.quantile(tot[tot > 0], 0.5)) / 3
    try:
        font = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()
    PW = a.panel
    W, H = 2 * PW + 30, PW + 150
    name = a.set_id.rsplit("-", 2)[0]
    out = a.out or str(OUT / "runs" / "v4c" / f"timelapse_{name}_step{ck['step']}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "18", "-preset", "slow", out], stdin=subprocess.PIPE)
    gen = torch.Generator(device=dev).manual_seed(0)
    bar_x0, bar_x1, bar_y = 15, W - 15, PW + 105
    cache = {}
    for fi, T in enumerate(frames_T):
        win = np.clip(np.arange(fi - r, fi + r + 1), 0, NF - 1)
        for ii in set(win.tolist()):
            if ii not in cache:
                cache[ii] = predict(frames_T[ii])
        for ii in [q for q in cache if q < fi - r]:
            del cache[ii]
        lg = sum(float(kk) * cache[ii][0].float() for kk, ii in zip(k, win)) / k.sum()
        rate = torch.exp(lg) * (L / Lref) * (xt[0] > 0)[None] * cache[fi][2][None]
        shown = torch.poisson(rate, generator=gen) if a.draw == "fresh" else rate
        if fi % 30 == 0:
            print(f"frame {fi}/{NF}  {date_str(T)}  context {len(context(T))}  median |v| {cache[fi][1]:.2f} px/yr",
                  flush=True)
        last = max([int(e) for e in idx if years[e] <= T] or [int(idx[0])])
        c, x, _, _ = arr[last]
        g = torch.tensor(fld.gain[last], dtype=torch.float32, device=dev).view(8, 1, 1)
        real = c / x.clamp_min(1)[None] * (x > 0)[None] * L / g

        canvas = Image.new("RGB", (W, H), "black")
        dr = ImageDraw.Draw(canvas)
        right = f"v4 model: fresh photon draw each frame, {L / 1e3:.0f} ks" if a.draw == "fresh" else "v4 model (expected)"
        for col, (img, title) in enumerate(((to_rgb(real, scale), f"latest real observation: {date_str(years[last])}"),
                                            (to_rgb(shown, scale), right))):
            im = Image.fromarray(img[pad:pad + n, pad:pad + n]).resize((PW, PW), Image.BICUBIC)
            canvas.paste(im, (10 + col * (PW + 10), 40))
            dr.text((12 + col * (PW + 10), 10), title, fill="white", font=font)
        dr.text((12, PW + 50), f"{name}   {date_str(T)}   {a.note}", fill="#ffb347", font=font)
        dr.text((W - 640, PW + 55), f"checkpoint step {ck['step']}; ticks = real observations", fill="#999", font=small)
        dr.line((bar_x0, bar_y, bar_x1, bar_y), fill="#555", width=2)
        for e in idx:
            xx = bar_x0 + (years[e] - t0) / (t1 - t0) * (bar_x1 - bar_x0)
            dr.line((xx, bar_y - 8, xx, bar_y + 8), fill="#ddd", width=2)
        for yr in range(int(math.ceil(t0)), int(t1) + 1):
            xx = bar_x0 + (yr - t0) / (t1 - t0) * (bar_x1 - bar_x0)
            dr.text((xx - 18, bar_y + 14), str(yr), fill="#888", font=small)
        xx = bar_x0 + (T - t0) / (t1 - t0) * (bar_x1 - bar_x0)
        dr.polygon([(xx - 8, bar_y - 18), (xx + 8, bar_y - 18), (xx, bar_y - 4)], fill="#ffb347")
        ff.stdin.write(np.asarray(canvas).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out)


if __name__ == "__main__":
    main()
