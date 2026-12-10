"""Smooth in-between video of a field: the model's prediction at every video frame's date.

  python -m pipeline.ml.video <set> [--seconds 3 --fps 60 --pairs 4]

Frames. At a date T, pairs of real epochs (i before T, j after T) each predict the field; the
--pairs nearest epochs on each side are used. Each pair is weighted by 1 / ((T - y_i + e)(y_j - T + e)),
so pairs whose endpoints are close to T dominate. As T reaches an observation, the pairs that end
or start there take nearly all the weight on both sides, so the frame passes through that
observation instead of jumping. What jump is left is blended by a short Gaussian over frames
(--smooth, in frames). Averages are in log brightness.

Colour. Chandra's soft-band sensitivity fell over the years (contamination on the detector). Each
epoch's sensitivity per band is measured from the field itself (its band rates against the
reference epoch's, over pixels both cover) and divided out, so colours look as if one detector
took every frame. This also removes any real change in the field's total spectrum.

The target's coverage and pointing inputs come from one fixed reference epoch (the deepest).
Pacing: constant years per second by default (--pacing linear, --years-per-second sets the
length), or half real time and half one step per epoch (--pacing mixed). Left: the latest real observation. Right: the model.
Colour: red 0.5-2, green 2-4, blue 4-8 keV.
"""
from __future__ import annotations

import argparse
import math
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pipeline.ml.data import FieldData
from pipeline.ml.epochs import OUT
from pipeline.ml.net import UNet, blur, features

GROUPS = ((0, 1, 2, 3), (4, 5), (6, 7))


def to_rgb(rate, scale):
    """[8,H,W] tensor -> [H,W,3] uint8 numpy, asinh stretch."""
    t = blur(rate[None].float(), 1.0)[0]
    out = torch.stack([t[list(g)].sum(0) for g in GROUPS], -1)
    out = torch.clamp(torch.asinh(out / scale) / math.asinh(40.0), 0, 1)
    return (out.flip(0) * 255).byte().cpu().numpy()


def poisson_icdf(mu, u):
    """Poisson draw with given uniforms u: the smallest n with CDF(n; mu) >= u. Keeping u fixed
    from frame to frame makes the draws coherent: a pixel's count changes only when mu moves."""
    out = torch.zeros_like(mu)
    small = mu <= 40
    m = torch.where(small, mu, torch.zeros_like(mu))
    pmf = torch.exp(-m)
    cdf = pmf.clone()
    n_ = torch.zeros_like(mu)
    for n in range(1, 120):
        done = cdf >= u
        pmf = pmf * m / n
        n_ = torch.where(done, n_, n_ + 1)
        cdf = cdf + pmf
    out = torch.where(small, n_, out)
    # Large mu: normal approximation with the same uniforms.
    z = torch.special.ndtri(u.clamp(1e-6, 1 - 1e-6))
    big = torch.clamp(torch.round(mu + torch.sqrt(mu) * z), min=0)
    return torch.where(small, out, big)


def date_str(y):
    yr = int(y)
    return str(np.datetime64(f"{yr}-01-01") + np.timedelta64(int((y - yr) * 365.25), "D"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--ckpt", default=str(OUT / "runs" / "v1" / "last.pt"))
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.01, help="years added to each endpoint distance")
    ap.add_argument("--smooth", type=float, default=1.5, help="Gaussian sigma over frames")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--colour-ref", type=int, help="epoch whose detector colours to match (default: the middle epoch)")
    ap.add_argument("--panel", type=int, default=720)
    ap.add_argument("--out")
    ap.add_argument("--draw", choices=("expected", "coherent", "independent"), default="coherent",
                    help="expected brightness, or photons drawn from it (same random numbers every frame, or new ones)")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="coherent draws: keep a pixel's photons until the local brightness (all bands, ~50 px "
                         "area) has changed by more than this many photon-noise sigmas; 0 redraws every frame")
    ap.add_argument("--denoise", type=float, default=0.0,
                    help="drawn frames: blur faint areas by this many px before drawing, so the endpoints' own "
                         "photon noise in the expected map doesn't shimmer; 0 turns it off")
    ap.add_argument("--max-extra", type=int, default=12, help="most extra per-pixel nearest-covering pairs per frame")
    ap.add_argument("--min-extra-px", type=int, default=200, help="pixels a nearest-covering pair must serve to be run")
    ap.add_argument("--exposure", type=float, help="ks of exposure for drawn frames (default: median epoch)")
    ap.add_argument("--pacing", choices=("linear", "mixed"), default="linear",
                    help="linear: the same years per second throughout; mixed: half real time, half per epoch")
    ap.add_argument("--years-per-second", type=float, help="with linear pacing, sets the length instead of --seconds")
    ap.add_argument("--note", default="", help="extra text after the field name, e.g. 'held out of training'")
    ap.add_argument("--chunk-pixels", type=float, default=4e6, help="pairs per model call x pixels, to bound GPU memory")
    a = ap.parse_args()
    dev = "cuda"

    f = FieldData(a.set_id)
    S = int(math.ceil(f.n / 16) * 16)
    lo, hi = (S - f.n) // 2, (S - f.n) // 2 + f.n
    E = f.F
    C = torch.zeros(E, 8, S, S, device=dev); X = torch.zeros(E, S, S, device=dev)
    O = torch.zeros(E, S, S, device=dev); P = torch.ones(E, S, S, dtype=torch.bool, device=dev)
    for e in range(E):
        c, x, o, p = f.crop(e, e, e, f.n // 2, f.n // 2, S)["i"]
        C[e], X[e], O[e], P[e] = (torch.from_numpy(v).to(dev) for v in (c, x, o, p))
    live = torch.tensor(f.live, dtype=torch.float32, device=dev)
    years = f.years
    ref = int(np.argmax([float((X[e] > 0).sum()) * f.live[e] for e in range(E)]))

    # Per-epoch, per-band sensitivity relative to the reference epoch.
    gain = np.ones((E, 8))
    if not a.no_calibrate:
        for e in range(E):
            m = (X[e] > 0) & (X[ref] > 0) & ~P[e] & ~P[ref]
            re = (C[e][:, m].sum(1) / X[e][m].sum() * m.sum())
            rr = (C[ref][:, m].sum(1) / X[ref][m].sum() * m.sum())
            gain[e] = (re / rr.clamp_min(1e-9)).cpu().numpy()
        cref = E // 2 if a.colour_ref is None else a.colour_ref
        gain = gain / gain[cref]
        print(f"sensitivity vs epoch {cref} ({years[cref]:.2f}), bands 0.5-0.7 ... 5.7-8 keV:")
        for e in (0, cref, E - 1):
            print(f"  {years[e]:.2f}: " + " ".join(f"{g:.2f}" for g in gain[e]))
    lg = np.log(np.clip(gain, 1e-3, None))

    def gain_at(T):
        return torch.tensor(np.exp([np.interp(T, years, lg[:, b]) for b in range(8)]),
                        dtype=torch.float32, device=dev).view(8, 1, 1)

    model = UNet().to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
    model.eval()

    if a.pacing == "linear":
        pos = (years - years[0]) / (years[-1] - years[0])
        if a.years_per_second:
            a.seconds = (years[-1] - years[0]) / a.years_per_second
    else:
        pos = 0.5 * (years - years[0]) / (years[-1] - years[0]) + 0.5 * np.arange(E) / (E - 1)
    N = int(a.seconds * a.fps)
    frames_T = np.clip(np.interp(np.linspace(0, 1, N), pos, years), years[0] + 1e-4, years[-1] - 1e-4)

    chunk = max(1, int(a.chunk_pixels // (S * S)))

    # Where each epoch has usable data (same rule as the network's own endpoint mask, unblurred).
    cov = X >= 0.3 * live.view(-1, 1, 1)
    # The target's coverage: the whole field, at the reference epoch's live time and on-axis
    # sharpness, so every pixel gets a prediction for a hypothetical full-field observation.
    Xk = torch.full((S, S), float(live[ref]), device=dev)
    Ok = torch.zeros(S, S, device=dev)
    Pk = torch.zeros(S, S, dtype=torch.bool, device=dev)

    any_cov = float(cov.any(0).float().mean())

    def nearest_cover(eps_list):
        """Per pixel, the first epoch in eps_list (nearest first) that covers it; -1 if none."""
        out = torch.full((S, S), -1, dtype=torch.long, device=dev)
        for e in eps_list:
            out = torch.where((out < 0) & cov[e], torch.full_like(out, e), out)
        return out

    def predict(n):
        """Log brightness (half precision, on the GPU) and coverage for frame n.

        Pairs: the --pairs nearest epochs on each side (all combinations), plus, for every pixel,
        the pair made of the nearest epoch before and the nearest after that actually cover that
        pixel. So narrow strip observations near T don't leave the rest of the field empty: farther
        epochs that do cover it fill in. Pixels average only pairs whose endpoints both cover them;
        where no such pair exists (no covering epoch on one side), one-sided pairs are used."""
        T = frames_T[n]
        eb = [e for e in range(E) if years[e] < T][::-1]
        ea = [e for e in range(E) if years[e] > T]
        pr = {(i, j) for i in eb[:a.pairs] for j in ea[:a.pairs]}
        Ib, Ja = nearest_cover(eb), nearest_cover(ea)
        key = torch.where((Ib >= 0) & (Ja >= 0), Ib * E + Ja, torch.full_like(Ib, -1))
        u, cnt = torch.unique(key[key >= 0], return_counts=True)
        order = torch.argsort(cnt, descending=True)
        for q in order[:a.max_extra].tolist():
            if cnt[q] >= a.min_extra_px:
                pr.add(divmod(int(u[q]), E))
        # One-sided pixels: covered only before T, or only after.
        if ((Ib >= 0) & (Ja < 0)).any():
            for e in torch.unique(Ib[(Ib >= 0) & (Ja < 0)]).tolist()[:4]:
                pr.add((e, ea[0]))
        if ((Ja >= 0) & (Ib < 0)).any():
            for e in torch.unique(Ja[(Ja >= 0) & (Ib < 0)]).tolist()[:4]:
                pr.add((eb[0], e))
        pr = sorted(pr)
        I = torch.tensor([p[0] for p in pr], device=dev); J = torch.tensor([p[1] for p in pr], device=dev)
        yI = torch.tensor(years[I.cpu()], device=dev, dtype=torch.float32)
        yJ = torch.tensor(years[J.cpu()], device=dev, dtype=torch.float32)
        num2 = torch.zeros(8, S, S, device=dev); w2s = torch.zeros(S, S, device=dev)
        num1 = torch.zeros(8, S, S, device=dev); w1s = torch.zeros(S, S, device=dev)
        with torch.no_grad():
            for c0 in range(0, len(pr), chunk):
                sl = slice(c0, c0 + chunk)
                Is, Js = I[sl], J[sl]
                m = len(Is)
                bc = {}
                for name, idx in (("i", Is), ("j", Js)):
                    bc[f"c_{name}"], bc[f"x_{name}"], bc[f"o_{name}"] = C[idx], X[idx], O[idx]
                    bc[f"p_{name}"], bc[f"live_{name}"] = P[idx], live[idx]
                bc["c_k"] = torch.zeros(m, 8, S, S, device=dev)
                bc["x_k"], bc["o_k"] = Xk.expand(m, S, S), Ok.expand(m, S, S)
                bc["p_k"], bc["live_k"] = Pk.expand(m, S, S), live[ref].expand(m)
                bc["t"] = (T - yI[sl]) / (yJ[sl] - yI[sl])
                bc["span"] = yJ[sl] - yI[sl]
                x, lb, usable = features(bc)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d = model(x)
                lr = lb + d.float()
                wt = (1 / ((T - yI[sl] + a.eps) * (yJ[sl] - T + a.eps))).view(-1, 1, 1)
                w2 = wt * (cov[Is] & cov[Js]).float()
                w1 = wt * usable.float()
                num2 += (lr * w2[:, None]).sum(0); w2s += w2.sum(0)
                num1 += (lr * w1[:, None]).sum(0); w1s += w1.sum(0)
                del x, lb, usable, d, lr
            two = w2s > 0
            lr_avg = torch.where(two[None], num2 / w2s.clamp_min(1e-12)[None], num1 / w1s.clamp_min(1e-12)[None])
            lr_avg = lr_avg - torch.log(gain_at(T))
            wsum = w2s + w1s
        if n % 50 == 0:
            print(f"frame {n}/{N}  {date_str(T)}  {len(pr)} pairs  covered {float((wsum > 0).float().mean()):.3f} "
                  f"of the grid (any epoch: {any_cov:.3f})", flush=True)
        return lr_avg.half(), wsum > 0

    # Pass 2: blend over neighbouring frames, then draw and encode.
    if a.smooth > 0:
        r = int(math.ceil(3 * a.smooth))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / a.smooth) ** 2)
    else:
        r, k = 0, np.ones(1)
    L = a.exposure * 1e3 if a.exposure else float(np.median(f.live))
    ref_rate = C[ref] / X[ref].clamp_min(1)[None] * (X[ref] > 0)[None] * L
    tot = ref_rate.sum(0)
    scale = float(torch.quantile(tot[tot > 0], 0.5)) / 3
    try:
        font = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()
    PW = a.panel
    W, H = 2 * PW + 30, PW + 150
    out = a.out or str(OUT / "runs" / "v1" / f"video_{a.set_id.split('-2026')[0]}_{a.seconds:g}s_{a.draw}.mp4")
    gen = torch.Generator(device=dev).manual_seed(0)
    U = torch.rand(8, S, S, device=dev, generator=gen)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "18", "-preset", "slow", out], stdin=subprocess.PIPE)
    y0, y1 = years[0], years[-1]
    bar_x0, bar_x1, bar_y = 15, W - 15, PW + 105
    cache = {}  # frame -> (log brightness, coverage); only the smoothing window is kept
    for n, T in enumerate(frames_T):
        idx = np.clip(np.arange(n - r, n + r + 1), 0, N - 1)
        for ii in set(idx.tolist()):
            if ii not in cache:
                cache[ii] = predict(ii)
        for ii in [q for q in cache if q < n - r]:
            del cache[ii]
        acc = sum(float(kk) * cache[ii][0].float() for kk, ii in zip(k, idx)) / k.sum()
        rate = torch.exp(acc) * L * cache[n][1][None]
        if a.draw != "expected" and a.denoise > 0:
            # Faint pixels (under ~2 photons, all bands) take a blurred brightness; bright ones keep theirs.
            tot_ = rate.sum(0, keepdim=True)
            wb = torch.clamp(tot_ / 2.0, 0, 1)
            rate = wb * rate + (1 - wb) * blur(rate[None], a.denoise)[0]
        if a.draw == "coherent":
            # The expected map carries the endpoints' own photon noise, which wanders as the date
            # moves between observations. Redrawing on every small wander makes faint pixels blink.
            # So a pixel keeps its photons until its neighbourhood's brightness has changed by more
            # than --hold sigmas of photon noise (area A); then it takes the coherent draw at the
            # new brightness, which changes as few photons as possible.
            new = poisson_icdf(rate, U)
            ms = blur(rate.sum(0)[None, None], 2.0)[0, 0]
            if a.hold <= 0 or n == 0:
                counts, mref = new, ms
            else:
                A = 4 * math.pi * 2.0 ** 2
                upd = (ms - mref).abs() > a.hold * torch.sqrt(mref.clamp_min(1e-3) / A)
                counts = torch.where(upd[None], new, counts)
                mref = torch.where(upd, ms, mref)
            rate = counts
        elif a.draw == "independent":
            rate = torch.poisson(rate, generator=gen)
        last = max(e for e in range(E) if years[e] < T)
        g = torch.tensor(gain[last], dtype=torch.float32, device=dev).view(8, 1, 1)
        real = C[last] / X[last].clamp_min(1)[None] * (X[last] > 0)[None] * L / g

        canvas = Image.new("RGB", (W, H), "black")
        dr = ImageDraw.Draw(canvas)
        for col, (img, title) in enumerate((
                (to_rgb(real, scale), f"latest real observation: {date_str(years[last])}"),
                (to_rgb(rate, scale), {"expected": "model in-between (expected)",
                                        "coherent": f"model in-between: photons drawn, {L / 1e3:.0f} ks",
                                        "independent": f"model: fresh photon draw each frame, {L / 1e3:.0f} ks"}[a.draw]))):
            im = Image.fromarray(img[lo:hi, lo:hi]).resize((PW, PW), Image.BICUBIC)
            canvas.paste(im, (10 + col * (PW + 10), 40))
            dr.text((12 + col * (PW + 10), 10), title, fill="white", font=font)
        dr.text((12, PW + 50), f"{a.set_id.rsplit('-', 2)[0]}   {date_str(T)}   {a.note}", fill="#ffb347", font=font)
        note = "colours corrected for detector ageing" if not a.no_calibrate else "raw detector colours"
        dr.text((W - 640, PW + 55), f"{note}; ticks = real observations", fill="#999", font=small)
        dr.line((bar_x0, bar_y, bar_x1, bar_y), fill="#555", width=2)
        for e in range(E):
            xx = bar_x0 + (years[e] - y0) / (y1 - y0) * (bar_x1 - bar_x0)
            dr.line((xx, bar_y - 8, xx, bar_y + 8), fill="#ddd", width=2)
        for yr in range(int(math.ceil(y0)), int(y1) + 1, 2):
            xx = bar_x0 + (yr - y0) / (y1 - y0) * (bar_x1 - bar_x0)
            dr.text((xx - 18, bar_y + 14), str(yr), fill="#888", font=small)
        xx = bar_x0 + (T - y0) / (y1 - y0) * (bar_x1 - bar_x0)
        dr.polygon([(xx - 8, bar_y - 18), (xx + 8, bar_y - 18), (xx, bar_y - 4)], fill="#ffb347")
        ff.stdin.write(np.asarray(canvas).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out)


if __name__ == "__main__":
    main()
