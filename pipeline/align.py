"""Measure small offsets between the frames of a saved set. The viewer applies them when drawing.

Method (per frame):
  1. Smooth counts and exposure separately, divide -> rate image; take sqrt so the
     brightest knots don't dominate.
  2. Compare with a reference (exposure-weighted stack of all frames), using only
     pixels where both have at least half exposure (the mask).
  3. Find the shift that maximises the masked correlation: whole-pixel search by
     offsetting arrays, then sub-pixel by a parabola fit through the peak.
Repeat with a reference rebuilt from the shifted frames, and remove the median shift
so the set as a whole stays on Chandra's absolute position.

Shifts are in output-grid pixels, (dx, dy), and mean "move this frame's content by +dx, +dy".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift


def load_set(set_dir: Path):
    info = json.loads((set_dir / "frames.json").read_text())
    n = info["size"]
    frames = []
    for f in info["frames"]:
        c = np.fromfile(set_dir / f["file"], dtype="<u2").reshape(3, n, n).sum(0).astype(np.float64)
        if f.get("exposure_file") and (set_dir / f["exposure_file"]).exists():
            e = np.fromfile(set_dir / f["exposure_file"], dtype="<u2").reshape(n, n) / 65535.0
        else:
            e = np.ones((n, n))
        frames.append((f, c, e * f["livetime"]))
    return info, frames


def _prep(c, e, sigma):
    """Smoothed sqrt-rate image and the mask of well-exposed pixels."""
    cs, es = gaussian_filter(c, sigma), gaussian_filter(e, sigma)
    good = es > 0.5 * es.max()
    img = np.sqrt(np.where(good, cs / np.maximum(es, 1e-9), 0.0))
    return img, good


def _corr(a, b, m):
    if m.sum() < 100:
        return 0.0
    x, y = a[m], b[m]
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def _corr_int(img, good, ref, refgood, dx: int, dy: int) -> float:
    """Masked correlation after moving img's content by whole pixels (+dx, +dy). No interpolation."""
    n0, n1 = img.shape
    ay = slice(max(0, -dy), n0 - max(0, dy)); by = slice(max(0, dy), n0 - max(0, -dy))
    ax = slice(max(0, -dx), n1 - max(0, dx)); bx = slice(max(0, dx), n1 - max(0, -dx))
    return _corr(img[ay, ax], ref[by, bx], good[ay, ax] & refgood[by, bx])


def _half(a, mask=False):
    n0, n1 = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    b = a[:n0, :n1].reshape(n0 // 2, 2, n1 // 2, 2)
    return b.all(axis=(1, 3)) if mask else b.mean(axis=(1, 3))


def _best_shift(img, good, ref, refgood, search_px):
    """Rough search on half-resolution copies, then the 3x3 neighbourhood at full resolution,
    then sub-pixel by fitting a parabola through the peak and its neighbours."""
    r2 = int(np.ceil(search_px / 2)) + 1
    hi, hg, hr, hrg = _half(img), _half(good, True), _half(ref), _half(refgood, True)
    best = max(((_corr_int(hi, hg, hr, hrg, dx, dy), dx, dy)
                for dy in range(-r2, r2 + 1) for dx in range(-r2, r2 + 1)))
    cx, cy = 2 * best[1], 2 * best[2]

    sc = {}
    def at(dx, dy):
        if (dx, dy) not in sc:
            sc[(dx, dy)] = _corr_int(img, good, ref, refgood, dx, dy)
        return sc[(dx, dy)]

    # Climb to the full-resolution peak (usually 1-2 steps from the rough answer).
    for _ in range(6):
        nb = max(((at(cx + i, cy + j), cx + i, cy + j) for j in (-1, 0, 1) for i in (-1, 0, 1)))
        if (nb[1], nb[2]) == (cx, cy):
            break
        cx, cy = nb[1], nb[2]

    def vertex(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return float(np.clip(0.5 * (cm - cp) / d, -0.5, 0.5)) if d < 0 else 0.0

    sx = cx + vertex(at(cx - 1, cy), at(cx, cy), at(cx + 1, cy))
    sy = cy + vertex(at(cx, cy - 1), at(cx, cy), at(cx, cy + 1))
    return sx, sy, float(at(cx, cy))


MIN_MATCH = 0.93  # below this a frame doesn't look like the stack (e.g. far off-axis, blurred): don't shift it


def measure_shifts(set_dir: Path, sigma_arcsec: float = 1.5, search_arcsec: float = 3.0,
                   iterations: int = 2, progress=None):
    info, frames = load_set(set_dir)
    pix = info["pixel_arcsec"]
    sigma = max(0.8, sigma_arcsec / pix)
    search = search_arcsec / pix
    shifts = np.zeros((len(frames), 2))
    quality = np.zeros(len(frames))
    reliable = np.ones(len(frames), bool)
    preps = [_prep(c, e, sigma) for _, c, e in frames]

    for it in range(iterations):
        # Reference: exposure-weighted stack of all frames with the current shifts applied.
        C = np.zeros_like(frames[0][1])
        E = np.zeros_like(frames[0][1])
        for (f, c, e), (sx, sy), ok in zip(frames, shifts, reliable):
            if not ok:  # poorly matching frames would blur the reference
                continue
            C += nd_shift(c, (sy, sx), order=1, mode="constant")
            E += nd_shift(e, (sy, sx), order=1, mode="constant")
        ref, refgood = _prep(C, E, sigma)
        for i, (img, good) in enumerate(preps):
            sx, sy, q = _best_shift(img, good, ref, refgood, search)
            shifts[i] = (sx, sy)
            quality[i] = q
            if progress:
                progress(it, i, len(frames))
        reliable = quality >= MIN_MATCH
        if reliable.sum() >= 2:
            shifts -= np.median(shifts[reliable], axis=0)  # keep the set on Chandra's absolute position
        shifts[~reliable] = 0.0

    return info, [
        dict(obsid=f["obsid"], dx_px=round(float(s[0]), 3), dy_px=round(float(s[1]), 3),
             dx_arcsec=round(float(s[0] * pix), 3), dy_arcsec=round(float(s[1] * pix), 3),
             correlation=round(float(q), 4), photons=int(c.sum()), reliable=bool(ok))
        for (f, c, _), s, q, ok in zip(frames, shifts, quality, reliable)
    ]
