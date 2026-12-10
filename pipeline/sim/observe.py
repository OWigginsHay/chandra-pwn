"""What Chandra would record from a known sky.

Per epoch, in order:
1. Date, length and readout frame time, drawn like the real sets of that kind (monitoring
   campaigns weeks apart for Vela and the Crab, scattered single visits for the remnants).
2. Pointing: aimpoint near the target (sometimes arcminutes off), random roll, ACIS-I or ACIS-S chip
   layout with gaps, a few bad columns, then the 16" dither that softens chip edges. This gives the
   exposure map, the CCD map and the off-axis angle of every pixel.
3. Blur that grows with off-axis angle (roughly with its square), a little wider in hard bands,
   plus faint wide wings.
4. Soft response that fades over the mission, better on back-illuminated chips (CCD 5 and 7).
5. A small leftover registration error (real sets are aligned to about 0.15 px).
6. Background, pile-up (photons lost and moved to higher bands where more than about one photon
   per frame lands in 3x3 pixels), then Poisson photon counts.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift as nd_shift, uniform_filter

from pipeline.sim.spectra import soft_gain

ARCMIN_PX = 60 / 0.492
CHIP = 1024
GAP = 18
DITHER = 33  # 16" box, px
BKG = 2e-7 * np.array([1.5, 1.0, 0.8, 0.8, 1.0, 1.2, 1.5, 2.0])  # counts / s / px / band
YEAR0, YEAR1 = 1999.6, 2026.9

# Observing habits per kind, loosely matched to the real sets.
HABITS = {
    "vela": dict(n=(12, 40), live=(15e3, 80e3), frametime=(0.8, 1.5, 3.2), campaigns=(1, 3), camp_gap=(14, 45), p_acis_i=0.1),
    "crab": dict(n=(20, 60), live=(1e3, 20e3), frametime=(0.2, 0.5, 3.2), ft_w=(0.85, 0.1, 0.05), p_acis_i=0.05, campaigns=(1, 4),
                 camp_gap=(10, 40)),
    "b1509": dict(n=(10, 25), live=(10e3, 60e3), frametime=(0.4, 3.2), campaigns=(0, 2), camp_gap=(2, 30)),
    "pwn": dict(n=(6, 40), live=(5e3, 100e3), frametime=(0.4, 1.5, 3.2), campaigns=(0, 3), camp_gap=(7, 60)),
    "bowshock": dict(n=(4, 20), live=(20e3, 150e3), frametime=(3.2,), campaigns=(0, 1), camp_gap=(2, 30)),
    "casa": dict(n=(15, 60), live=(10e3, 100e3), frametime=(3.2,), campaigns=(0, 2), camp_gap=(2, 30)),
    "kepler": dict(n=(6, 16), live=(30e3, 150e3), frametime=(3.2,), campaigns=(0, 1), camp_gap=(2, 30)),
    "tycho": dict(n=(8, 24), live=(20e3, 150e3), frametime=(3.2,), campaigns=(0, 1), camp_gap=(2, 30)),
}


def schedule(rng, kind: str) -> list[dict]:
    """Epoch dates (decimal years), livetimes and frame times, sorted, at least 2 days apart."""
    h = HABITS[kind]
    n = int(rng.integers(h["n"][0], h["n"][1] + 1))
    years = []
    for _ in range(int(rng.integers(h["campaigns"][0], h["campaigns"][1] + 1))):
        t = rng.uniform(YEAR0, YEAR1 - 1)
        for _ in range(int(rng.integers(5, 14))):
            years.append(t)
            t += rng.uniform(*h["camp_gap"]) / 365.25
    while len(years) < n:
        years.append(rng.uniform(YEAR0, YEAR1))
    years = np.sort(np.array(years[:max(n, len(years))]))
    keep = [years[0]]
    for y in years[1:]:
        if y - keep[-1] > 2 / 365.25:
            keep.append(y)
    w = h.get("ft_w")
    ft = float(rng.choice(h["frametime"], p=w))
    # Roll follows the season: Chandra's roll is set by the Sun's direction, so a target observed in
    # two visibility windows a year shows two rolls ~180 deg apart (the Crab: ~90 and ~272 deg).
    roll0 = rng.uniform(0, 360)
    inst0 = "I" if rng.random() < h.get("p_acis_i", 0.35) else "S"  # a monitoring programme keeps one set-up
    tgt0 = rng.normal(0, 0.2 * ARCMIN_PX, 2) if rng.random() < 0.8 else rng.normal(0, 3.0 * ARCMIN_PX, 2)
    season0 = rng.uniform(0, 1)
    # A campaign (visits closer than 60 days) keeps one set-up: instrument, aim, frame time. Set-ups
    # change between campaigns. Within a campaign the roll drifts smoothly with the Sun (~1 deg/day
    # near the visibility window edges, less elsewhere). The static-sky control sets showed that
    # per-visit set-up changes alone made the Crab look 2-4x more variable than the real one.
    out = []
    grp_start, setup = None, None
    for y in keep:
        if grp_start is None or y - prev > 60 / 365.25:
            grp_start = y
            f = ft if rng.random() < 0.85 else float(rng.choice(h["frametime"], p=w))
            inst = inst0 if rng.random() < 0.9 else ("S" if inst0 == "I" else "I")
            tgt = tgt0 + rng.normal(0, 0.05 * ARCMIN_PX, 2) if rng.random() < 0.9 else rng.normal(0, 2.0 * ARCMIN_PX, 2)
            r_off, r_rate = rng.normal(0, 5), rng.normal(0, 0.4)
            setup = (f, inst, tgt, r_off, r_rate)
        prev = y
        f, inst, tgt, r_off, r_rate = setup
        live = float(np.exp(rng.uniform(np.log(h["live"][0]), np.log(h["live"][1]))))
        half = ((y - season0) % 1.0) < 0.5
        roll = (roll0 + (0 if half else 180) + r_off + r_rate * (y - grp_start) * 365.25 + rng.normal(0, 0.5)) % 360
        tg = tgt + rng.normal(0, 0.01 * ARCMIN_PX, 2)
        out.append(dict(year=float(y), livetime=live, frametime=f, roll_deg=float(roll), instrument=inst,
                        tgt_px=[float(tg[0]), float(tg[1])]))
    return out


def layout(instrument: str):
    """Chips in focal-plane pixels with the aimpoint at (0, 0): list of (ccd id, x0, y0, back-illuminated)."""
    if instrument == "I":
        # 2x2 array I0..I3; aimpoint on I3, about 200 px from the inner corner.
        chips = [(0, -CHIP - GAP / 2, GAP / 2, False), (1, GAP / 2, GAP / 2, False),
                 (2, -CHIP - GAP / 2, -CHIP - GAP / 2, False), (3, GAP / 2, -CHIP - GAP / 2, False)]
        aim = np.array([GAP / 2 + 200, -GAP / 2 - 200])
    else:
        # Row S0..S5 (ids 4..9); aimpoint on S3 (id 7), 200 px from its inner edge.
        x0 = -3 * (CHIP + GAP)
        chips = [(4 + i, x0 + i * (CHIP + GAP), -CHIP / 2, (4 + i) in (5, 7)) for i in range(6)]
        aim = np.array([x0 + 3 * (CHIP + GAP) + 200, 0.0])
    return [(c, x - aim[0], y - aim[1], b) for c, x, y, b in chips]


def pointing(rng, n: int, roll_deg: float | None = None, instrument: str | None = None, tgt_px=None):
    """Exposure fraction, CCD id, back-illuminated flag and off-axis angle (arcmin) on the n x n grid."""
    instrument = instrument or ("I" if rng.random() < 0.35 else "S")
    chips = layout(instrument)
    # Target offset from the aimpoint: mostly under half an arcminute, sometimes several arcminutes.
    tgt = np.asarray(tgt_px) if tgt_px is not None else (
        rng.normal(0, 0.2 * ARCMIN_PX, 2) if rng.random() < 0.8 else rng.normal(0, 3.0 * ARCMIN_PX, 2))
    roll = np.radians(roll_deg) if roll_deg is not None else rng.uniform(0, 2 * np.pi)
    k = np.arange(n) - n / 2 + 0.5
    gx, gy = np.meshgrid(k, k)
    c, s = np.cos(roll), np.sin(roll)
    fx = c * gx - s * gy + tgt[0]
    fy = s * gx + c * gy + tgt[1]
    off = np.hypot(fx, fy) / ARCMIN_PX
    mask = np.zeros((n, n), np.float32)
    ccd = np.full((n, n), -1, np.int8)
    bi = np.zeros((n, n), bool)
    for cid, x0, y0, isbi in chips:
        cx, cy = fx - x0, fy - y0
        inside = (cx >= 0) & (cx < CHIP) & (cy >= 0) & (cy < CHIP)
        for col in rng.uniform(0, CHIP, rng.integers(0, 3)):  # bad columns
            inside &= np.abs(cx - col) > 1.0
        mask[inside] = 1
        ccd[inside] = cid
        bi |= inside & isbi
    frac = uniform_filter(mask, DITHER, mode="constant")
    frac[frac < 1e-3] = 0
    return frac, ccd, bi, off.astype(np.float32), dict(instrument=instrument, roll_deg=float(np.degrees(roll)),
                                                         target_offset_arcmin=float(np.hypot(*tgt) / ARCMIN_PX))


def psf_sigma_px(off_arcmin, band: int):
    """Works on numbers, numpy arrays and torch tensors."""
    s_arcsec = (0.22 ** 2 + (0.1 * off_arcmin ** 1.9) ** 2) ** 0.5 * (1 + 0.15 * band / 7)
    return s_arcsec / 0.492


def blur(img: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Blur one band with a width that varies over the field: blend a few fixed-width copies."""
    lo, hi = max(float(sig.min()), 0.3), max(float(sig.max()), 0.31)
    levels = np.geomspace(lo, hi * 1.0001, max(2, int(np.ceil(np.log(hi / lo) / np.log(1.4))) + 1))
    stack = np.stack([gaussian_filter(img, s, mode="constant") for s in levels])
    x = np.interp(np.log(np.clip(sig, lo, hi)), np.log(levels), np.arange(len(levels)))
    i = np.clip(np.floor(x).astype(int), 0, len(levels) - 2)
    f = x - i
    a = np.take_along_axis(stack, i[None], 0)[0]
    b = np.take_along_axis(stack, (i + 1)[None], 0)[0]
    return a * (1 - f) + b * f


def dust_halo(rate_b: np.ndarray, nh: float, band: int) -> np.ndarray:
    """Interstellar dust scatters a share of X-rays into a faint halo arcminutes wide.
    Share ~0.08 * nh * E^-2 (nh in 1e22 cm^-2, E in keV): 0.3% at 1 keV for Vela, ~10% for Cas A."""
    from pipeline.sim.spectra import BAND_MID
    f = min(0.08 * nh * BAND_MID[band] ** -2.0, 0.6)
    if f < 1e-3:
        return rate_b
    wide = gaussian_filter(rate_b, 60.0, mode="constant")
    return (1 - f) * rate_b + f * wide


def pinfo_roll(info: dict) -> float:
    return np.radians(info["roll_deg"])


def observe(rng, rate: np.ndarray, ep: dict, nh: float = 0.0):
    """rate [8, n, n] (photons/s/px, on-axis, at launch) -> arrays in the epochs.py layout + info."""
    n = rate.shape[-1]
    frac, ccd, bi, off, pinfo = pointing(rng, n, ep.get("roll_deg"), ep.get("instrument"), ep.get("tgt_px"))
    exposure = frac * ep["livetime"]
    g_fi, g_bi = soft_gain(ep["year"]), soft_gain(ep["year"], bi=True)
    mu = np.zeros_like(rate)
    for b in range(8):
        sky = blur(dust_halo(rate[b], nh, b), psf_sigma_px(off, b))
        sky = 0.96 * sky + 0.04 * gaussian_filter(rate[b], 10.0, mode="constant")
        mu[b] = sky * np.where(bi, g_bi[b], g_fi[b])
    resid = rng.normal(0, 0.15, 2)
    mu = np.stack([nd_shift(m, resid, order=1, mode="constant") for m in mu])
    mu = mu * exposure + BKG[:, None, None] * exposure
    # Readout streak: ACIS shifts each frame out row by row (~40 us a row) with no shutter, so every
    # source also lands, for 40 us, on every pixel of its chip column. Share per pixel = 40 us / frame
    # time: faint for most targets, a clear line for the Crab and other bright pulsars.
    t_row = 40e-6 / ep["frametime"]
    if mu.max() * t_row * n > 0.05:  # skip when it would not add even a few counts
        ang = np.degrees(pinfo_roll(pinfo))
        rot = rotate(mu, -ang, axes=(1, 2), reshape=False, order=1, mode="constant")
        streak = np.broadcast_to(rot.sum(1, keepdims=True) * t_row, rot.shape)
        mu = mu + np.clip(rotate(streak, ang, axes=(1, 2), reshape=False, order=1, mode="constant"), 0, None) * (frac > 0)
    # Pile-up.
    frames = max(1.0, ep["livetime"] / ep["frametime"])
    lam = uniform_filter(mu.sum(0), 3) * 9 / frames
    # Pile-up: with lam photons per 3x3 cell per frame, a photon arrives alone with chance exp(-lam).
    # Two together merge into one harder event that often still passes the grade filter (share of
    # mu ~ lam exp(-lam)); three or more make a bad-grade blob that is thrown away. So a very bright
    # core goes dark: the hole at the Crab pulsar in real stacks.
    keep = np.exp(-lam)
    moved = mu * lam * np.exp(-lam) * 0.3
    mu = mu * keep
    for b in range(8):
        mu[min(b + 2, 7)] += moved[b]
    counts = rng.poisson(np.clip(mu, 0, None)).astype(np.int64)
    per_frame = uniform_filter(counts.sum(0).astype(np.float32), 3) * 9 / frames
    info = dict(**pinfo, resid_px=resid.tolist())
    return (np.clip(counts, 0, 65535).astype(np.uint16), exposure.astype(np.float32), off.astype(np.float16),
            ccd, per_frame.astype(np.float16), info)


# ---------------------------------------------------------------------------------------------
# GPU version of observe(): same steps and the same random draws for pointing and registration;
# the Poisson draw comes from a torch generator seeded from rng, so counts differ in detail from
# the CPU path but follow the same model. About 20-50x faster on an RTX-class GPU.

def _t_blur(img, sg):
    from pipeline.sim.sky import _blur_torch
    return _blur_torch(img, float(sg)) if sg > 0.05 else img


def _t_shift(t, dy: float, dx: float):
    """Sub-pixel shift of [..., n, n] by (dy, dx) px, zero fill, bilinear (as scipy shift order=1)."""
    import torch
    import torch.nn.functional as F

    def ishift(a, iy, ix):  # out[y, x] = a[y - iy, x - ix], zero outside
        P = max(abs(iy), abs(ix)) + 1
        n0, n1 = a.shape[-2:]
        ap = F.pad(a, (P, P, P, P))
        return ap[..., P - iy:P - iy + n0, P - ix:P - ix + n1]

    iy, fy = int(np.floor(dy)), dy - np.floor(dy)
    ix, fx = int(np.floor(dx)), dx - np.floor(dx)
    return ((1 - fy) * (1 - fx) * ishift(t, iy, ix) + fy * (1 - fx) * ishift(t, iy + 1, ix)
            + (1 - fy) * fx * ishift(t, iy, ix + 1) + fy * fx * ishift(t, iy + 1, ix + 1))


def _t_rotate(t, ang_deg: float):
    """Rotate [C, n, n] about the centre by ang_deg, bilinear, zero outside."""
    import torch
    import torch.nn.functional as F
    a = np.radians(ang_deg)
    th = torch.tensor([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0]], dtype=t.dtype, device=t.device)
    grid = F.affine_grid(th[None], (1, t.shape[0], *t.shape[-2:]), align_corners=False)
    return F.grid_sample(t[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


BATCHED_BLUR = True  # False: the per-band loop below (reference)
_KERN = {}


def _gauss_kern(sg, device):
    """The kernel of sky._blur_torch (cut at 3.5 sigma, normalised), cached."""
    import torch
    key = (round(float(sg), 9), str(device))
    if key not in _KERN:
        r = int(3.5 * sg + 0.5)
        t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (t / float(sg)) ** 2)
        _KERN[key] = k / k.sum()
    return _KERN[key]


def _blur_bank(img, sigmas):
    """img [B, n, n]; sigmas: per image a list of widths (each list padded to the same length K). Returns
    [B, K, n, n], each the separable zero-padded Gaussian blur of sky._blur_torch (narrower kernels padded with
    zero taps to the widest), in two grouped convolutions instead of 2 B K."""
    import torch
    import torch.nn.functional as F
    B, K = len(sigmas), len(sigmas[0])
    ks = [[_gauss_kern(s, img.device) for s in row] for row in sigmas]
    R = max(len(k) for row in ks for k in row) // 2
    w = torch.zeros((B * K, 2 * R + 1), device=img.device)
    for i, row in enumerate(ks):
        for j, k in enumerate(row):
            r = len(k) // 2
            w[i * K + j, R - r:R + r + 1] = k
    a = F.conv2d(img[None], w.view(B * K, 1, 1, -1), padding=(0, R), groups=B)
    a = F.conv2d(a, w.view(B * K, 1, -1, 1), padding=(R, 0), groups=B * K)
    return a[0].view(B, K, *img.shape[-2:])


def _psf_batched(rate_t, off_t, o_lo, o_hi, nh, bi_t, g_fi, g_bi):
    """The per-band PSF loop of observe_torch with all blurs batched (2026-12-10: 56 blur calls -> 3 banks).
    Same kernels, levels and interpolation; results equal to float rounding."""
    import torch
    from pipeline.sim.spectra import BAND_MID
    fs = [min(0.08 * nh * BAND_MID[b] ** -2.0, 0.6) for b in range(8)]
    src = rate_t
    if max(fs) >= 1e-3:
        halo = _blur_bank(rate_t, [[60.0]] * 8)[:, 0]
        ft = torch.tensor([float(f) if f >= 1e-3 else 0.0 for f in fs], device=rate_t.device, dtype=torch.float32)[:, None, None]
        src = (1 - ft) * rate_t + ft * halo
    far = _blur_bank(rate_t, [[10.0]] * 8)[:, 0]
    lv, xs = [], []
    for b in range(8):
        sig = psf_sigma_px(off_t, b)
        lo, hi = max(float(psf_sigma_px(o_lo, b)), 0.3), max(float(psf_sigma_px(o_hi, b)), 0.31)
        levels = np.geomspace(lo, hi * 1.0001, max(2, int(np.ceil(np.log(hi / lo) / np.log(1.4))) + 1))
        L = np.log(levels)
        x = ((torch.log(sig.clamp(lo, hi)) - float(L[0])) / float((L[-1] - L[0]) / (len(levels) - 1))).clamp(0, len(levels) - 1)
        lv.append(list(levels)); xs.append((x, len(levels)))
    K = max(len(l) for l in lv)
    # widths <= 0.05 px are not blurred in _t_blur: keep that (a delta kernel)
    bank = _blur_bank(src, [[max(s, 1e-3) for s in l] + [l[-1]] * (K - len(l)) for l in lv])
    mu = torch.empty_like(rate_t)
    for b in range(8):
        x, nl = xs[b]
        i_t = x.floor().long().clamp(0, nl - 2)
        f_t = x - i_t
        a = torch.gather(bank[b], 0, i_t[None])[0]
        c = torch.gather(bank[b], 0, i_t[None] + 1)[0]
        sky = 0.96 * (a * (1 - f_t) + c * f_t) + 0.04 * far[b]
        mu[b] = sky * torch.where(bi_t, float(g_bi[b]), float(g_fi[b]))
    return mu


def observe_torch(rng, rate, ep: dict, nh: float = 0.0, device: str = "cuda"):
    """Same as observe(), on a torch device. rate: numpy [8, n, n] or a tensor."""
    import torch
    import torch.nn.functional as F
    from pipeline.sim.spectra import BAND_MID
    rate_t = torch.as_tensor(np.asarray(rate, np.float32) if not torch.is_tensor(rate) else rate,
                             device=device, dtype=torch.float32)
    n = rate_t.shape[-1]
    frac, ccd, bi, off, pinfo = pointing(rng, n, ep.get("roll_deg"), ep.get("instrument"), ep.get("tgt_px"))
    exposure = frac * ep["livetime"]
    g_fi, g_bi = soft_gain(ep["year"]), soft_gain(ep["year"], bi=True)
    bi_t = torch.as_tensor(bi, device=device)
    mu = torch.empty_like(rate_t)
    # The PSF width map and its place among the blur levels, on the GPU (was ~7 ms of numpy a band). The
    # width grows with off-axis angle, so its range comes from the angle's range; the levels are evenly
    # spaced in log width, so np.interp over them is a straight formula.
    off_t = torch.as_tensor(off, device=device)
    o_lo, o_hi = float(off.min()), float(off.max())
    if BATCHED_BLUR:
        mu = _psf_batched(rate_t, off_t, o_lo, o_hi, nh, bi_t, g_fi, g_bi)
    for b in range(0 if not BATCHED_BLUR else 8, 8):
        r = rate_t[b][None]
        f = min(0.08 * nh * BAND_MID[b] ** -2.0, 0.6)
        src = (1 - f) * r + f * _t_blur(r, 60.0) if f >= 1e-3 else r
        sig = psf_sigma_px(off_t, b)
        lo, hi = max(float(psf_sigma_px(o_lo, b)), 0.3), max(float(psf_sigma_px(o_hi, b)), 0.31)
        levels = np.geomspace(lo, hi * 1.0001, max(2, int(np.ceil(np.log(hi / lo) / np.log(1.4))) + 1))
        stack = torch.cat([_t_blur(src, s) for s in levels])
        L = np.log(levels)
        x = (torch.log(sig.clamp(lo, hi)) - float(L[0])) / float((L[-1] - L[0]) / (len(levels) - 1))
        x = x.clamp(0, len(levels) - 1)
        i_t = x.floor().long().clamp(0, len(levels) - 2)
        f_t = x - i_t
        i_t = i_t[None]
        a = torch.gather(stack, 0, i_t)[0]
        c = torch.gather(stack, 0, i_t + 1)[0]
        sky = a * (1 - f_t) + c * f_t
        sky = 0.96 * sky + 0.04 * _t_blur(r, 10.0)[0]
        mu[b] = sky * torch.where(bi_t, float(g_bi[b]), float(g_fi[b]))
    resid = rng.normal(0, 0.15, 2)
    mu = _t_shift(mu, float(resid[0]), float(resid[1]))
    exp_t = torch.as_tensor(exposure.astype(np.float32), device=device)
    mu = mu * exp_t + torch.as_tensor(BKG.astype(np.float32), device=device)[:, None, None] * exp_t
    t_row = 40e-6 / ep["frametime"]
    if float(mu.max()) * t_row * n > 0.05:
        ang = np.degrees(pinfo_roll(pinfo))
        rot = _t_rotate(mu, -ang)
        streak = (rot.sum(1, keepdim=True) * t_row).expand_as(rot).contiguous()
        mu = mu + _t_rotate(streak, ang).clamp_min(0) * (exp_t > 0)
    frames = max(1.0, ep["livetime"] / ep["frametime"])
    lam = F.avg_pool2d(mu.sum(0)[None, None], 3, 1, 1, count_include_pad=False)[0, 0] * 9 / frames
    keep = torch.exp(-lam)
    moved = mu * lam * torch.exp(-lam) * 0.3
    mu = mu * keep
    for b in range(8):
        mu[min(b + 2, 7)] += moved[b]
    g = torch.Generator(device=device)
    g.manual_seed(int(rng.integers(2 ** 62)))
    counts = torch.poisson(mu.clamp_min(0), generator=g)
    per_frame = F.avg_pool2d(counts.sum(0)[None, None], 3, 1, 1, count_include_pad=False)[0, 0] * 9 / frames
    info = dict(**pinfo, resid_px=resid.tolist())
    return (counts.clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16), exposure.astype(np.float32),
            off.astype(np.float16), ccd, per_frame.cpu().numpy().astype(np.float16), info)
