"""How clearly a nebula shows its torus: the same measurement on real and simulated stacks.

Why. The whole-nebula metrics in pipeline/sim/calibrate.py (texture, size, hardness, variability)
cannot see whether the torus stands out from the haze. Real Chandra images show the Crab's torus as a
clear ring; ours look cloudy. This module puts numbers on that, so changes can be judged by data.

Method, on the stack (counts over all epochs and bands / exposure):
  1. Geometry fit. A circle of radius R in the equatorial plane, seen at inclination zeta (spin axis to
     line of sight), is an ellipse with semi-axes R and R cos zeta, the short axis along the projected
     spin axis at angle psi. Each pixel gets a deprojected radius r' and azimuth. Brightness is averaged
     in rings of r' (pixels within 25 deg of the projected axis are left out: the jets), and psi, zeta,
     a shift u0 along the axis, and R are chosen to make the ring stand out most:
         score = P(R) / sqrt(P(0.7 R) P(1.25 R)); 1.25 R keeps the Crab's
     outside sample (52") inside the real stack's 60" half-field.
  2. Metrics at the best fit:
         ring_R        radius, arcsec
         c_out         P(R) / P(1.25 R): ring against the haze outside it
         c_in          P(R) / min P inside (0.5 R - R): ring against the gap inside it
         width         full width at half height of the ring's peak above a straight baseline drawn
                       between 0.7 R and 1.25 R, divided by R
         az_cv         brightness along the ring (r' within R +- 0.12 R, 24 azimuth bins): rms / mean
         inner         highest point of the profile between 0.2 R and 0.6 R (the inner ring), / P(R)
         az_clump      the same after removing a fit of m = 0, 1, 2 (Doppler brightening and the field
                       angle make smooth m = 1, 2 changes; what is left is clumpiness)
Geometry is fitted on each image, real or simulated, in the image's own frame.

Run: python -m pipeline.sim.torus_metrics SET [SET ...]   (set ids relative to data/ml)
"""
from __future__ import annotations

import argparse

import numpy as np

from pipeline.sim.calibrate import load


def stack(set_id):
    C, E, years, pix = load(set_id)
    img = C.sum(0).sum(0) / np.maximum(E.sum(0), 1e-9)
    ok = E.sum(0) > 0.5 * np.median(E.sum(0))
    return img, ok, pix


def _profile(img, ok, cx, cy, psi, zeta, u0, rbins, cone=25.0):
    y, x = np.indices(img.shape, dtype=float)
    dx, dy = x - cx, y - cy
    u = dx * np.cos(psi) + dy * np.sin(psi) - u0  # along the projected spin axis
    w = -dx * np.sin(psi) + dy * np.cos(psi)
    up = u / np.cos(zeta)
    r = np.hypot(w, up)
    keep = ok & (np.abs(w) > np.tan(np.radians(cone)) * np.abs(u)) & (np.hypot(dx, dy) > 6)
    s, _ = np.histogram(r[keep], rbins, weights=img[keep])
    n, _ = np.histogram(r[keep], rbins)
    return np.where(n > 5, s / np.maximum(n, 1), np.nan), r, np.arctan2(up, w), keep


def fit(img, ok, pix, cx, cy, r_lo=8.0, r_hi=55.0):
    rb = np.arange(0, r_hi * 1.6 / pix, 1.0 / pix)  # 1" bins, in pixels
    rc = 0.5 * (rb[1:] + rb[:-1])
    best = (-np.inf, None)
    for psi in np.radians(np.arange(0, 180, 4)):
        for zeta in np.radians(np.arange(30, 81, 5)):
            for u0 in np.arange(-12, 12.1, 3) / pix:
                P, *_ = _profile(img, ok, cx, cy, psi, zeta, u0, rb)
                for i, R in enumerate(rc):
                    if not r_lo / pix <= R <= r_hi / pix:
                        continue
                    a, b = np.interp(0.7 * R, rc, P), np.interp(1.25 * R, rc, P)
                    sc = P[i] / np.sqrt(max(a * b, 1e-30))
                    if np.isfinite(sc) and sc > best[0]:
                        best = (sc, (psi, zeta, u0, R))
    # Refine psi and zeta on a finer grid round the best.
    psi0, z0, u00, _ = best[1]
    for psi in psi0 + np.radians(np.arange(-4, 4.1, 1)):
        for zeta in z0 + np.radians(np.arange(-5, 5.1, 1)):
            P, *_ = _profile(img, ok, cx, cy, psi, zeta, u00, rb)
            for i, R in enumerate(rc):
                if not r_lo / pix <= R <= r_hi / pix:
                    continue
                a, b = np.interp(0.7 * R, rc, P), np.interp(1.25 * R, rc, P)
                sc = P[i] / np.sqrt(max(a * b, 1e-30))
                if np.isfinite(sc) and sc > best[0]:
                    best = (sc, (psi, zeta, u00, R))
    return best


def score_at(img, ok, pix, cx, cy, psi, zeta, u0, R):
    rb = np.arange(0, R * 1.8, 1.0 / pix)
    rc = 0.5 * (rb[1:] + rb[:-1])
    P, *_ = _profile(img, ok, cx, cy, psi, zeta, u0, rb)
    return np.interp(R, rc, P) / np.sqrt(np.interp(0.7 * R, rc, P) * np.interp(1.25 * R, rc, P))


def metrics(set_id, centre=None, geom=None):
    """geom = (psi_deg, zeta_deg, u0_arcsec, R_arcsec) to measure at a known geometry instead of fitting."""
    img, ok, pix = stack(set_id)
    return dict(set=set_id, **metrics_img(img, ok, pix, centre, geom))


def metrics_img(img, ok, pix, centre=None, geom=None):
    """The same measures on any image (e.g. a noiseless sim render), ok = usable pixels."""
    cy, cx = centre if centre is not None else ((img.shape[0] - 1) / 2, (img.shape[1] - 1) / 2)
    if geom is None:
        score, (psi, zeta, u0, R) = fit(img, ok, pix, cx, cy)
    else:
        psi, zeta, u0, R = np.radians(geom[0]), np.radians(geom[1]), geom[2] / pix, geom[3] / pix
        score = score_at(img, ok, pix, cx, cy, psi, zeta, u0, R)
    rb = np.arange(0, R * 1.8, 0.5 / pix)
    rc = 0.5 * (rb[1:] + rb[:-1])
    P, r, az, keep = _profile(img, ok, cx, cy, psi, zeta, u0, rb)
    pR = np.interp(R, rc, P)
    p_out = np.interp(1.25 * R, rc, P)
    inner = (rc > 0.5 * R) & (rc < R)
    p_in = np.nanmin(P[inner]) if inner.any() else np.nan
    # Inner ring: highest point between 0.2 R and 0.6 R, against the torus.
    ib = (rc > 0.2 * R) & (rc < 0.6 * R)
    inner_bump = np.nanmax(P[ib]) / pR if ib.any() else np.nan
    # Width above a straight baseline between 0.7 R and 1.4 R.
    sel = (rc >= 0.7 * R) & (rc <= 1.25 * R)
    base = np.interp(rc, [0.7 * R, 1.25 * R], [np.interp(0.7 * R, rc, P), p_out])
    ex = np.where(sel, P - base, np.nan)
    pk = np.nanmax(ex)
    above = sel & (ex >= 0.5 * pk)
    width = (rc[above].max() - rc[above].min() + 0.5 / pix) / R if above.any() and pk > 0 else np.nan
    # Along the ring.
    ring = keep & (np.abs(r - R) < 0.12 * R)
    nb = 24
    k = ((az[ring] + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    s = np.bincount(k, img[ring], nb)
    n = np.bincount(k, None, nb)
    good = n > 3
    b = s[good] / n[good]
    ph = (np.arange(nb)[good] + 0.5) / nb * 2 * np.pi - np.pi
    A = np.stack([np.ones_like(ph)] + [f(m * ph) for m in (1, 2) for f in (np.cos, np.sin)], 1)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ coef
    return dict(ring_R=round(R * pix, 1), psi=round(np.degrees(psi), 1), zeta=round(np.degrees(zeta), 1),
                u0=round(u0 * pix, 1), score=round(score, 3), c_out=round(pR / p_out, 3), c_in=round(pR / p_in, 3),
                width=round(width, 3), inner=round(inner_bump, 3), az_cv=round(b.std() / b.mean(), 3), az_clump=round(res.std() / b.mean(), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()
    for s in a.sets:
        print(metrics(s), flush=True)


if __name__ == "__main__":
    main()
