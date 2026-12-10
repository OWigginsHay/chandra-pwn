"""Measure the effective blur of each real frame against off-axis angle (spike, 2026-12-10).

For each set, the reference image is the sum of its frames with the target under 1 arcmin off-axis. For every frame,
the blur sigma (arcsec) that best turns the reference into that frame is fitted (Poisson deviance over the well
exposed pixels, with a scale and a flat background). Output data/realstats/psf_fit.csv.
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

SIG = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0, 20.0, 30.0])


def load(d, fr, n):
    a = np.fromfile(f"{d}/{fr['file']}", np.uint16).reshape(-1, n, n).sum(0).astype(np.float64)
    ef = fr.get("exposure_file")
    e = None
    if ef and os.path.exists(f"{d}/{ef}"):
        e = np.fromfile(f"{d}/{ef}", "<u2").reshape(n, n) / 65535.0  # exposure fraction (process.py)
    return a, e


def fit(ref, rcov, a, e, pix):
    """ref: exposure-corrected reference rate; rcov: where the reference is well exposed. Model: (c blur(ref) + b) e."""
    if e is None or not (e > 0).any():
        return np.nan, np.nan
    e = e / np.quantile(e[e > 0], 0.9)
    m = (e > 0.7) & rcov
    if m.sum() < 500 or a[m].sum() < 2000:
        return np.nan, np.nan
    best = (np.inf, np.nan)
    for s in SIG:
        r = gaussian_filter(ref, s / pix) if s > 0 else ref
        r = r[m]; y = a[m]
        # scale and background by two least-squares steps (good enough for a grid search)
        A = np.stack([r * e[m], e[m]], 1)
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        mu = np.clip(A @ c, 1e-3, None)
        dev = 2 * np.sum(mu - y + np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / mu), 0))
        if dev < best[0]:
            best = (dev, s)
    return best[1], a[m].sum()


def main():
    off = pd.read_csv("data/realstats/frames_offaxis.csv")
    rows = []
    for f in glob.glob("data/sets/*/frames.json"):
        d = os.path.dirname(f); j = json.load(open(f)); n, pix = j["size"], j["pixel_arcsec"]
        o = off[off.set == j["id"][:14]].drop_duplicates("obs").set_index("obs")
        frs = [fr for fr in j["frames"] if fr["obsid"] in o.index]
        on = [fr for fr in frs if o.loc[fr["obsid"], "off"] < 1.0]
        if len(on) < 2 or j["id"].startswith(("vela-wide", "vela-pulsar-cu")):
            continue
        L = [load(d, fr, n) for fr in on]
        L = [(a, e) for a, e in L if e is not None]
        if len(L) < 2:
            continue
        A0, E0 = sum(a for a, _ in L), sum(e for _, e in L)
        for fr in frs:
            a, e = load(d, fr, n)
            if o.loc[fr["obsid"], "off"] < 1.0 and e is not None:  # leave the frame out of its reference
                A, E = A0 - a, E0 - e
            else:
                A, E = A0, E0
            cov = E > 0.7 * np.quantile(E[E > 0], 0.9)
            s, c = fit(np.where(cov, A / np.maximum(E, 1e-9), 0), cov, a, e, pix)
            rows.append(dict(set=j["id"][:14], obs=fr["obsid"], off=o.loc[fr["obsid"], "off"], sigma=s, counts=c,
                             pix=pix, year=fr.get("year")))
        print(j["id"], len(frs), flush=True)
    pd.DataFrame(rows).to_csv("data/realstats/psf_fit.csv", index=False)


if __name__ == "__main__":
    main()
