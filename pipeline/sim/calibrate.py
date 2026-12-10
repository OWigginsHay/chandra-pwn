"""Compare real and simulated sets on the same photon-data statistics, to tune the sky models.

Every number comes from the counts and exposure files, so real and simulated sets go through the
same code. The pulsar (a 4 px disc at the brightest point) is left out.

  sharp      share of nebula light in features brighter than 2x their 8 px surroundings (rings, beads)
  wisp       spread of log brightness around a 6 px smooth version, photon noise removed (texture)
  ps_slope   slope of the image's power spectrum between 3 and 30 px scales (steeper = smoother)
  hard_sd    spread of hardness (hard - soft) / (hard + soft) over the nebula, noise removed
  hard_grad  change in hardness per R50 going outward (negative = softer outside, as cooling predicts)
  r50        radius holding half the nebula light, arcsec
  var_*      rms fractional change between two epochs on 2" blocks, noise removed, by time lag

Usage:
  python -m pipeline.sim.calibrate crab-pulsar-20261206-024641 sim-crab-0000 sim-crab-0001
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter

from pipeline.ml.epochs import OUT

LAGS = ((0.02, 0.3), (0.3, 1.5), (1.5, 6.0))


def load(set_id: str):
    meta = json.loads((OUT / set_id / "index.json").read_text())
    C, E, years = [], [], []
    for ep in meta["epochs"]:
        z = np.load(OUT / set_id / ep["file"])
        C.append(z["counts"].astype(np.float32))
        E.append(z["exposure"].astype(np.float32))
        years.append(ep["year"])
    return np.stack(C), np.stack(E), np.array(years), meta["pixel_arcsec"]


def _block(a, k):
    n = (a.shape[-1] // k) * k
    a = a[..., :n, :n]
    return a.reshape(*a.shape[:-2], n // k, k, n // k, k).sum((-1, -3))


def metrics(set_id: str) -> dict:
    C, E, years, pix = load(set_id)
    Ctot, Etot = C.sum(0), E.sum(0)
    ok = Etot > 0.5 * Etot.max()
    F = np.where(ok, Ctot.sum(0) / np.maximum(Etot, 1e-9), 0)  # photons / s / px, all bands
    Fs = gaussian_filter(F, 2)
    bg = np.percentile(Fs[ok], 10)
    neb = ok & (Fs > bg + 0.05 * (np.percentile(Fs[ok], 99.5) - bg))
    py, px = np.unravel_index(np.argmax(np.where(ok, Fs, 0)), F.shape)
    yy, xx = np.indices(F.shape)
    rr = np.hypot(yy - py, xx - px)
    neb &= rr > 4
    Fn = np.clip(F - bg, 0, None)
    out = dict(set=set_id, epochs=len(years), photons=int(Ctot.sum()))
    # Sharp features.
    sm8 = gaussian_filter(Fn, 8)
    out["sharp"] = float(Fn[neb & (Fn > 2 * sm8)].sum() / max(Fn[neb].sum(), 1e-12))
    # Wispiness: log-ratio spread minus Poisson part (var of log counts ~ 1/counts).
    sm6 = gaussian_filter(Fn, 6)
    cnt = Ctot.sum(0)
    m = neb & (cnt > 30) & (sm6 > 0) & (Fn > 0)
    lr = np.log(Fn[m] / sm6[m])
    out["wisp"] = float(np.sqrt(max(lr.var() - np.mean(1 / cnt[m]), 0)))
    # Power spectrum slope over the nebula (windowed).
    win = gaussian_filter(neb.astype(float), 4)
    P = np.abs(np.fft.fftshift(np.fft.fft2(Fn * win))) ** 2
    n = F.shape[0]
    kk = np.hypot(*np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(np.fft.fftfreq(n)), indexing="ij"))
    sel = (kk > 1 / 30) & (kk < 1 / 3)
    out["ps_slope"] = float(np.polyfit(np.log(kk[sel]), np.log(P[sel] + 1e-30), 1)[0])
    # Hardness.
    soft, hard = Ctot[0:3].sum(0), Ctot[5:8].sum(0)
    sb, hb = _block(soft, 4), _block(hard, 4)
    nb = _block(neb.astype(float), 4) > 12
    tot = sb + hb
    mm = nb & (tot > 40)
    H = (hb[mm] - sb[mm]) / tot[mm]
    noise = np.mean(4 * sb[mm] * hb[mm] / tot[mm] ** 3)
    out["hard_sd"] = float(np.sqrt(max(H.var() - noise, 0)))
    # Size and hardness gradient.
    w = Fn[neb]
    order = np.argsort(rr[neb])
    cum = np.cumsum(w[order]) / w.sum()
    r50 = float(rr[neb][order][np.searchsorted(cum, 0.5)])
    out["r50"] = r50 * pix
    rb = _block(rr, 4)[mm] / 16
    out["hard_grad"] = float(np.polyfit(rb / max(r50, 1), H, 1, w=np.sqrt(tot[mm]))[0])
    # Variability by lag, 4x4 px blocks (~2"), nebula only.
    Cb = _block(C.sum(1), 4)
    Eb = _block(E, 4) / 16
    nbv = nb & (_block(cnt, 4) > 200)
    for lo, hi in LAGS:
        num = den = 0.0
        pairs = 0
        for i in range(len(years)):
            for j in range(i + 1, len(years)):
                if not (lo <= abs(years[j] - years[i]) < hi):
                    continue
                e1, e2 = Eb[i], Eb[j]
                good = nbv & (e1 > 0.5 * Eb[i].max()) & (e2 > 0.5 * Eb[j].max())
                if good.sum() < 20:
                    continue
                f1, f2 = Cb[i][good] / e1[good], Cb[j][good] / e2[good]
                s1, s2 = f1.sum(), f2.sum()  # remove overall flux / calibration changes
                f2 = f2 * s1 / s2
                d2 = (f1 - f2) ** 2 - Cb[i][good] / e1[good] ** 2 - Cb[j][good] / e2[good] ** 2 * (s1 / s2) ** 2
                num += d2.sum()
                den += (((f1 + f2) / 2) ** 2).sum()
                pairs += 1
                if pairs >= 60:
                    break
            if pairs >= 60:
                break
        out[f"var_{lo:g}-{hi:g}yr"] = float(np.sqrt(max(num, 0) / den)) if den > 0 else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    a = ap.parse_args()
    rows = [metrics(s) for s in a.sets]
    keys = [k for k in rows[0] if k != "set"]
    print(f"{'set':34s}" + "".join(f"{k:>14s}" for k in keys))
    for r in rows:
        print(f"{r['set']:34s}" + "".join(f"{r[k]:14.3f}" if isinstance(r[k], float) else f"{r[k]:14d}" for k in keys))


if __name__ == "__main__":
    main()
