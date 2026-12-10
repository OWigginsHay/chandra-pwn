"""Export a saved time-lapse set as model-ready epochs.

Each epoch is one or more Chandra observations taken within a short span (long observations are
often split into several ObsIDs on consecutive days). Everything is on one sky grid at Chandra's
native 0.492" pixel, centred on the set's position, rows from the south edge:

  counts     uint16  [8, N, N]  photons per energy band (8 bands, log-spaced 0.5-8 keV)
  exposure   float32 [N, N]     seconds each pixel was on a working detector pixel (0 = not covered)
  offaxis    float16 [N, N]     distance from the telescope pointing, arcmin (exposure-weighted);
                                Chandra's image blur grows roughly with its square
  ccd        int8    [N, N]     CCD covering each pixel at the mean pointing (-1 none, 5 and 7 are
                                back-illuminated ACIS-S chips with a different energy response)
  per_frame  float16 [N, N]     photons per readout frame in a 3x3 pixel patch: above about 0.05
                                two photons often land together (pile-up) and the counts are wrong

Not yet included: the detector's energy-dependent sensitivity and its slow loss below 1 keV.
That needs Chandra's calibration (CIAO, Linux/macOS only); see README.

Usage:  python -m pipeline.ml.epochs <set id> [--merge-days 1.5]
Writes  data/ml/<set id>/epoch_###.npz and index.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import uniform_filter

from pipeline import chandra

ROOT = chandra.ROOT
SETS = ROOT / "data" / "sets"
OUT = ROOT / "data" / "ml"
PIX = chandra.ACIS_PIX
EDGES = np.geomspace(500, 8000, 9)  # eV: 0.5, 0.71, 1, 1.41, 2, 2.83, 4, 5.66, 8 keV
NB = len(EDGES) - 1


def grid_for(ra: float, dec: float, n: int) -> WCS:
    g = WCS(naxis=2)
    g.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    g.wcs.crval = [ra, dec]
    g.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    g.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    return g


def frame_transform(fr: dict, box: dict | None, scale: float, n: int):
    """Grid-pixel transform for one frame, in native pixels: returns (M 2x2, t 2) with
    q - C = M (p - C) + t, where p is where Chandra's pointing put a photon.

    Uses the set's own alignment, in the order the viewer applies it: a 'peak' shift baked in at
    build time, then either the box fit (if any) or the image-registration shift.
    """
    C = n / 2
    M = np.eye(2)
    t = np.zeros(2)
    peak = fr.get("shift_arcsec") or [0.0, 0.0]
    t += np.array(peak, float) / PIX
    if box is not None and box.get("m"):
        m = box["m"]
        M = np.array([[m["a"], m["b"]], [m["c"], m["d"]]])
        # The box fit maps the (peak-shifted) set grid; set px -> native px multiplies translations by scale.
        t = M @ t + np.array([m["tx"], m["ty"]]) * scale
    elif fr.get("align_shift_px") and fr.get("align_reliable", True) is not False:
        t += np.array(fr["align_shift_px"], float) * scale
    return M, t, C


def observation(obsid: int, ra: float, dec: float, n: int, M, t, C):
    """Bin one observation onto the native grid. Returns arrays and metadata."""
    p = chandra.fetch(obsid, "evt2")
    if p is None:
        raise FileNotFoundError(f"no event file for {obsid}")
    with fits.open(p) as h:
        hdr = h["EVENTS"].header
        frametime = float(hdr.get("EXPTIME", 3.2))
        ra_pnt, dec_pnt = float(hdr.get("RA_PNT", ra)), float(hdr.get("DEC_PNT", dec))
        roll = float(hdr.get("ROLL_PNT", 0.0))
    w_ev, x, y, en, meta = chandra._read_events(p)
    if en is None:
        raise ValueError("no energy column (HRC)")
    g = grid_for(ra, dec, n)
    k = (en >= EDGES[0]) & (en < EDGES[-1])
    x, y, en = x[k], y[k], en[k]
    cx, cy = w_ev.all_world2pix(ra, dec, 1)
    half = n / 2 * 1.5 + 20
    near = (np.abs(x - cx) < half) & (np.abs(y - cy) < half)
    x, y, en = x[near], y[near], en[near]
    r_, d_ = w_ev.all_pix2world(x, y, 1)
    px, py = g.all_world2pix(r_, d_, 0)
    # Alignment, applied to the photons themselves.
    P = np.stack([px - C, py - C])
    Q = M @ P + t[:, None]
    qx, qy = Q[0] + C, Q[1] + C

    counts = np.zeros((NB, n, n), np.uint16)
    band = np.digitize(en, EDGES) - 1
    for b in range(NB):
        m = band == b
        img, _, _ = np.histogram2d(qy[m], qx[m], bins=n, range=[[0, n], [0, n]])
        counts[b] = np.clip(img, 0, 65535)

    frac, ccd = chandra.exposure_map(p, obsid, g, n, PIX, (float(t[0]), float(t[1])), ccd_map=True)
    exposure = frac * meta["livetime"]

    # Off-axis angle of each pixel centre from the pointing (alignment moves the sky, not the telescope).
    kk = np.arange(n) + 0.5
    gx, gy = np.meshgrid(kk, kk)
    pr, pd = g.all_pix2world(gx.ravel(), gy.ravel(), 0)
    off = SkyCoord(pr, pd, unit="deg").separation(SkyCoord(ra_pnt, dec_pnt, unit="deg")).arcmin.reshape(n, n)

    frames = max(1.0, meta["livetime"] / frametime)
    per_frame = uniform_filter(counts.sum(0).astype(np.float32), 3) * 9 / frames
    tm = Time(meta["date"])
    info = dict(obsid=obsid, date=meta["date"], mjd=float(tm.mjd), livetime=float(meta["livetime"]),
                frametime=frametime, ra_pnt=ra_pnt, dec_pnt=dec_pnt, roll=roll,
                photons=int(counts.sum()), ccds=sorted(int(c) for c in np.unique(ccd) if c >= 0))
    return counts, exposure, off.astype(np.float32), ccd, per_frame, info


def group_epochs(frames: list[dict], merge_days: float) -> list[list[dict]]:
    fs = sorted(frames, key=lambda f: f["mjd"])
    groups: list[list[dict]] = []
    for f in fs:
        if groups and f["mjd"] - groups[-1][-1]["mjd"] <= merge_days:
            groups[-1].append(f)
        else:
            groups.append([f])
    return groups


def export(set_id: str, merge_days: float = 1.5, log=print) -> Path:
    sdir = SETS / set_id
    info = json.loads((sdir / "frames.json").read_text())
    ra, dec = info["ra"], info["dec"]
    scale = info["pixel_arcsec"] / PIX
    n = int(round(info["size"] * scale))
    regions = json.loads((sdir / "regions.json").read_text()) if (sdir / "regions.json").exists() else {}
    box = regions.get("box_align")
    fits_by_obsid = {}
    if box and len(box.get("fits", [])) == len(info["frames"]):
        fits_by_obsid = {fr["obsid"]: ft for fr, ft in zip(info["frames"], box["fits"])}
    out = OUT / set_id
    out.mkdir(parents=True, exist_ok=True)
    groups = group_epochs(info["frames"], merge_days)
    log(f"{set_id}: {len(info['frames'])} observations -> {len(groups)} epochs, {n}x{n} px at {PIX}\"")
    index = []
    for e, grp in enumerate(groups):
        t0 = time.time()
        C_ = np.zeros((NB, n, n), np.uint32)
        E_ = np.zeros((n, n), np.float64)
        OFF = np.zeros((n, n), np.float64)
        CCD = np.full((n, n), -1, np.int8)
        PF = np.zeros((n, n), np.float32)
        obs = []
        for fr in grp:
            M, t, C = frame_transform(fr, fits_by_obsid.get(fr["obsid"]), scale, n)
            c, ex, off, ccd, pf, oi = observation(fr["obsid"], ra, dec, n, M, t, C)
            C_ += c
            E_ += ex
            OFF += off * ex
            take = (CCD < 0) & (ccd >= 0)
            CCD[take] = ccd[take]
            PF = np.maximum(PF, pf)
            oi["aligned_by"] = "box" if fits_by_obsid.get(fr["obsid"], {}).get("m") else ("image" if fr.get("align_shift_px") else "pointing")
            obs.append(oi)
        live = sum(o["livetime"] for o in obs)
        mjd = sum(o["mjd"] * o["livetime"] for o in obs) / live
        off = np.where(E_ > 0, OFF / np.maximum(E_, 1e-9), 0)
        name = f"epoch_{e:03d}.npz"
        np.savez_compressed(out / name, counts=np.clip(C_, 0, 65535).astype(np.uint16), exposure=E_.astype(np.float32),
                            offaxis=off.astype(np.float16), ccd=CCD, per_frame=PF.astype(np.float16))
        year = float(Time(mjd, format="mjd").decimalyear)
        index.append(dict(file=name, mjd=mjd, year=year, livetime=live, photons=int(C_.sum()),
                          obsids=[o["obsid"] for o in obs], observations=obs))
        log(f"  epoch {e:3d} {Time(mjd, format='mjd').iso[:10]}  {len(obs)} obs  {int(C_.sum()):>9,} photons  {time.time() - t0:.1f}s")
    meta = dict(set_id=set_id, title=info.get("title"), ra=ra, dec=dec, size=n, pixel_arcsec=PIX,
                bands_ev=EDGES.tolist(), merge_days=merge_days, created=time.strftime("%Y-%m-%d %H:%M"),
                epochs=index)
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    return out


def load(set_id: str):
    """(meta, list of dicts of arrays) for an exported set."""
    d = OUT / set_id
    meta = json.loads((d / "index.json").read_text())
    eps = []
    for e in meta["epochs"]:
        z = np.load(d / e["file"])
        eps.append({k: z[k] for k in z.files})
    return meta, eps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--merge-days", type=float, default=1.5)
    a = ap.parse_args()
    export(a.set_id, a.merge_days)
