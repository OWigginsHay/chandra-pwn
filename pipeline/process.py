"""Turn Chandra level 2 event files into aligned, pulsar-centred count images.

For each observation:
  1. Read photons (x, y sky pixels, energy) from the EVENTS table.
  2. Convert sky pixels to RA/Dec with the file's own tangent-plane WCS.
  3. Re-project onto one shared grid centred on the Vela pulsar
     (position moved forward for the pulsar's proper motion).
  4. Refine the centre on the measured pulsar centroid (removes ~0.5" pointing error).
  5. Bin photons into three energy bands and save as uint16 arrays.

Output (in data/sets/vela-pulsar-curated/):
  frames.json            metadata for every frame
  obs_<obsid>.bin        uint16, shape (3 bands, N, N), little-endian

Each frame also gets a geometric exposure map (chandra.exposure_map): chip
edges, gaps, subarrays, bad pixels and dither. No vignetting or chip-type
efficiency correction.
"""
import glob
import json
import time
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

import chandra

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "sets" / "vela-pulsar-curated"

N = 400                       # output image size in pixels
PIX_ARCSEC = 0.492            # native ACIS pixel
BANDS = [(500, 1200), (1200, 2000), (2000, 8000)]   # eV: soft, medium, hard
BAND_NAMES = ["0.5-1.2 keV", "1.2-2 keV", "2-8 keV"]

# Vela pulsar, J2000 position at epoch 2000.0 and proper motion (Dodson et al. 2003).
PSR = SkyCoord(
    ra="08h35m20.61149s", dec="-45d10m34.8751s",
    pm_ra_cosdec=-49.68 * u.mas / u.yr, pm_dec=29.9 * u.mas / u.yr,
    distance=287 * u.pc, obstime=Time("J2000.0"),
)


def event_wcs(hdr, cols):
    ix, iy = cols.index("x") + 1, cols.index("y") + 1
    w = WCS(naxis=2)
    w.wcs.ctype = [hdr[f"TCTYP{ix}"], hdr[f"TCTYP{iy}"]]
    w.wcs.crval = [hdr[f"TCRVL{ix}"], hdr[f"TCRVL{iy}"]]
    w.wcs.crpix = [hdr[f"TCRPX{ix}"], hdr[f"TCRPX{iy}"]]
    w.wcs.cdelt = [hdr[f"TCDLT{ix}"], hdr[f"TCDLT{iy}"]]
    return w


def grid_wcs(center):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [center.ra.deg, center.dec.deg]
    w.wcs.crpix = [N / 2 + 0.5, N / 2 + 0.5]     # FITS 1-based centre
    s = PIX_ARCSEC / 3600
    w.wcs.cdelt = [-s, s]
    return w


def centroid(px, py):
    """Pulsar centroid in grid pixels (0-based), robust to pile-up craters."""
    img, _, _ = np.histogram2d(py, px, bins=N, range=[[0, N], [0, N]])
    c = N // 2
    box = 30
    sub = gaussian_filter(img[c - box:c + box, c - box:c + box], 2.0)
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = c - box + j + 0.5, c - box + i + 0.5
    r = np.hypot(px - cx, py - cy) < 4.0 / PIX_ARCSEC
    return float(np.mean(px[r])), float(np.mean(py[r]))


def process(fn):
    with fits.open(fn) as h:
        ev = h["EVENTS"]
        hdr, d = ev.header, ev.data
        w_ev = event_wcs(hdr, ev.columns.names)
        obsid = int(hdr["OBS_ID"])
        date = hdr["DATE-OBS"]
        live = float(hdr["LIVETIME"])
        frametime = float(hdr.get("EXPTIME", 0))
        x, y, en = d["x"].astype(float), d["y"].astype(float), d["energy"].astype(float)

    keep = (en >= BANDS[0][0]) & (en < BANDS[-1][1])
    x, y, en = x[keep], y[keep], en[keep]

    t = Time(date)
    center = PSR.apply_space_motion(new_obstime=t)
    gw = grid_wcs(SkyCoord(center.ra, center.dec))

    # Only keep photons within a generous box before the costly transform.
    ra, dec = w_ev.all_pix2world(x, y, 1)
    px, py = gw.all_world2pix(ra, dec, 0)
    near = (px > -50) & (px < N + 50) & (py > -50) & (py < N + 50)
    px, py, en = px[near], py[near], en[near]

    # Shift so the measured pulsar sits exactly at the grid centre.
    cx, cy = centroid(px, py)
    dx, dy = N / 2 - cx, N / 2 - cy
    px, py = px + dx, py + dy

    cube = np.zeros((3, N, N), dtype=np.uint16)
    for b, (lo, hi) in enumerate(BANDS):
        m = (en >= lo) & (en < hi)
        img, _, _ = np.histogram2d(py[m], px[m], bins=N, range=[[0, N], [0, N]])
        cube[b] = np.clip(img, 0, 65535).astype(np.uint16)

    cube.astype("<u2").tofile(OUT / f"obs_{obsid}.bin")
    expo = chandra.exposure_map(Path(fn), obsid, gw, N, PIX_ARCSEC, (dx, dy))
    np.round(expo * 65535).astype("<u2").tofile(OUT / f"obs_{obsid}_exp.bin")
    meta = dict(
        obsid=obsid, date=date, mjd=round(t.mjd, 3), year=round(t.decimalyear, 4),
        livetime=round(live, 1), frametime=frametime,
        counts=[int(c.sum()) for c in cube],
        shift_arcsec=[round(dx * PIX_ARCSEC, 3), round(dy * PIX_ARCSEC, 3)],
        file=f"obs_{obsid}.bin", exposure_file=f"obs_{obsid}_exp.bin",
        exposure_coverage=round(float(expo.mean()), 4),
    )
    print(f"{obsid} {date[:10]} live={live:7.0f}s counts={sum(meta['counts']):7d} "
          f"shift=({meta['shift_arcsec'][0]:+.2f}\", {meta['shift_arcsec'][1]:+.2f}\")")
    return meta


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    from download import OBSIDS
    files = [f for o in OBSIDS for f in glob.glob(str(CACHE / str(o) / "*_evt2.fits.gz"))]
    frames = [process(f) for f in files]
    frames.sort(key=lambda f: f["mjd"])
    info = dict(
        id="vela-pulsar-curated", title="Vela pulsar (curated, proper-motion corrected)",
        ra=128.835883, dec=-45.176354, ra_hms="08:35:20.61", dec_dms="-45:10:34.9",
        size_arcmin=round(N * PIX_ARCSEC / 60, 2), align="peak", distance_pc=287,
        created=time.strftime("%Y-%m-%d %H:%M"), exposure_maps=True,
        target="Vela pulsar (PSR B0833-45)", size=N, pixel_arcsec=PIX_ARCSEC,
        bands=BAND_NAMES, dtype="uint16", layout="band,row,col (row 0 = south)",
        frames=frames,
    )
    (OUT / "frames.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {len(frames)} frames to {OUT}")
