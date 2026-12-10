"""Chandra archive access and image building, for any sky position.

search()        observations pointed near a coordinate (HEASARC 'chanmaster' table)
fov_check()     is the coordinate on an active chip? (uses the observation's fov1 file)
fetch()         download and cache archive files (evt2, fov1) per ObsID
full_field()    binned image of a whole observation, for previews
cutout()        aligned multi-band count image around a coordinate
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
ARCHIVE = "https://cxc.cfa.harvard.edu/cdaftp/byobsid/{d}/{o}/primary/"
ACIS_PIX = 0.492  # arcsec
BANDS = [(500, 1200), (1200, 2000), (2000, 8000)]  # eV
BAND_NAMES = ["0.5-1.2 keV", "1.2-2 keV", "2-8 keV"]

_locks: dict[int, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(obsid: int) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(obsid, threading.Lock())


# ---------------------------------------------------------------- search

def parse_coord(text: str) -> SkyCoord:
    """Accept '128.836 -45.176', '08:35:20.6 -45:10:35', '08h35m20s -45d10m35s' or an object name."""
    t = text.strip()
    # Pasted coordinates often carry labels ("RA ... Dec ...", "α=", "δ=") and typographic minus
    # or dash signs. Strip those first; names are only sent to the resolver if nothing parses.
    c = t
    for ch in "−–—‒":  # minus sign, en dash, em dash, figure dash
        c = c.replace(ch, "-")
    c = re.sub(r"(?i)\b(ra|dec|decl|declination|right\s+ascension|j2000)\b\s*[:=]?", " ", c)
    c = re.sub(r"[αδ]\s*[:=]?", " ", c)
    parts = c.replace(",", " ").replace(";", " ").split()
    if len(parts) == 2:
        try:
            a, b = float(parts[0]), float(parts[1])
            return SkyCoord(a, b, unit="deg")
        except ValueError:
            pass
        try:
            return SkyCoord(parts[0], parts[1], unit=(u.hourangle, u.deg))
        except Exception:
            pass
    if len(parts) == 6:
        try:
            return SkyCoord(" ".join(parts[:3]), " ".join(parts[3:]), unit=(u.hourangle, u.deg))
        except Exception:
            pass
    try:
        return SkyCoord.from_name(t)  # CDS Sesame name resolver
    except Exception:
        # A bare designation like "J1745-2900" needs its catalogue prefix. Try the common X-ray ones.
        if re.fullmatch(r"[JB]\d{4}(\.\d+)?[+-]\d{2,4}(\.\d+)?", t.replace(" ", "")):
            for pre in ("SGR", "PSR", "CXOU", "XMMU", "1RXS", "Swift", "MAXI", "XTE", "IGR", "AXP", "1E"):
                try:
                    return SkyCoord.from_name(f"{pre} {t.replace(' ', '')}")
                except Exception:
                    continue
        raise


def search(coord: SkyCoord, radius_arcmin: float) -> list[dict]:
    from astroquery.heasarc import Heasarc

    tab = Heasarc.query_region(coord, catalog="chanmaster", radius=radius_arcmin * u.arcmin, columns="*")
    out = []
    for r in tab:
        pc = SkyCoord(float(r["ra"]), float(r["dec"]), unit="deg")
        mode = str(r["data_mode"]).strip()
        det = str(r["detector"]).strip()
        grat = str(r["grating"]).strip()
        status = str(r["status"]).strip()
        try:
            mjd = float(r["time"])
            date = Time(mjd, format="mjd").isot[:19]
        except Exception:
            mjd, date = None, None
        try:
            pub = Time(float(r["public_date"]), format="mjd").isot[:10]
        except Exception:
            pub = None
        imaging = det.startswith("ACIS") and grat == "NONE" and mode.startswith("TE")
        out.append(dict(
            obsid=int(r["obsid"]), name=str(r["name"]).strip(), detector=det, grating=grat,
            data_mode=mode, status=status, mjd=mjd, date=date, public_date=pub,
            exposure=float(r["exposure"]) if r["exposure"] is not np.ma.masked else 0.0,
            pi=str(r["pi"]).strip(), ra=pc.ra.deg, dec=pc.dec.deg,
            offset_arcmin=round(pc.separation(coord).arcmin, 2),
            imaging=imaging,
            supported=imaging and status == "archived",
        ))
    out.sort(key=lambda d: d["mjd"] or 1e9)
    return out


# ---------------------------------------------------------------- files

def _listing(obsid: int) -> list[str]:
    url = ARCHIVE.format(d=obsid % 10, o=obsid)
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        return []
    return re.findall(r'href="([^"/]+\.fits(?:\.gz)?)"', r.text)


def remote_size(obsid: int, kind: str = "evt2") -> int:
    """Bytes still to download for this file: 0 if cached, -1 if not in the archive."""
    d = CACHE / str(obsid)
    if d.exists() and list(d.glob(f"*_{kind}.fits.gz")):
        return 0
    names = [n for n in _listing(obsid) if n.endswith(f"_{kind}.fits.gz")]
    if not names:
        return -1
    r = requests.head(ARCHIVE.format(d=obsid % 10, o=obsid) + sorted(names)[0], timeout=60)
    size = int(r.headers.get("content-length", 0))
    part = d / (sorted(names)[0] + ".part")
    return max(0, size - part.stat().st_size) if part.exists() else size


def fetch(obsid: int, kind: str, progress=None) -> Path | None:
    """kind: 'evt2' or 'fov1'. Returns cached path, downloading if needed."""
    d = CACHE / str(obsid)
    d.mkdir(parents=True, exist_ok=True)
    with _lock(obsid):
        have = list(d.glob(f"*_{kind}.fits.gz"))
        if have:
            return have[0]
        names = [n for n in _listing(obsid) if n.endswith(f"_{kind}.fits.gz")]
        if not names:
            return None
        name = sorted(names)[0]
        url = ARCHIVE.format(d=obsid % 10, o=obsid) + name
        tmp = d / (name + ".part")
        # Resume an interrupted download. A .part file not starting with the gzip
        # magic bytes was saved unzipped by an older version and can't be resumed.
        have = 0
        if tmp.exists():
            with open(tmp, "rb") as f:
                have = tmp.stat().st_size if f.read(2) == b"\x1f\x8b" else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with requests.get(url, stream=True, timeout=600, headers=headers) as r:
            if r.status_code == 416 and have:  # nothing left to send: the .part is already complete
                dest = d / name
                tmp.rename(dest)
                return dest
            r.raise_for_status()
            resumed = r.status_code == 206
            got = have if resumed else 0
            total = int(r.headers.get("content-length", 0)) + got
            if progress:
                progress(got, total)  # starting point, so callers count only new bytes
            with open(tmp, "ab" if resumed else "wb") as f:
                # The archive labels .gz files "Content-Encoding: gzip", so a normal read
                # would unzip them on the fly. Keep the bytes as sent (3-4x less disk).
                for chunk in r.raw.stream(1 << 20, decode_content=False):
                    f.write(chunk)
                    got += len(chunk)
                    if progress:
                        progress(got, total)
        dest = d / name
        tmp.rename(dest)
        return dest


# ---------------------------------------------------------------- geometry

def _col_wcs(hdr, cols, xname="x", yname="y") -> WCS:
    names = [c.lower() for c in cols]
    ix, iy = names.index(xname) + 1, names.index(yname) + 1
    w = WCS(naxis=2)
    w.wcs.ctype = [hdr[f"TCTYP{ix}"], hdr[f"TCTYP{iy}"]]
    w.wcs.crval = [hdr[f"TCRVL{ix}"], hdr[f"TCRVL{iy}"]]
    w.wcs.crpix = [hdr[f"TCRPX{ix}"], hdr[f"TCRPX{iy}"]]
    w.wcs.cdelt = [hdr[f"TCDLT{ix}"], hdr[f"TCDLT{iy}"]]
    return w


def _in_poly(x: float, y: float, px: np.ndarray, py: np.ndarray) -> bool:
    ok = ~np.isnan(px)
    px, py = px[ok], py[ok]
    inside = False
    j = len(px) - 1
    for i in range(len(px)):
        if (py[i] > y) != (py[j] > y) and x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i]:
            inside = not inside
        j = i
    return inside


def read_fov(obsid: int):
    """Chip outlines as lists of (ra, dec) arrays plus CCD ids."""
    p = fetch(obsid, "fov1")
    if p is None:
        return None
    with fits.open(p) as h:
        t = h[1]
        w = _col_wcs(t.header, t.columns.names)
        chips = []
        for row in t.data:
            x, y = np.array(row["X"], float), np.array(row["Y"], float)
            ok = ~np.isnan(x)
            ra, dec = w.all_pix2world(x[ok], y[ok], 1)
            chips.append(dict(ccd=int(row["CCD_ID"]), x=x, y=y, ra=ra, dec=dec))
        return w, chips


def fov_check(obsid: int, coord: SkyCoord) -> dict:
    try:
        fov = read_fov(obsid)
    except Exception as e:  # noqa: BLE001
        return dict(obsid=obsid, on_chip=None, error=str(e))
    if fov is None:
        return dict(obsid=obsid, on_chip=None, error="no fov file (not public yet?)")
    w, chips = fov
    x, y = w.all_world2pix(coord.ra.deg, coord.dec.deg, 1)
    for c in chips:
        if _in_poly(float(x), float(y), c["x"], c["y"]):
            return dict(obsid=obsid, on_chip=True, ccd=c["ccd"])
    return dict(obsid=obsid, on_chip=False)


# ---------------------------------------------------------------- images

def _read_events(path: Path):
    with fits.open(path) as h:
        ev = h["EVENTS"]
        hdr, d = ev.header, ev.data
        names = [c.lower() for c in ev.columns.names]
        w = _col_wcs(hdr, ev.columns.names)
        x = np.asarray(d["x"], float)
        y = np.asarray(d["y"], float)
        en = np.asarray(d["energy"], float) if "energy" in names else None
        meta = dict(
            obsid=int(hdr["OBS_ID"]), date=hdr["DATE-OBS"], livetime=float(hdr.get("LIVETIME", hdr.get("EXPOSURE", 0))),
            instrument=hdr.get("INSTRUME", ""), object=hdr.get("OBJECT", ""),
        )
    return w, x, y, en, meta


def full_field(obsid: int, coord: SkyCoord, max_px: int = 640):
    """Whole-observation image binned to fit max_px, with chip outlines and the target in image pixels."""
    p = fetch(obsid, "evt2")
    if p is None:
        raise FileNotFoundError("event file not available")
    w, x, y, en, meta = _read_events(p)
    if en is not None:
        k = (en >= 500) & (en < 8000)
        x, y = x[k], y[k]
    fov = read_fov(obsid)
    if fov:
        xs = np.concatenate([c["x"][~np.isnan(c["x"])] for c in fov[1]])
        ys = np.concatenate([c["y"][~np.isnan(c["y"])] for c in fov[1]])
        x0, x1, y0, y1 = xs.min() - 20, xs.max() + 20, ys.min() - 20, ys.max() + 20
    else:
        x0, x1, y0, y1 = np.percentile(x, 0.1), np.percentile(x, 99.9), np.percentile(y, 0.1), np.percentile(y, 99.9)
    span = max(x1 - x0, y1 - y0)
    b = max(1, int(np.ceil(span / max_px)))
    nx, ny = int(np.ceil((x1 - x0) / b)), int(np.ceil((y1 - y0) / b))
    img, _, _ = np.histogram2d(y, x, bins=[ny, nx], range=[[y0, y0 + ny * b], [x0, x0 + nx * b]])
    tx, ty = w.all_world2pix(coord.ra.deg, coord.dec.deg, 1)
    to_img = lambda px, py: ((np.asarray(px) - x0) / b, ny - (np.asarray(py) - y0) / b)  # noqa: E731  (north up)
    chips = []
    if fov:
        for c in fov[1]:
            ok = ~np.isnan(c["x"])
            ix, iy = to_img(c["x"][ok], c["y"][ok])
            chips.append(dict(ccd=c["ccd"], points=np.round(np.stack([ix, iy], 1), 1).tolist()))
    tix, tiy = to_img(tx, ty)
    meta.update(width=nx, height=ny, bin_arcsec=b * ACIS_PIX, target=[float(tix), float(tiy)], chips=chips,
                photons=int(len(x)))
    return np.flipud(img), meta


# ---------------------------------------------------------------- exposure maps
#
# A geometric exposure map without CIAO. For each output pixel it gives the
# fraction of the observation's live time during which that patch of sky fell
# on a working detector pixel. It accounts for chip edges, chip gaps, subarrays,
# bad pixels and columns, and the telescope's dither. It does not include
# mirror vignetting or the different efficiency of front- and back-illuminated
# chips, so it is not a full flux calibration.

def _affine_fit(src_a, src_b, dst):
    """Least-squares dst = c0 + c1*a + c2*b. Returns (c0, c1, c2)."""
    A = np.column_stack([np.ones_like(src_a), src_a, src_b])
    return np.linalg.lstsq(A, dst, rcond=None)[0]


def _affine_inverse(fx, fy):
    """Invert (x, y) = (fx0 + fx1 a + fx2 b, fy0 + fy1 a + fy2 b) to a function returning (a, b)."""
    M = np.array([[fx[1], fx[2]], [fy[1], fy[2]]])
    Mi = np.linalg.inv(M)
    c = np.array([fx[0], fy[0]])

    def inv(x, y):
        dx, dy = x - c[0], y - c[1]
        return Mi[0, 0] * dx + Mi[0, 1] * dy, Mi[1, 0] * dx + Mi[1, 1] * dy
    return inv


def _bad_pixels(obsid: int) -> dict[int, list]:
    """Bad pixel rectangles per CCD, in 1-based chip pixels: {ccd: [(x0, x1, y0, y1), ...]}."""
    out: dict[int, list] = {}
    try:
        p = fetch(obsid, "bpix1")
    except Exception:  # noqa: BLE001
        p = None
    if p is None:
        return out
    with fits.open(p) as h:
        for hdu in h[1:]:
            if hdu.header.get("EXTNAME") != "BADPIX":
                continue
            ccd = int(hdu.header.get("CCD_ID", hdu.header.get("EXTVER", -1)))
            rects = []
            for row in hdu.data:
                cx, cy = row["CHIPX"], row["CHIPY"]
                rects.append((int(cx[0]), int(cx[1]), int(cy[0]), int(cy[1])))
            out[ccd] = rects
    return out


def exposure_map(evt_path: Path, obsid: int, grid: WCS, n: int, pix: float,
                 shift_px=(0.0, 0.0), sub: int = 2, ccd_map: bool = False):
    """Fraction of live time (0-1) each output pixel was on a good detector pixel.

    grid is the cutout WCS (0-based pixel k spans grid coordinate [k, k+1)).
    shift_px is the alignment shift that was added to event grid positions.
    Row 0 is the south edge, matching cutout().
    With ccd_map, also returns the CCD each pixel centre falls on at the mean pointing (-1 for none).
    """
    from scipy.signal import fftconvolve

    with fits.open(evt_path) as h:
        ev = h["EVENTS"]
        w_ev = _col_wcs(ev.header, ev.columns.names)
        d = ev.data
        # 2 million events are plenty for the fits, chip edges and dither path,
        # and keep memory low on very bright targets (tens of millions of events).
        rng = np.random.default_rng(0)
        nev = len(d)
        sel = np.sort(rng.choice(nev, size=nev if nev <= 2_000_000 else 2_000_000, replace=False))
        ccd = np.asarray(d["ccd_id"][sel], int)
        chipx = np.asarray(d["chipx"][sel], float)
        chipy = np.asarray(d["chipy"][sel], float)
        detx = np.asarray(d["detx"][sel], float)
        dety = np.asarray(d["dety"][sel], float)
        x = np.asarray(d["x"][sel], float)
        y = np.asarray(d["y"][sel], float)
        t = np.asarray(d["time"][sel], float)

    # 1. Mean focal-plane -> sky mapping, and the dither path as the residual over time.
    pick = rng.choice(len(x), size=min(len(x), 400_000), replace=False)
    fx = _affine_fit(detx[pick], dety[pick], x[pick])
    fy = _affine_fit(detx[pick], dety[pick], y[pick])
    rx = x - (fx[0] + fx[1] * detx + fx[2] * dety)
    ry = y - (fy[0] + fy[1] * detx + fy[2] * dety)
    tb = ((t - t.min()) / 2.0).astype(int)  # 2 s bins; dither period is ~700-1000 s
    cnt = np.bincount(tb)
    ok = cnt > 0
    mrx = (np.bincount(tb, rx) [ok] / cnt[ok])
    mry = (np.bincount(tb, ry)[ok] / cnt[ok])
    det_to_sky_inv = _affine_inverse(fx, fy)

    # 2. Chip -> focal plane per CCD (fixed geometry), inverted; active area and bad pixels.
    bad = _bad_pixels(obsid)
    chips = {}
    for c in np.unique(ccd):
        m = ccd == c
        if m.sum() < 50:
            continue
        cx_ = _affine_fit(chipx[m], chipy[m], detx[m])
        cy_ = _affine_fit(chipx[m], chipy[m], dety[m])
        mask = np.zeros((1026, 1026), bool)  # 1-based chip pixels with a border
        x0, x1 = int(chipx[m].min()), int(chipx[m].max())
        y0, y1 = int(chipy[m].min()), int(chipy[m].max())
        mask[y0:y1 + 1, x0:x1 + 1] = True
        for bx0, bx1, by0, by1 in bad.get(int(c), []):
            mask[max(by0, 0):by1 + 1, max(bx0, 0):bx1 + 1] = False
        chips[int(c)] = (_affine_inverse(cx_, cy_), mask)

    # 3. Which chip pixel does each (sub-sampled) output pixel land on, at the mean pointing?
    ns = n * sub
    k = (np.arange(ns) + 0.5) / sub  # grid coordinate of sub-pixel centres
    gx, gy = np.meshgrid(k - shift_px[0], k - shift_px[1])
    ra, dec = grid.all_pix2world(gx.ravel(), gy.ravel(), 0)
    sx, sy = w_ev.all_world2pix(ra, dec, 1)
    dxp, dyp = det_to_sky_inv(sx, sy)
    cover = np.zeros(ns * ns, np.float32)
    which = np.full(ns * ns, -1, np.int16)
    for cid, (inv, mask) in chips.items():
        ax, ay = inv(dxp, dyp)
        ix, iy = np.rint(ax).astype(int), np.rint(ay).astype(int)
        inside = (ix >= 1) & (ix <= 1024) & (iy >= 1) & (iy <= 1024)
        which[inside] = cid
        hit = np.zeros_like(inside)
        hit[inside] = mask[iy[inside], ix[inside]]
        cover[hit] = 1.0
    cover = cover.reshape(ns, ns)

    # 4. Blur by the dither path (time-weighted histogram of pointing offsets).
    scale = (ACIS_PIX / pix) * sub  # event sky px -> sub-grid px (same orientation)
    ox, oy = mrx * scale, mry * scale
    r = int(np.ceil(max(np.abs(ox).max(), np.abs(oy).max()))) + 1
    kern, _, _ = np.histogram2d(oy, ox, bins=2 * r + 1, range=[[-r - 0.5, r + 0.5], [-r - 0.5, r + 0.5]])
    kern /= kern.sum()
    expo = fftconvolve(cover, kern, mode="same")

    # 5. Back to output resolution.
    expo = expo.reshape(n, sub, n, sub).mean(axis=(1, 3))
    expo = np.clip(expo, 0, 1).astype(np.float32)
    if ccd_map:
        return expo, which.reshape(ns, ns)[sub // 2::sub, sub // 2::sub].astype(np.int8)
    return expo


@dataclass
class CutoutSpec:
    ra: float
    dec: float
    size_arcmin: float = 3.0
    align: str = "none"  # 'none' or 'peak'
    extra_shift: tuple = (0.0, 0.0)  # (dx, dy) grid px from frame-to-frame registration (align.py)

    def grid(self):
        pix = ACIS_PIX
        n = int(round(self.size_arcmin * 60 / pix))
        while n > 512:  # keep frames small: bin up in whole ACIS pixels
            pix += ACIS_PIX
            n = int(round(self.size_arcmin * 60 / pix))
        return n, pix


def cutout(obsid: int, spec: CutoutSpec, progress=None):
    """Returns (uint16 cube [3, n, n], meta). Row 0 is the south edge."""
    p = fetch(obsid, "evt2", progress)
    if p is None:
        raise FileNotFoundError("event file not available")
    w_ev, x, y, en, meta = _read_events(p)
    if en is None:
        raise ValueError("no energy column (HRC data is not supported yet)")
    n, pix = spec.grid()

    g = WCS(naxis=2)
    g.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    g.wcs.crval = [spec.ra, spec.dec]
    g.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    g.wcs.cdelt = [-pix / 3600, pix / 3600]

    k = (en >= BANDS[0][0]) & (en < BANDS[-1][1])
    x, y, en = x[k], y[k], en[k]
    # Cheap pre-cut in event sky pixels before the full transform.
    cx, cy = w_ev.all_world2pix(spec.ra, spec.dec, 1)
    half = (n * pix / ACIS_PIX) / 2 * 1.5 + 20
    near = (np.abs(x - cx) < half) & (np.abs(y - cy) < half)
    x, y, en = x[near], y[near], en[near]
    ra, dec = w_ev.all_pix2world(x, y, 1)
    px, py = g.all_world2pix(ra, dec, 0)

    shift = [0.0, 0.0]
    dx = dy = 0.0
    if spec.align == "peak" and len(px):
        img, _, _ = np.histogram2d(py, px, bins=n, range=[[0, n], [0, n]])
        box = max(4, int(10 / pix))  # search 10" around the centre
        c = n // 2
        sub = gaussian_filter(img[c - box:c + box, c - box:c + box], 1.5)
        j, i = np.unravel_index(np.argmax(sub), sub.shape)
        pyc, pxc = c - box + j + 0.5, c - box + i + 0.5
        r = np.hypot(px - pxc, py - pyc) < 3.0 / pix
        if r.sum() > 20:
            dx, dy = n / 2 - px[r].mean(), n / 2 - py[r].mean()
            px, py = px + dx, py + dy
            shift = [round(float(dx * pix), 3), round(float(dy * pix), 3)]

    # Registration shift measured against the other frames (exact: applied to photons, not pixels).
    ex, ey = spec.extra_shift
    px, py = px + ex, py + ey
    dx, dy = dx + ex, dy + ey

    cube = np.zeros((3, n, n), dtype=np.uint16)
    for b, (lo, hi) in enumerate(BANDS):
        m = (en >= lo) & (en < hi)
        img, _, _ = np.histogram2d(py[m], px[m], bins=n, range=[[0, n], [0, n]])
        cube[b] = np.clip(img, 0, 65535).astype(np.uint16)
    expo = exposure_map(p, obsid, g, n, pix, (dx, dy))
    t = Time(meta["date"])
    meta.update(
        mjd=round(t.mjd, 3), year=round(t.decimalyear, 4), counts=[int(c.sum()) for c in cube],
        shift_arcsec=shift, frametime=0.0, exposure_coverage=round(float(expo.mean()), 4),
    )
    return cube, expo, meta, n, pix
