"""Statistics of the real Chandra observations in data/cache, to make the simulated observation (observe.py) match
them (spike, 2026-12-10).

    headers   one row per observation: set-up keywords (grating, chips on, subarray, frame time, read mode, roll,
              livetime) -> data/realstats/headers.csv
    bkg       per observation and chip: background counts per second per pixel in 8 bands, from events far from
              bright sources, plus the light curve's flare share -> data/realstats/bkg.csv

Usage: python -m pipeline.sim.realstats headers | bkg [--n 80]
"""
from __future__ import annotations

import argparse
import csv
import glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path("data/realstats")
KEYS = ["OBS_ID", "OBJECT", "INSTRUME", "DETNAM", "GRATING", "READMODE", "DATAMODE", "EXPTIME", "TIMEDEL", "FIRSTROW",
        "NROWS", "LIVETIME", "ONTIME", "ROLL_NOM", "DATE-OBS", "RA_NOM", "DEC_NOM", "RA_TARG", "DEC_TARG", "SIM_Z",
        "FP_TEMP", "NAXIS2"]


def evt_files():
    return sorted(glob.glob("data/cache/*/*evt2*.fits*"))


def _hdr(f):
    from astropy.io import fits
    try:
        h = fits.getheader(f, 1)
        return {k: h.get(k) for k in KEYS} | dict(file=f)
    except Exception as e:  # truncated download
        return dict(file=f, error=repr(e))


def headers():
    OUT.mkdir(parents=True, exist_ok=True)
    fs = evt_files()
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(_hdr, fs))
    with open(OUT / "headers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, KEYS + ["file", "error"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} headers -> {OUT / 'headers.csv'}")




def _bkg(f):
    """Per chip: background rate per pixel per band (mean over the faintest 30% of 32x32-pixel blocks) and the
    flare share (time-binned 500 s light curve: max / median of the chip's block-median counts)."""
    from astropy.io import fits
    from pipeline.ml.epochs import EDGES
    try:
        with fits.open(f, memmap=True) as h:
            hd, d = h[1].header, h[1].data
            ccd, cx, cy, en, t = (np.asarray(d[k]) for k in ("ccd_id", "chipx", "chipy", "energy", "time"))
            live, nrows, first = float(hd["LIVETIME"]), int(hd.get("NROWS") or 1024), int(hd.get("FIRSTROW") or 1)
    except Exception as e:
        return [dict(file=f, error=repr(e))]
    band = np.digitize(en, EDGES) - 1
    ok = (band >= 0) & (band < 8)
    rows = []
    for c in np.unique(ccd):
        m = ok & (ccd == c)
        if m.sum() < 500:
            continue
        bx, by = (cx[m] - 1) // 32, (cy[m] - first) // 32
        nby = max(1, nrows // 32)
        good = (by >= 0) & (by < nby) & (bx >= 0) & (bx < 32)
        blk = (by[good] * 32 + bx[good])
        hist = np.zeros((8, 32 * nby))
        np.add.at(hist, (band[m][good], blk), 1)
        tot = hist.sum(0)
        faint = tot <= np.quantile(tot, 0.3)  # faintest 30% of blocks: sources and diffuse emission drop out
        rate = hist[:, faint].sum(1) / (faint.sum() * live * 1024)  # counts / s / px
        src_share = float(1 - np.median(tot) * tot.size / max(tot.sum(), 1))
        tb = np.arange(t[m].min(), t[m].max() + 500, 500)
        lc = np.histogram(t[m], tb)[0][:-1] if len(tb) > 2 else np.array([1])
        flare = float(lc.max() / max(np.median(lc), 1)) if len(lc) > 3 else 1.0
        rows.append(dict(file=f, obs=hd.get("OBS_ID"), date=hd.get("DATE-OBS"), ccd=int(c), bi=int(c in (5, 7)),
                         nrows=nrows, frametime=hd.get("EXPTIME"), live=live, mode=hd.get("DATAMODE"),
                         src_share=round(src_share, 4), flare=round(flare, 3),
                         **{f"b{i}": float(rate[i]) for i in range(8)}))
    return rows


def bkg(n):
    import os
    fs = [f for f in evt_files() if os.path.getsize(f) < 150e6]
    rng = np.random.default_rng(0)
    fs = list(rng.choice(fs, min(n, len(fs)), replace=False))
    with ThreadPoolExecutor(6) as ex:
        rows = [r for rr in ex.map(_bkg, fs) for r in rr]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k[0] == "b" and k[1:].isdigit(), k))
    with open(OUT / "bkg.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} chip rows from {len(fs)} files -> {OUT / 'bkg.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["headers", "bkg"])
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()
    if a.what == "headers":
        headers()
    else:
        bkg(a.n)
