"""Score fastgen histories with the real-Crab statistics of pipeline.sim.calibrate (2026-12-10).

Each history's truth frames are observed ideally (photon noise only, pulsar blanked as the piled-up real one, about as many photons per frame as a real
Crab epoch: 1.5e6), so the scores measure the simulated sky, not the instrument. r50_ts: half-light radius in shock
radii (card view.ts_px; real Crab ~31.2" / 14"). var_in / var_out: year-to-year change at 0.5-3 / 3-5 shock radii
(var_radial), from the noise-free truth for sims. The real Crab set is scored as in
calibrate.py.

Usage: python -m pipeline.sim.hybrid.simcalib DIR [DIR ...]   (DIR: a fastgen history folder)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pipeline.sim import calibrate as cal

REAL = "crab-pulsar-20261206-024641"
KEYS = ("sharp", "wisp", "ps_slope", "hard_sd", "hard_grad", "r50", "var_0.3-1.5yr", "var_in", "var_out")
RTS_REAL = 28.5  # real Crab shock radius in pixels (~14")


def var_radial(F, years, ts_px, bands=((0.5, 3.0), (3.0, 5.0))):
    """Year-to-year change (lags 0.5-1.5 yr) by distance from the brightest block, in shock radii: rms change of
    4 px blocks (0.15 R_ts for the Crab) over the brighter half of the blocks, totals matched per pair. F: (T, n, n)
    photons/s per pixel. Measured 2026-12-10: real Crab 0.08-0.11; fastgen mid tier seed 3000: 0.46-0.51."""
    k = 4
    n = F.shape[-1] // k * k
    Fb = F[:, :n, :n].reshape(len(F), n // k, k, n // k, k).sum((-1, -3))
    tot = Fb.sum(0)
    py, px = np.unravel_index(np.argmax(tot), tot.shape)
    yy, xx = np.indices(tot.shape)
    rr = np.hypot(yy - py, xx - px) * k / ts_px
    out = []
    for lo, hi in bands:
        m = (rr >= lo) & (rr < hi) & (tot > np.percentile(tot, 50))
        num = den = 0.0
        for i in range(len(years)):
            for j in range(i + 1, len(years)):
                if 0.5 <= abs(years[j] - years[i]) < 1.5 and m.sum() > 5:
                    f1, f2 = Fb[i][m], Fb[j][m]
                    f2 = f2 * f1.sum() / f2.sum()
                    num += ((f1 - f2) ** 2).sum()
                    den += (((f1 + f2) / 2) ** 2).sum()
        out.append(float(np.sqrt(num / den)) if den else float("nan"))
    return out


def sim_metrics(d, photons=1.5e6, seed=0):
    d = Path(d)
    z = np.load(d / "frames.npz")
    r = z["rate"].astype(np.float32)
    rng = np.random.default_rng(seed)
    T = photons / r.sum((1, 2, 3)).mean()
    C = rng.poisson(r * T).astype(np.float32)
    # The real Crab pulsar is piled up into a dark hole; a bright point would flatten the power spectrum. Blank a
    # 4 px disc at the brightest pixel in every frame, as the real data has.
    tot = C.sum((0, 1))
    py, px = np.unravel_index(np.argmax(tot), tot.shape)
    yy, xx = np.indices(tot.shape)
    C[:, :, np.hypot(yy - py, xx - px) <= 4] = 0
    E = np.full((len(r),) + r.shape[-2:], T, np.float32)
    years = 2000.0 + z["year"].astype(float)
    old = cal.load
    cal.load = lambda _s: (C, E, years, 0.492)
    try:
        m = cal.metrics(d.name)
    finally:
        cal.load = old
    card = json.loads((d / "card.json").read_text())
    ts = card["view"]["ts_px"]
    m["r50_ts"] = m["r50"] / 0.492 / ts
    m["var_in"], m["var_out"] = var_radial(r.sum(1), z["year"], ts)  # noise-free truth
    return m


def table(dirs):
    real = cal.metrics(REAL)
    real["r50_ts"] = real["r50"] / 14.0
    C, E, years, _ = cal.load(REAL)
    ok = E > 0.5 * E.max(axis=(1, 2), keepdims=True)
    good = ok.mean((1, 2)) > 0.6  # epochs that cover most of the field
    F = np.where(ok, C.sum(1) / np.maximum(E, 1e-9), 0)[good]
    real["var_in"], real["var_out"] = var_radial(F, years[good], RTS_REAL)  # includes photon noise: an upper bound
    rows = [("real Crab", real)] + [(str(Path(d).relative_to("data/hybrid")) if "data/hybrid" in str(d) else str(d), sim_metrics(d)) for d in dirs]
    keys = KEYS + ("r50_ts",)
    print(f"{'':34s}" + "".join(f"{k[:13]:>14s}" for k in keys))
    for name, m in rows:
        print(f"{name[:34]:34s}" + "".join(f"{m.get(k, float('nan')):14.3f}" for k in keys))
    return rows


if __name__ == "__main__":
    table(sys.argv[1:])
