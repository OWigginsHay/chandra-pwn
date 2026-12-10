"""Moving Chandra-scale frames from a saved multi-level remnant run (2026-12-10).

Resumes a checkpoint of snr.py (e.g. crab1k8x/C, all 9 levels), advances it, and renders the truth sky every
`every` years at Chandra's pixel size (0.492") for a source at d_kpc, physical brightness (render.py, with the
REACC re-acceleration ceiling). Writes a history folder that replay.py and simcalib-style tools read:
    frames.npz   rate (T, 8, N, N) float16 counts/s per pixel per band, year (T,)
    views.json   the view used;  card.json  view (ts_px: shock radius in pixels) and run info

Usage: python -m pipeline.sim.hybrid.snrmovie crab1k8x/C --keep 9 --years 10 --every 0.25 [--out NAME]
Cost on the 9-level Crab: about 100 s of solver per simulated year (RTX 3090), ~1 s per rendered frame.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from pipeline.sim.hybrid import snr
from pipeline.sim.hybrid.wide import _rstate

PIX = 0.492  # arcsec per Chandra ACIS pixel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="RUN/TAG checkpoint of snr.py")
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--years", type=float, default=10.0)
    ap.add_argument("--every", type=float, default=0.25, help="years between frames")
    ap.add_argument("--d-kpc", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=256, help="frame size, pixels")
    ap.add_argument("--los", type=int, default=192)
    ap.add_argument("--out", default="")
    z = ap.parse_args()
    run, tag = z.src.split("/")
    out = snr.bb.OUT / "realistic" / (z.out or f"{run}-move")
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((snr.bb.OUT / "snr" / run / "meta.json").read_text())
    a = argparse.Namespace(name=run + "-move", t0_yr=200.0, L0=3e39, tau0_yr=700.0, E_sn=1e51, M_ej=3.0, n_ism=1.0,
                           kick_kms=400.0, kick_dir=[0.5, 0.0, 0.866], clump_ln=0.3, core=4.0, size=z.n, size_c=z.n,
                           resume=z.src, keep=z.keep, phys=1, grad_pc=0.0, grad_dir=[1.0, 0.0, 0.0])
    for k in ("L0", "tau0_yr", "E_sn", "M_ej", "n_ism", "kick_kms", "kick_dir", "clump_ln", "grad_pc", "grad_dir"):
        setattr(a, k, m["args"].get(k, getattr(a, k)))
    from pipeline.sim.hybrid.render import HybridSky
    T_yr = 2.0  # snr.py code time unit
    rates, years, sky = [], [], None
    tw = time.time()
    with torch.no_grad():
        R = snr.Run(a)
        H = R.H
        v = dict(R.card["view"])
        meta = dict(R.info, R_ts=R.info["R_ts"] / H, times=[0.0])
        ext = z.n * PIX / 206265 * z.d_kpc * 1000 / (2 * 0.6132)  # half-width of the frame, code units
        v.update(ts_px=z.n / 2 * meta["R_ts"], zoom=H / ext, los=z.los)
        t0 = R.sim.t
        nf = int(round(z.years / z.every)) + 1
        for i in range(nf):
            if i:
                R.advance(t0 + i * z.every / T_yr)
            if sky is None:  # one sky: the brightness scale is fixed by the first frame, so changes are real
                sky = HybridSky(a.name, n=z.n, meta=meta, **v)
            sv = R.solvers()
            C = _rstate(R.sim)
            lv = [(_rstate(f), h / H) for f, h in sv[1:]]
            r = sky.rate_state(C, [(s, h) for s, h in lv if h * H >= 0.99 * ext / 4])
            r = r.cpu().numpy() if torch.is_tensor(r) else np.asarray(r)
            c0 = (r.shape[-1] - z.n) // 2
            rates.append(r[:, c0:c0 + z.n, c0:c0 + z.n].astype(np.float16))
            years.append(i * z.every)
            del C, lv
            torch.cuda.empty_cache()
            print(f"frame {i}/{nf - 1} age {T_yr * R.sim.t:.2f} yr ({time.time() - tw:.0f} s)", flush=True)
            if i % 8 == 0 or i == nf - 1:  # partial results survive a stop
                np.savez(out / "frames.npz", rate=np.stack(rates), year=np.array(years, np.float32))
    ts_px = float(meta["R_ts"] * H * 0.6132 * 2 / (z.d_kpc * 1000) * 206265 / PIX)  # shock radius in pixels
    vj = dict(v, nh=float(v.get("nh", 0.3)))
    (out / "views.json").write_text(json.dumps([vj], default=float))
    (out / "card.json").write_text(json.dumps(dict(view=dict(vj, ts_px=ts_px), src=z.src, keep=z.keep,
                                                   years=z.years, every=z.every, d_kpc=z.d_kpc,
                                                   seconds=round(time.time() - tw, 1)), default=float))
    print(f"-> {out} ({time.time() - tw:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
