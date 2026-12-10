"""Write simulated sets in the same layout as pipeline/ml/epochs.py, so training reads them unchanged.

Each set is data/ml/sim-<kind>-<seed>/ with epoch_###.npz, index.json, and truth/epoch_###.npz
(the noise-free sky rate at that epoch's date, float16 [8, N, N], photons/s/px on-axis at launch).
The truth at any other date comes from truth_at(set_id, year), which rebuilds the sky from its seed.

Usage:
  python -m pipeline.sim.make --kinds vela crab casa kepler tycho --per-kind 4 --size 512
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from astropy.time import Time

from pipeline.ml.epochs import EDGES, OUT, PIX
from pipeline.sim.observe import observe, observe_torch, schedule
from pipeline.sim.sky import make_sky


def set_name(kind: str, seed: int) -> str:
    return f"sim-{kind}-{seed:04d}"


def build(kind: str, seed: int, n: int, truth: bool = True, gpu: bool = False, static: bool = False, sky=None) -> str:
    """static: the sky is frozen at 2012.0 while the observing setup runs as usual. A control: any
    change between its epochs comes from the telescope, not the object."""
    t0 = time.time()
    sid = set_name(kind, seed) if not static else f"sim-{kind}-static-{seed:04d}"
    out = OUT / sid
    if out.exists():
        shutil.rmtree(out)  # also drops the trainer's unpacked cache (mm/), which would be stale
    (out / "truth").mkdir(parents=True)
    sky = sky if sky is not None else make_sky(kind, seed, n)
    rng = np.random.default_rng(seed + 1_000_000)
    eps = schedule(rng, kind)
    index = []
    # Compressing and writing an epoch takes ~0.1 s of CPU while the GPU waits; a writer thread does it
    # while the next epoch renders (zlib releases the GIL).
    io = ThreadPoolExecutor(2)
    pend = []
    for e, ep in enumerate(eps):
        rate = sky.rate(2012.0 if static else ep["year"])
        obs = observe_torch if gpu else observe
        counts, exposure, off, ccd, pf, info = obs(rng, rate, ep, nh=sky.nh)
        name = f"epoch_{e:03d}.npz"
        pend.append(io.submit(np.savez_compressed, out / name, counts=counts, exposure=exposure, offaxis=off, ccd=ccd,
                              per_frame=pf))
        if truth:
            pend.append(io.submit(np.savez_compressed, out / "truth" / name, rate=rate.astype(np.float16)))
        mjd = float(Time(ep["year"], format="decimalyear").mjd)
        obs = dict(obsid=-(seed * 1000 + e), date=Time(mjd, format="mjd").isot, mjd=mjd, livetime=ep["livetime"],
                   frametime=ep["frametime"], ra_pnt=0.0, dec_pnt=0.0, roll=info["roll_deg"],
                   photons=int(counts.sum()), ccds=sorted(int(c) for c in np.unique(ccd) if c >= 0),
                   aligned_by="sim", sim=info)
        index.append(dict(file=name, mjd=mjd, year=ep["year"], livetime=ep["livetime"], photons=int(counts.sum()),
                          obsids=[obs["obsid"]], observations=[obs]))
    for f in pend:
        f.result()  # raise any write error here
    io.shutdown()
    meta = dict(set_id=sid, title=f"Simulated {kind} #{seed}", ra=0.0, dec=0.0, size=n, pixel_arcsec=PIX,
                bands_ev=EDGES.tolist(), merge_days=1.5, created=time.strftime("%Y-%m-%d %H:%M"),
                sim=dict(seed=seed, **{k: _js(v) for k, v in sky.params().items()}), epochs=index)
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    return f"{sid}: {len(eps)} epochs, median {int(np.median([x['photons'] for x in index])):,} photons, {time.time() - t0:.0f}s"


def _js(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, list):
        return [_js(x) for x in v]
    if isinstance(v, dict):
        return {k: _js(x) for k, x in v.items()}
    return v


def truth_at(set_id: str, year: float) -> np.ndarray:
    """Noise-free sky [8, N, N] at any date, rebuilt from the set's seed."""
    meta = json.loads((OUT / set_id / "index.json").read_text())
    s = meta["sim"]
    return make_sky(s["kind"], s["seed"], meta["size"]).rate(year)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["vela", "crab", "casa", "kepler", "tycho"])
    ap.add_argument("--per-kind", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-truth", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="CPU processes even when a GPU is available")
    ap.add_argument("--static", action="store_true", help="freeze the sky (instrument-only control sets)")
    ap.add_argument("--no-prefetch", action="store_true", help="GPU: build each sky only after the last is written")
    a = ap.parse_args()
    jobs = [(k, a.first_seed + i, a.size, not a.no_truth) for k in a.kinds for i in range(a.per_kind)]
    if not a.cpu and _gpu():
        # One process on the GPU: sky and observation both run there (~0.4 s an epoch).
        import pipeline.sim.sky as sk
        sk.DEVICE = "cuda"
        if a.no_prefetch:
            for job in jobs:
                print(build(*job, gpu=True, static=a.static), flush=True)
            return
        # Building a sky keeps the GPU busy and the CPU mostly waiting; rendering its epochs is mostly CPU.
        # So a second thread builds the next sky while this one renders and writes the current one.
        pre = ThreadPoolExecutor(1)
        fut = pre.submit(make_sky, *jobs[0][:3]) if jobs else None
        for i, job in enumerate(jobs):
            sky = fut.result()
            fut = pre.submit(make_sky, *jobs[i + 1][:3]) if i + 1 < len(jobs) else None
            print(build(*job, gpu=True, static=a.static, sky=sky), flush=True)
        pre.shutdown()
        return
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(_run, jobs):
            print(msg, flush=True)


def _gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _run(job):
    return build(*job)


if __name__ == "__main__":
    main()
