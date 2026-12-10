"""Zoom movie of one saved multi-level state (2026-12-09): the camera flies in from the whole remnant to the inner
ring, each frame from every level that is fine enough for its pixels (render.py, physical brightness if on).

Usage: python -m pipeline.sim.hybrid.zoom RUN/TAG --keep K [--frames 48] [--ext-min 0.3] [--size 384]
(RUN/TAG and K as for snr.py --resume; writes data/hybrid/snr/RUN/zoom-TAG.gif and zoom-TAG.png)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from pipeline.sim.hybrid import snr
from pipeline.sim.hybrid.generate import _crop, _tone
from pipeline.sim.hybrid.wide import _rstate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--ext-min", type=float, default=0.3)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--fixed", action="store_true", help="one brightness stretch for all frames (else per frame)")
    z = ap.parse_args()
    run, tag = z.src.split("/")
    a = argparse.Namespace(name=run + "-zoom", t0_yr=200.0, L0=3e39, tau0_yr=700.0, E_sn=1e51, M_ej=3.0, n_ism=1.0,
                           kick_kms=400.0, kick_dir=[0.5, 0.0, 0.866], clump_ln=0.3, core=4.0, size=z.size,
                           size_c=z.size, resume=z.src, keep=z.keep, phys=1)
    import json
    m = json.loads((snr.bb.OUT / "snr" / run / "meta.json").read_text())
    for k in ("L0", "tau0_yr", "E_sn", "M_ej", "n_ism", "kick_kms", "kick_dir", "clump_ln"):
        setattr(a, k, m["args"].get(k, getattr(a, k)))
    from pipeline.sim.hybrid.render import HybridSky
    with torch.no_grad():
        R = snr.Run(a)
        H = R.H
        sv = R.solvers()
        C = _rstate(R.sim)
        lv = [(_rstate(f), h / H) for f, h in sv[1:]]
        v = dict(R.card["view"])
        meta = dict(R.info, R_ts=R.info["R_ts"] / H, times=[0.0])
        exts = np.geomspace(H, z.ext_min, z.frames)
        frames, ref = [], None
        tw = time.time()
        for i, ext in enumerate(exts):
            v.update(ts_px=z.size / 2 * meta["R_ts"], zoom=H / ext, los=128)
            sky = HybridSky(a.name, n=z.size, meta=meta, **v)
            r = sky.rate_state(C, [(s, h) for s, h in lv if h * H >= 0.99 * ext / 4])
            im, ref1 = _tone(_crop(r, z.size // 2, z.size), ref if z.fixed else None)
            ref = ref or ref1
            img = Image.fromarray(im)
            ImageDraw.Draw(img).text((4, 4), f"{2 * 0.613 * ext:.3g} pc across  age {2 * R.sim.t:.0f} yr", fill=(255, 255, 0))
            frames.append(img)
            del sky, r
            torch.cuda.empty_cache()
            print(f"zoom frame {i} ext {ext:.3f} ({time.time() - tw:.0f} s)", flush=True)
        out = snr.bb.OUT / "snr" / run
        frames[0].save(out / f"zoom-{tag}.gif", save_all=True, append_images=frames[1:] + frames[::-1], duration=120, loop=0)
        pick = np.linspace(0, len(frames) - 1, 6).round().astype(int)
        sheet = Image.new("RGB", (z.size * 6, z.size))
        for j, k in enumerate(pick):
            sheet.paste(frames[k], (j * z.size, 0))
        sheet.save(out / f"zoom-{tag}.png")
        print(f"-> {out / f'zoom-{tag}.gif'}", flush=True)


if __name__ == "__main__":
    main()
