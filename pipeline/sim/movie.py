"""Fast time-lapse of a simulated sky: frames rendered in parallel, written as GIF (and MP4 if ffmpeg is found).

Uses the GPU when torch sees one (about 10 frames a second at 512 px), else CPU processes.

Usage:
  python -m pipeline.sim.movie vela 2 --from 2010 --to 2012 --frames 96
  python -m pipeline.sim.movie --set sim-b1509-0001 --frames 60 --size 384
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from pipeline.ml.epochs import OUT
from pipeline.sim.preview import GROUPS
from pipeline.sim.sky import make_sky

_SKY = None


def _init(kind, seed, n):
    global _SKY
    _SKY = make_sky(kind, seed, n)


def _frame(year):
    r = _SKY.rate(float(year))
    return np.stack([r[list(g)].sum(0) for g in GROUPS]).astype(np.float16)  # 3 colour groups, 1.5 MB not 8 MB


def _gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def movie(kind: str, seed: int, y0: float, y1: float, frames: int, n: int = 512, px: int = 480,
          workers: int = 16, fps: int = 12, out: str | None = None) -> str:
    t0 = time.time()
    years = np.linspace(y0, y1, frames)
    if _gpu():
        # One process on the GPU: ~0.05-0.1 s a frame, no start-up cost per worker.
        import pipeline.sim.sky as sk
        sk.DEVICE = "cuda"
        _init(kind, seed, n)
        imgs = [_frame(y) for y in years]
    else:
        # CPU: separate processes. Keep workers to ~8 on Windows: each spends ~2 s importing scipy.
        with ProcessPoolExecutor(min(workers, 8), initializer=_init, initargs=(kind, seed, n)) as ex:
            imgs = list(ex.map(_frame, years, chunksize=max(1, frames // (4 * workers))))
    t1 = time.time()
    sc = float(np.percentile(np.stack([im.astype(np.float32).sum(0) for im in imgs]), 99.7)) / 50  # one stretch for all
    fr = []
    for y, im in zip(years, imgs):
        x = np.arcsinh(np.moveaxis(im.astype(np.float32), 0, -1) / sc) / np.arcsinh(50)
        a = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)[::-1]).resize((px, px), Image.BILINEAR)
        ImageDraw.Draw(a).text((6, 6), f"sim {kind} #{seed}  {y:.2f}", fill=(255, 255, 0))
        fr.append(a)
    out = out or str(OUT / f"sim-{kind}-{seed:04d}.gif")
    fr[0].save(out, save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0)
    ff = shutil.which("ffmpeg")
    if ff:
        mp4 = out.rsplit(".", 1)[0] + ".mp4"
        p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{px}x{px}",
                              "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", mp4], stdin=subprocess.PIPE)
        for a in fr:
            p.stdin.write(a.tobytes())
        p.stdin.close()
        p.wait()
    print(f"{out}: {frames} frames, render {t1 - t0:.1f}s, encode {time.time() - t1:.1f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", nargs="?")
    ap.add_argument("seed", nargs="?", type=int)
    ap.add_argument("--set", help="read kind, seed and size from a built set")
    ap.add_argument("--from", dest="y0", type=float, default=2010.0)
    ap.add_argument("--to", dest="y1", type=float, default=2012.0)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--px", type=int, default=480)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    kind, seed, n = a.kind, a.seed, a.size
    if a.set:
        meta = json.loads((OUT / a.set / "index.json").read_text())
        kind, seed, n = meta["sim"]["kind"], meta["sim"]["seed"], meta["size"]
    movie(kind, seed, a.y0, a.y1, a.frames, n, a.px, a.workers, a.fps)


if __name__ == "__main__":
    main()
