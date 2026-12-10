"""A simulated nebula observed on a real target's Chandra schedule, as a time-lapse video.

Every real observation of the target (a set in data/sets, built by the web app) is replayed on the simulation:
its date, livetime, frame time, chips switched on, subarray rows, roll and where the target sat relative to the
aimpoint (from real_setups.csv, so strips, chip gaps and far off-axis blur land where they really did). The
simulation's truth (fastgen frames.npz "rate") is interpolated in time to each date, scaled to the real target's
count rate if asked, and observed with observe.observe_torch: blur, background, readout streak, pile-up, response
fading and photon noise. The frames play back to back, one per observation, optionally beside the real ones.

Usage:
    python -m pipeline.sim.replay data/hybrid/replay/std/s03000 crab-pulsar-20261206-024641 [--view 0]
        [--brightness match|native] [--compare] [--fps 4] [--out file.mp4]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from pipeline.sim.observe import ARCMIN_PX, observe_torch

ROOT = Path(__file__).resolve().parents[2]
SETS = ROOT / "data" / "sets"
NATIVE = 0.492


def _table():
    with open(Path(__file__).with_name("real_setups.csv")) as f:
        return {int(r["obsid"]): r for r in csv.DictReader(f)}


def real_schedule(set_id: str) -> tuple[dict, list[dict]]:
    """The set's observations as observe_torch epochs, in date order."""
    meta = json.loads((SETS / set_id / "frames.json").read_text())
    tab = _table()
    ra, dec = meta["ra"], meta["dec"]
    eps = []
    for fr in sorted(meta["frames"], key=lambda f: f["year"]):
        r = tab.get(int(fr["obsid"]))
        if r is None:
            continue
        roll = float(r["roll"])
        # Target offset from the pointing on the sky, native pixels, x to the west, y to the north; into the focal
        # plane with the roll, the same rotation observe.pointing applies to the image grid.
        vx = -(ra - float(r["ra_nom"])) * np.cos(np.radians(dec)) * 3600 / NATIVE
        vy = (dec - float(r["dec_nom"])) * 3600 / NATIVE
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        tgt = [c * vx - s * vy, s * vx + c * vy]
        rows = (int(r["firstrow"]) - 1, int(r["firstrow"]) - 1 + int(r["nrows"]))
        inst, on = r["inst"], [int(ch) for ch in r["chips"]]
        if rows[1] - rows[0] < 1024:
            # Subarray: the observer moved the detector (SIM offsets, not in the pointing) so the target sits in the
            # strip; real Crab strips start anywhere from row 11 to 535. The optics, so the off-axis angle and blur,
            # stay as pointed: shift the strip along the read-out direction to put the target in its middle half.
            from pipeline.sim.observe import layout
            ch = [(x0, y0) for _, x0, y0, _ in layout(inst, on) if x0 <= tgt[0] < x0 + 1024] or \
                 [(x0, y0) for _, x0, y0, _ in layout(inst, on)]
            x0, y0 = min(ch, key=lambda q: abs(q[1] + 512 - tgt[1]))
            cy, q = tgt[1] - y0, rows[1] - rows[0]
            d = float(np.clip(cy, rows[0] + 0.25 * q, rows[1] - 0.25 * q) - cy)
            rows = (rows[0] - d, rows[1] - d)
        eps.append(dict(obsid=int(fr["obsid"]), year=float(fr["year"]), livetime=float(fr["livetime"]),
                        frametime=float(r["frametime"]) or 3.2, instrument=inst,
                        chips=on,
                        rows=rows, roll_deg=roll,
                        tgt_px=tgt, offaxis=float(np.hypot(*tgt) / ARCMIN_PX), file=fr.get("file"),
                        exposure_file=fr.get("exposure_file"), coverage=fr.get("exposure_coverage", 1.0),
                        real_counts=float(sum(fr.get("counts", [0])))))
    return meta, eps


def _rate_at(rate, t_frames, t):
    """Truth at time t (years from the history's start), linear between saved frames."""
    i = int(np.clip(np.searchsorted(t_frames, t) - 1, 0, len(t_frames) - 2))
    f = float(np.clip((t - t_frames[i]) / max(t_frames[i + 1] - t_frames[i], 1e-9), 0, 1))
    return (1 - f) * rate[i].astype(np.float32) + f * rate[i + 1].astype(np.float32)


def _real_image(meta, ep, n):
    """Real counts (all bands) and exposure fraction on an n x n native-pixel grid centred on the target."""
    from scipy.ndimage import zoom
    d, m = SETS / meta["id"], meta["size"]
    c = np.fromfile(d / ep["file"], np.uint16).reshape(-1, m, m).sum(0).astype(np.float32)
    e = (np.fromfile(d / ep["exposure_file"], "<u2").reshape(m, m) / 65535.0 if ep.get("exposure_file")
         else np.ones((m, m))).astype(np.float32)
    k = meta["pixel_arcsec"] / NATIVE
    if abs(k - 1) > 1e-3:
        c, e = zoom(c, k, order=1) / k ** 2, zoom(e, k, order=1)
    c, e = np.flipud(c), np.flipud(e)  # sets: row 0 = south; display: row 0 = north
    out_c, out_e = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    M = c.shape[0]
    a0, b0 = max(0, (M - n) // 2), max(0, (n - M) // 2)
    w = min(M, n)
    out_c[b0:b0 + w, b0:b0 + w] = c[a0:a0 + w, a0:a0 + w]
    out_e[b0:b0 + w, b0:b0 + w] = e[a0:a0 + w, a0:a0 + w]
    return out_c, out_e


def replay(hist: str, set_id: str, view: int = 0, brightness: str = "match", compare: bool = True, fps: float = 4,
           out: str | None = None, seed: int = 0, size: int = 512) -> Path:
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter
    hdir = Path(hist)
    z = np.load(hdir / ("frames.npz" if view == 0 else f"frames_v{view}.npz"))
    rate, t_frames = z["rate"], z["year"].astype(np.float64)
    views = json.loads((hdir / "views.json").read_text()) if (hdir / "views.json").exists() else [{}]
    nh = float(views[min(view, len(views) - 1)].get("nh", 0.0))
    meta, eps = real_schedule(set_id)
    if not eps:
        raise SystemExit(f"no observations of {set_id} in real_setups.csv")
    y0 = eps[0]["year"]
    span = eps[-1]["year"] - y0
    if span > t_frames[-1] + 1e-6:
        print(f"note: the history covers {t_frames[-1]:.1f} yr, the schedule {span:.1f} yr: later dates hold the last "
              f"frame. Render the history with --years {int(np.ceil(span)) + 1}.", flush=True)
    n = rate.shape[-1]
    scale = 1.0
    if brightness == "match":  # real count rate of well-covered visits vs the simulation's total rate
        rr = [e["real_counts"] / e["livetime"] for e in eps if e["coverage"] > 0.9 and e["real_counts"] > 0]
        sr = float(np.median([float(rate[i].astype(np.float32).sum()) for i in range(len(rate))]))
        if rr and sr > 0:
            scale = float(np.median(rr)) / sr
    rng = np.random.default_rng(seed)
    sims, reals = [], []
    for ep in eps:
        r = _rate_at(rate, t_frames, ep["year"] - y0) * scale
        e2 = dict(ep, year=float(np.clip(ep["year"], 2000, 2025)))
        c, ex = observe_torch(rng, r, e2, nh=nh)[:2]
        sims.append((c.sum(0).astype(np.float32), ex / max(ep["livetime"], 1)))
        if compare:
            reals.append(_real_image(meta, ep, n))
    # One brightness scale for the whole video (rates in counts / s / px, smoothed a little), so short and long
    # exposures look as noisy as they are.
    def rates(pairs):
        return [gaussian_filter(c, 0.8) / max(L, 1) for (c, _), L in zip(pairs, [e["livetime"] for e in eps])]
    sim_r = rates(sims)
    real_r = rates(reals) if compare else []

    def limits(rs, ex):
        v = np.concatenate([r[x > 0.5].ravel() for r, (_, x) in zip(rs, ex)] or [np.ones(1)])
        v = v[v > 0]
        return (np.percentile(v, 5), np.percentile(v, 99.7)) if v.size else (1e-6, 1.0)

    lim_s = limits(sim_r, sims)
    lim_r = limits(real_r, reals) if compare else None
    # Inferno-like colour ramp (no plotting library needed).
    anchors = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21],
                        [250, 193, 39], [252, 255, 164]], np.float32)

    def tone(r, x, lim):
        lo, hi = np.log10(lim[0]), np.log10(lim[1])
        v = np.clip((np.log10(np.maximum(r, 1e-12)) - lo) / (hi - lo), 0, 1) * (len(anchors) - 1)
        i = np.minimum(v.astype(int), len(anchors) - 2)
        f = (v - i)[..., None]
        rgb = (anchors[i] * (1 - f) + anchors[i + 1] * f).astype(np.uint8)
        rgb[x <= 0.02] = (18, 22, 32)  # not observed: dark blue-grey, so it reads as "no data", not dark sky
        im = Image.fromarray(rgb).resize((size, size), Image.NEAREST if size % n == 0 else Image.BILINEAR)
        return im

    out = Path(out) if out else hdir / f"replay_{set_id.split('-2026')[0]}_v{view}.mp4"
    tmp = out.with_suffix("")
    tmp.mkdir(parents=True, exist_ok=True)
    W = size * (2 if compare else 1)
    target = meta.get("title", set_id)
    for k, ep in enumerate(eps):
        im = Image.new("RGB", (W, size + 44), (0, 0, 0))
        if compare:
            im.paste(tone(real_r[k], reals[k][1], lim_r), (0, 44))
            im.paste(tone(sim_r[k], sims[k][1], lim_s), (size, 44))
        else:
            im.paste(tone(sim_r[k], sims[k][1], lim_s), (0, 44))
        dr = ImageDraw.Draw(im)
        sub = "" if ep["rows"][1] - ep["rows"][0] >= 1024 else f"  subarray {round(ep['rows'][1] - ep['rows'][0])} rows"
        dr.text((8, 4), f"{ep['year']:.2f}   ObsID {ep['obsid']}   {ep['livetime'] / 1e3:.1f} ks   frame "
                        f"{ep['frametime']:.1f} s   ACIS-{ep['instrument']} chips {''.join(map(str, ep['chips']))}"
                        f"{sub}   off-axis {ep['offaxis']:.1f}'", fill=(255, 255, 255))
        if compare:
            dr.text((8, 24), f"real {target}", fill=(170, 200, 255))
            dr.text((size + 8, 24), f"simulated nebula on the same schedule ({hdir.name}, view {view})",
                    fill=(255, 200, 150))
        else:
            dr.text((8, 24), f"simulated nebula on the {target} schedule ({hdir.name}, view {view})",
                    fill=(255, 200, 150))
        im.save(tmp / f"f{k:04d}.png")
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit(f"ffmpeg not found; frames are in {tmp}")
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "18",
                    str(out)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{out}: {len(eps)} observations {eps[0]['year']:.1f}-{eps[-1]['year']:.1f}, brightness x{scale:.3g}",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("history", help="a fastgen history folder (holds frames.npz)")
    ap.add_argument("set_id", help="a real set in data/sets, e.g. crab-pulsar-20261206-024641")
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--brightness", choices=("match", "native"), default="match",
                    help="match: scale the simulation to the real target's count rate (so noise and pile-up match)")
    ap.add_argument("--no-compare", action="store_true", help="simulation only, no real frames beside it")
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    replay(a.history, a.set_id, a.view, a.brightness, not a.no_compare, a.fps, a.out, a.seed, a.size)


if __name__ == "__main__":
    main()
