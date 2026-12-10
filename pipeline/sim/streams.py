"""Matched observation streams from simulated truth: X-Y pairs for machine learning.

Two steps:
  1. fastgen renders simulations and saves each frame's truth: frames*.npz "rate" [T, 8, S, S], photons / s / px
     in 8 bands, before any instrument effect.
  2. This module observes that truth several ways at once and writes the streams side by side ("a bucket"). Every
     stream sees the same sky at the same epochs, so any two streams are an X-Y pair.

A bucket config is JSON (see pipeline/sim/buckets/*.json):

    {"name": "short_vs_deep",
     "streams": {
       "x":     {"kind": "chandra", "setup": "real", "livetime_scale": 0.1},
       "y":     {"kind": "chandra", "same_setup_as": "x", "livetime": 300000, "bkg": false},
       "truth": {"kind": "truth"}}}

Stream options
  kind            "chandra" (observe.observe_torch) or "truth" (the rate itself, float16)
  setup           "real"   a real observation set-up per frame (observe.RealObserver: one real programme's chips,
                           subarrays, frame times, livetimes, off-axis angles, background)
                  "fixed"  one real set-up per view, kept for every frame (roll drifts with the season)
                  "onaxis" full ACIS-S3, target on-axis, random roll
  same_setup_as   another chandra stream's name: reuse its set-up frame by frame (same pointing, chips, roll,
                  background scale), then apply this stream's own overrides. The overrides apply to the shared
                  set-up, not to the source stream's result: x with livetime_scale 0.1 and y with none gives y 10x
                  x's exposure. Streams are rendered in the order listed, so name the source stream first.
  livetime        seconds, overrides the set-up's; livetime_scale multiplies it
  offaxis_min, offaxis_max
                  arcmin: real set-ups with the target outside this range are redrawn
  psf, gain, resid, bkg, streak, pileup, poisson
                  instrument effects, each true by default (observe_torch). poisson false gives expected counts.
  bkg_scale       multiplies the background
  blur_arcsec     truth only: a Gaussian blur (for example a resolution target)

Output, data/buckets/<name>/:
  config.json     the config as used
  index.json      one entry per (history, view): file, frames, years, source
  <hist>_v<k>.npz year (T,); per stream s:
                    chandra: s_counts (T, 8, S, S) uint16 (float32 if poisson is false), s_expo (T, S, S) uint16
                             exposure fraction x 65535 (0 = not observed: mask with it), s_livetime (T,) s,
                             s_offaxis (T,) arcmin of the target, s_frametime (T,) s
                    truth:   s_rate (T, 8, S, S) float16
  <hist>_v<k>.json each chandra stream's per-frame set-ups

export_field() writes one chandra stream of one history as a field in the real export format
(data/ml/sim-<bucket>-<hist>v<k>/, pipeline.ml.epochs), so the real-data training (v4train --sim include|only)
trains on it with its exposure masks unchanged.

Usage:
    python -m pipeline.sim.streams render pipeline/sim/buckets/short_vs_deep.json --src data/hybrid/fast/fast
    python -m pipeline.sim.streams export short_vs_deep x
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUCKETS = ROOT / "data" / "buckets"
EFFECTS = ("psf", "gain", "resid", "bkg", "streak", "pileup", "poisson")


def _seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


class _Setups:
    """Per-frame set-ups of one chandra stream for one (history, view)."""

    def __init__(self, cfg: dict, seed: int):
        from pipeline.sim.observe import RealObserver, real_setup
        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        mode = cfg.get("setup", "real")
        if mode not in ("real", "fixed", "onaxis"):
            raise ValueError(f"setup must be real, fixed or onaxis, not {mode!r}")
        self.mode = mode
        self.obs = RealObserver(self.rng) if mode == "real" else None
        self.fixed = self._draw(lambda: real_setup(self.rng)) if mode == "fixed" else None

    def _draw(self, f):
        lo, hi = self.cfg.get("offaxis_min", 0.0), self.cfg.get("offaxis_max", np.inf)
        from pipeline.sim.observe import ARCMIN_PX
        for _ in range(2000):
            ep = f()
            if lo <= np.hypot(*ep["tgt_px"]) / ARCMIN_PX <= hi:
                return ep
        raise RuntimeError(f"no set-up with the target {lo}-{hi} arcmin off-axis")

    def next(self, year: float) -> dict:
        if self.mode == "real":
            ep = self._draw(lambda: self.obs.next(year))
        elif self.mode == "fixed":
            ep = dict(self.fixed, roll_deg=(self.fixed["roll_deg"] + self.rng.normal(0, 3)) % 360)
        else:
            ep = dict(instrument="S", chips=[7], rows=(0, 1024), frametime=3.2, livetime=4e4,
                      roll_deg=float(self.rng.uniform(0, 360)), tgt_px=[0.0, 0.0], bkg_scale=1.0)
        return dict(ep, year=float(np.clip(year, 2000, 2025)))


def _apply(cfg: dict, ep: dict) -> dict:
    ep = dict(ep)
    if "livetime" in cfg:
        ep["livetime"] = float(cfg["livetime"])
    ep["livetime"] *= float(cfg.get("livetime_scale", 1.0))
    ep["bkg_scale"] = ep.get("bkg_scale", 1.0) * float(cfg.get("bkg_scale", 1.0))
    for k in EFFECTS:
        if k in cfg:
            ep[k] = bool(cfg[k])
    return ep


def render_one(cfg: dict, src: Path, out: Path, key: str) -> dict:
    """Observe one fastgen frames file with every stream of the bucket. Returns its index entry."""
    import torch
    from pipeline.sim.hybrid.render import write_q
    from pipeline.sim.observe import ARCMIN_PX, observe_torch
    z = np.load(src)
    rate, years = z["rate"], z["year"].astype(np.float32)
    hdir = src.parent
    view = 0 if src.stem == "frames" else int(src.stem.split("_v")[1])
    views = json.loads((hdir / "views.json").read_text()) if (hdir / "views.json").exists() else [{}]
    nh = float(views[min(view, len(views) - 1)].get("nh", 0.0))
    card = json.loads((hdir / "card.json").read_text()) if (hdir / "card.json").exists() else {}
    year0 = 2000.0 + float(np.random.default_rng(_seed(key, "year0")).uniform(0, 25 - min(float(years[-1]), 24)))
    arrays, setups = dict(year=years), {}
    streams = cfg["streams"]
    per_stream_eps = {}
    for s, sc in streams.items():
        kind = sc.get("kind", "chandra")
        if kind == "truth":
            r = rate.astype(np.float32)
            if sc.get("blur_arcsec"):
                from scipy.ndimage import gaussian_filter
                sg = float(sc["blur_arcsec"]) / 0.492
                r = gaussian_filter(r, (0, 0, sg, sg))
            arrays[f"{s}_rate"] = r.astype(np.float16)
            continue
        if kind != "chandra":
            raise ValueError(f"stream {s}: kind must be chandra or truth")
        src_s = sc.get("same_setup_as")
        if src_s is not None and src_s not in per_stream_eps:
            raise ValueError(f"stream {s}: same_setup_as {src_s!r} must be a chandra stream listed before it")
        su = None if src_s else _Setups(sc, _seed(key, s, "setup"))
        rng = np.random.default_rng(_seed(key, s, "photons"))
        C, E, L, O, FT, eps = [], [], [], [], [], []
        for t in range(len(years)):
            base = per_stream_eps[src_s][t] if src_s else su.next(year0 + float(years[t]))
            ep = _apply(sc, base)
            c, e = observe_torch(rng, rate[t].astype(np.float32), ep, nh=nh)[:2]
            C.append(c if ep.get("poisson", True) else c.astype(np.float32))
            E.append(np.round(np.clip(e / max(ep["livetime"], 1.0), 0, 1) * 65535).astype(np.uint16))
            L.append(ep["livetime"])
            O.append(float(np.hypot(*ep["tgt_px"]) / ARCMIN_PX))
            FT.append(ep["frametime"])
            eps.append(base)
        per_stream_eps[s] = eps
        arrays[f"{s}_counts"] = np.stack(C)
        arrays[f"{s}_expo"] = np.stack(E)
        arrays[f"{s}_livetime"] = np.array(L, np.float32)
        arrays[f"{s}_offaxis"] = np.array(O, np.float32)
        arrays[f"{s}_frametime"] = np.array(FT, np.float32)
        setups[s] = [{k: v for k, v in _apply(sc, e).items() if not isinstance(v, np.ndarray)} for e in eps]
    write_q(out / f"{key}.npz", arrays, {})
    (out / f"{key}.json").write_text(json.dumps(setups))
    torch.cuda.empty_cache()
    return dict(file=f"{key}.npz", frames=int(len(years)), year0=year0, years=[float(y) for y in years],
                source=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), nh=nh,
                seed=card.get("seed"))


def render(config: str | dict, src: str, limit: int | None = None, name: str | None = None) -> Path:
    cfg = json.loads(Path(config).read_text()) if not isinstance(config, dict) else config
    name = name or cfg["name"]
    out = BUCKETS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    files = sorted(glob.glob(os.path.join(src, "s*", "frames*.npz")))[:limit]
    if not files:
        raise SystemExit(f"no fastgen frames under {src}")
    idx_p = out / "index.json"
    index = {e["file"]: e for e in (json.loads(idx_p.read_text()) if idx_p.exists() else [])}
    for f in files:
        p = Path(f)
        key = f"{p.parent.name}_{'v0' if p.stem == 'frames' else p.stem.split('_')[1]}"
        if f"{key}.npz" in index and (out / f"{key}.npz").exists():
            continue
        index[f"{key}.npz"] = render_one(cfg, p, out, key)
        idx_p.write_text(json.dumps(list(index.values()), indent=1))
        print(f"{name}: {key} ({len(index)}/{len(files)})", flush=True)
    return out


def export_field(bucket: str, stream: str, key: str | None = None) -> list[Path]:
    """One chandra stream as fields in the real export format (pipeline.ml.epochs), named sim-<bucket>-<key>."""
    from pipeline.ml.epochs import EDGES, OUT, PIX
    bdir = BUCKETS / bucket
    index = json.loads((bdir / "index.json").read_text())
    outs = []
    for e in index:
        k = e["file"][:-4]
        if key and k != key:
            continue
        z = np.load(bdir / e["file"])
        if f"{stream}_counts" not in z.files:
            raise SystemExit(f"{bucket} has no chandra stream {stream!r}")
        setups = json.loads((bdir / f"{k}.json").read_text())[stream]
        C, X, L = z[f"{stream}_counts"], z[f"{stream}_expo"], z[f"{stream}_livetime"]
        n = C.shape[-1]
        d = OUT / f"sim-{bucket}-{k}"
        d.mkdir(parents=True, exist_ok=True)
        from pipeline.sim.observe import pointing
        eps = []
        for t in range(C.shape[0]):
            su = setups[t]
            # Off-axis and CCD maps from the set-up (deterministic geometry; bad columns aside).
            _, ccd, _, off, _ = pointing(np.random.default_rng(0), n, su["roll_deg"], su["instrument"], su["tgt_px"],
                                         su.get("chips"), su.get("rows"))
            expo = X[t].astype(np.float32) / 65535 * float(L[t])
            from scipy.ndimage import uniform_filter
            per_frame = uniform_filter(C[t].sum(0).astype(np.float32), 3) * 9 / max(float(L[t]) / su["frametime"], 1.0)
            name = f"epoch_{t:03d}.npz"
            np.savez_compressed(d / name, counts=np.clip(C[t], 0, 65535).astype(np.uint16), exposure=expo,
                                offaxis=off.astype(np.float16), ccd=ccd, per_frame=per_frame.astype(np.float16))
            yr = e["year0"] + float(z["year"][t])
            eps.append(dict(file=name, mjd=51544.0 + (yr - 2000.0) * 365.25, year=yr, livetime=float(L[t]),
                            photons=int(C[t].sum()), obsids=[], observations=[dict(
                                livetime=float(L[t]), frametime=float(su["frametime"]), ccds=su.get("chips", []),
                                aligned_by="sim")]))
        meta = dict(set_id=d.name, title=f"simulated {bucket} {stream} {k}", size=n, pixel_arcsec=PIX,
                    bands_ev=EDGES.tolist(), simulated=True, bucket=bucket, stream=stream, epochs=eps)
        (d / "index.json").write_text(json.dumps(meta, indent=1))
        mm = d / "mm"
        if mm.exists():  # stale unpacked copy
            import shutil
            shutil.rmtree(mm)
        outs.append(d)
    print(f"exported {len(outs)} fields of {bucket}/{stream} to {OUT}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="observe fastgen truth with a bucket config")
    r.add_argument("config")
    r.add_argument("--src", default=str(ROOT / "data" / "hybrid" / "fast" / "fast"),
                   help="fastgen output folder holding s*/frames*.npz")
    r.add_argument("--limit", type=int, help="first N frames files only")
    r.add_argument("--name", help="bucket name (default: the config's)")
    x = sub.add_parser("export", help="a chandra stream as real-format fields for v4train --sim")
    x.add_argument("bucket")
    x.add_argument("stream")
    x.add_argument("--key", help="one history/view only, e.g. s03000_v0")
    a = ap.parse_args()
    if a.cmd == "render":
        render(a.config, a.src, a.limit, a.name)
    else:
        export_field(a.bucket, a.stream, a.key)


if __name__ == "__main__":
    main()
