"""Random pulsar wind nebulae from the hybrid system (GOALS.md): one random draw = one history.

Each history: a random wind (power, magnetisation, stripe width, spin axis) in a random messy world (clumpy,
lopsided ejecta, reverse-shock push, clouds, pulsar motion), evolved by the backbone; then rendered with random
view, distance, absorption and gas temperature. Outputs in data/hybrid/gen-<seed>/:
    cube_###.npy, meta.json      backbone history (reusable for any view)
    card.json                    every random choice
    hero.png                     deep truth image and a long simulated Chandra exposure, side by side
    timelapse.mp4 / .gif         truth (left) and Chandra epochs (right) across the history

Usage: python -m pipeline.sim.hybrid.generate 1 2 3 [--n 224] [--render-only]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from pipeline.ml.epochs import EDGES
from pipeline.sim.hybrid import backbone as bb

MIXES = ("si", "fe", "o", "ism")


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


PRESETS = ("young", "physical", "crab")


def draw(seed: int, physics: int = 2, preset: str | None = None) -> dict:
    """All random choices of one history. Ranges are guesses chosen to span Crab-, Vela- and B1509-like looks.
    physics=2 (2026-12-09): relativistic MHD and the particle law (strong-jump selection, re-acceleration). Its
    extra choices come from a second random stream, so the world and view of a seed match physics=1."""
    rng = np.random.default_rng(seed)
    U = rng.uniform
    axis = _unit(rng)
    tilt = float(np.degrees(np.arccos(abs(axis[2]))))
    tilt_az = float(np.degrees(np.arctan2(axis[1], axis[0])))
    R_n = U(0.32, 0.5)
    rs_dir = _unit(rng)
    world = dict(seed=int(seed), neb_off=(rng.normal(0, 0.06, 3)).tolist(), clump_ln=U(0.3, 1.1),
                 clump_slope=U(3.0, 4.0), clump_kmin=U(2.0, 4.0), rs_dir=rs_dir.tolist(), grad=U(0.0, 1.2),
                 p_asym=U(0.1, 0.6) if rng.random() < 0.7 else 0.0,
                 kick=(_unit(rng) * U(0.01, 0.05)).tolist() if rng.random() < 0.4 else [0.0, 0.0, 0.0], clouds=[])
    for _ in range(rng.poisson(1.2)):
        world["clouds"].append([(_unit(rng) * U(R_n + 0.12, 0.85)).tolist(), U(0.05, 0.12), U(3, 15)])
    if rng.random() < 0.35:  # a cloud in a jet's path (B1509-like splash)
        sgn = 1 if rng.random() < 0.5 else -1
        world["clouds"].append([(sgn * np.array([np.sin(np.radians(tilt)) * np.cos(np.radians(tilt_az)),
                                                 np.sin(np.radians(tilt)) * np.sin(np.radians(tilt_az)),
                                                 np.cos(np.radians(tilt))]) * U(R_n + 0.1, 0.8)).tolist(),
                                U(0.06, 0.12), U(5, 20)])
    flow = dict(R_n=R_n, R_ts=U(0.13, 0.2), sigma=float(np.exp(U(np.log(0.01), np.log(0.2)))), b_lat=U(0.01, 0.1),
                stripe=U(0.08, 0.3), chi=float(np.exp(U(np.log(30), np.log(300)))), beta_n=U(5, 40),
                tilt_deg=tilt, tilt_az_deg=tilt_az, world=world)
    mixes = rng.choice(MIXES, 2, replace=False).tolist()
    view = dict(inc_deg=U(20, 90), pa_deg=U(0, 360), nh=U(0.2, 1.5), ts_px=U(14, 30), gamma0=U(1.4, 1.9),
                k_cool=float(np.exp(U(np.log(0.1), np.log(1.5)))), th_share=U(0.1, 0.45),
                kt0=float(np.exp(U(np.log(0.3), np.log(1.5)))), mixes=mixes, comp_seed=int(seed) + 1,
                psr_share=U(0.02, 0.1), rate_total=float(np.exp(U(np.log(5), np.log(80)))))
    card = dict(seed=int(seed), flow=flow, view=view)
    if physics >= 2:
        r2 = np.random.default_rng(int(seed) + 100003)
        # sigma at the shock 0.1-3 (log): the bead scan found rippled shocks and knots from about 1 up.
        flow.update(rel=1, diss=2, gamma_w=float(r2.uniform(4, 10)),
                    sigma=float(np.exp(r2.uniform(np.log(0.1), np.log(3.0)))))
        card["diss_par"] = [1.0, 0.5, 1000.0, 10.0, float(r2.uniform(0.0, 0.1))]
    if preset == "crab":  # crab_card's flow and view (paper values), published size ratio, this seed's world
        c = crab_card()
        c["seed"] = card["seed"]
        c["flow"]["world"]["seed"] = int(seed)
        c["flow"]["R_n"] = 0.7
        c["flow"]["R_ts"] = 0.7 / 13.0
        c["view"]["comp_seed"] = int(seed) + 1
        c["preset"] = preset
        return c
    if preset == "young":
        _young(card, np.random.default_rng(int(seed) + 7_000_003), physics)
    elif preset == "physical":
        _physical(card, np.random.default_rng(int(seed) + 7_100_003))
    elif preset is not None:
        raise ValueError(f"preset must be one of {PRESETS}, not {preset!r}")
    card["preset"] = preset
    return card


def _physical(card, rng):
    """Published size ratio (2026-12-10, for the nested fastgen tier "mid"): the nebula is 9-14 shock radii across
    in radius (10-14 drawn), as in the Crab (Porth et al. 2013: R_ts / R_pwn ~ 0.08; pipeline/sim/evolve.py gives 0.073 at the
    Crab's age). The default draw's 2-3.5 is a crushed, old nebula. The bubble is made bigger (0.55-0.8 of the box)
    and the shock small; clouds inside the new bubble are dropped. Everything else keeps the default draw."""
    f, w = card["flow"], card["flow"]["world"]
    f["R_n"] = float(rng.uniform(0.55, 0.8))
    f["R_ts"] = float(f["R_n"] / rng.uniform(10.0, 14.0))  # 0.039-0.08: inside the mid tier's finest level (0.125)
    w["clouds"] = [c for c in w["clouds"] if np.linalg.norm(c[0]) - c[1] > f["R_n"] + 0.03]


def _young(card: dict, rng, physics: int) -> None:
    """Young, Crab-like (2026-12-10): a clean torus and jets in a roomy, calm nebula. The default draw spans messy,
    crushed and middle-aged looks: a bubble only 2-3.5 shock radii across (backflow churns all of it), clumpy and
    cloudy lopsided surroundings, and 10-45% thermal haze. Here: bubble 5-7 shock radii across (as much as one
    grid holds with the shock still ~12 cells at the std tier; the real Crab is ~15-20, which needs nesting),
    near-uniform surroundings, no clouds, no push, no kick, little thermal light, low shock sigma and strong
    synchrotron cooling. Own random stream: the seed's other choices stay.
    Tested on seed 3000 (std, 2026-12-10, data/hybrid/cloudtest*.png): thermal haze off or calm surroundings alone
    barely changed the cloudy look. Shock sigma decides it: 0.88 gave a turbulent, wispy nebula, 0.1 an ordered
    inclined torus around a compact core. Cooling 4 (was 0.19) pulled the X-rays in to the shock region.
    EXPERIMENTAL, two known artefacts (4 seeds x 2 views): the bubble edge glows as bright shells or lobes (worst on
    seed 3002; cooling 10 and sigma 0.3 did not remove it; cause not yet found), and at the std tier the shock
    region renders blocky (about 12 cells across). Use --tier hq: the core becomes a ring."""
    U = rng.uniform
    f, w, v = card["flow"], card["flow"]["world"], card["view"]
    f["R_ts"] = U(0.11, 0.14)
    f["R_n"] = f["R_ts"] * U(5.0, 6.5)
    w.update(clump_ln=U(0.05, 0.2), grad=U(0.0, 0.1), p_asym=0.0, kick=[0.0, 0.0, 0.0], clouds=[],
             neb_off=(rng.normal(0, 0.02, 3)).tolist())
    if physics >= 2:
        f["sigma"] = float(np.exp(U(np.log(0.05), np.log(0.2))))
    v.update(th_share=U(0.0, 0.05), psr_share=U(0.03, 0.1), k_cool=float(np.exp(U(np.log(1.5), np.log(4.0)))))


def _bands3(r):
    mid = np.sqrt(EDGES[:-1] * EDGES[1:])
    return [r[(mid >= a) & (mid < b)].sum(0) for a, b in ((300, 1200), (1200, 2000), (2000, 8000))]


def _tone(r, ref=None, soft=0.02):
    """Chandra RGB (red 0.5-1.2, green 1.2-2, blue 2-7 keV), asinh stretch with one white point per channel."""
    c = _bands3(r)
    if ref is None:
        tot = sum(c)
        top = np.percentile(tot, 99.8) + 1e-12
        ref = [top * x.sum() / (tot.sum() + 1e-12) * 3 + 1e-12 for x in c]
    q = [np.clip(np.arcsinh(x / (soft * f)) / np.arcsinh(1 / soft), 0, 1) ** 0.9 for x, f in zip(c, ref)]
    return (np.stack(q, -1)[::-1] * 255).astype(np.uint8), ref


def _crop(a, h, out=512):
    n = a.shape[-1]
    a = a[..., n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h]
    if a.shape[-1] != out:  # resample the crop to the panel size
        t = torch.nn.functional.interpolate(torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)[None],
                                            size=(out, out), mode="bilinear", align_corners=False)[0]
        a = t.numpy()
    return a


def render(card: dict, name: str, frames: int = 120, size: int = 512, cubes=None):
    from pipeline.sim.hybrid.render import HybridSky
    from pipeline.sim.observe import observe_torch, schedule
    from pipeline.sim.sky import FieldSources, _WithField
    v = card["view"]
    sky0 = HybridSky(name, n=size, cubes=cubes, **v)
    sky = _WithField(sky0, FieldSources(np.random.default_rng(card["seed"] + 7), size, sky0.nh, sky0.rate_total))
    yr = 1 / sky0.yr_code
    y0 = sky0.year0
    y1 = y0 + (sky0.times[-1] - sky0.times[0]) * yr
    h = int(min(size // 2, 1.02 * sky0.ppc))  # frame the gas, not the empty sky around the box
    out = bb.OUT / name
    rng = np.random.default_rng(card["seed"])
    ep0 = dict(schedule(np.random.default_rng(card["seed"]), "vela")[0], frametime=3.2)

    def obs(rate, year, live):
        ep = dict(ep0, year=float(np.clip(year, 2000, 2025)), livetime=live)
        c = observe_torch(rng, rate, ep, nh=sky0.nh)[0]
        c = c.cpu().numpy() if torch.is_tensor(c) else c
        return c.astype(np.float32)

    # Hero: deep truth and one long exposure (300 ks), same date.
    ym = 0.5 * (y0 + y1)
    r = sky.rate(ym)
    t_img, ref = _tone(_crop(r, h))
    c = obs(r, ym, 3e5)
    from scipy.ndimage import gaussian_filter
    c_img, _ = _tone(np.stack([gaussian_filter(b, 0.8) for b in _crop(c, h)]))
    hero = Image.new("RGB", (2 * size, size + 22))
    hero.paste(Image.fromarray(t_img), (0, 22))
    hero.paste(Image.fromarray(c_img), (size, 22))
    f, w = card["flow"], card["flow"]["world"]
    ImageDraw.Draw(hero).text((6, 4), f"{name}   truth (left), Chandra 300 ks (right)   sigma {f['sigma']:.3f}  "
                              f"clumps {w['clump_ln']:.2f}  push {w['p_asym']:.2f}  clouds {len(w['clouds'])}  "
                              f"kick {np.linalg.norm(w['kick']):.3f}  kT {v['kt0']:.2f} keV  {'+'.join(v['mixes'])}",
                              fill=(255, 255, 255))
    hero.save(out / "hero.png")
    # Time-lapse: truth and 40 ks epochs (ACIS frame time 3.2 s).
    tmp = out / "_frames"
    tmp.mkdir(exist_ok=True)
    gif = []
    oref = None
    for i, y in enumerate(np.linspace(y0, y1, frames)):
        r = sky.rate(float(y))
        a, _ = _tone(_crop(r, h), ref)
        c = obs(r, y, 4e4)
        b, oref = _tone(np.stack([gaussian_filter(x, 1.0) for x in _crop(c, h)]), oref)  # one stretch: no flicker
        im = Image.new("RGB", (2 * size, size))
        im.paste(Image.fromarray(a), (0, 0))
        im.paste(Image.fromarray(b), (size, 0))
        ImageDraw.Draw(im).text((6, 4), f"{name}  year {y - y0:5.1f}", fill=(255, 255, 255))
        im.save(tmp / f"f{i:04d}.png")
        if i % 2 == 0:
            gif.append(im.resize((size, size // 2)))
    gif[0].save(out / "timelapse.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
    ff = shutil.which("ffmpeg")
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "f%04d.png"), "-pix_fmt",
                        "yuv420p", "-vcodec", "libx264", "-crf", "18", str(out / "timelapse.mp4")], check=False)
    shutil.rmtree(tmp, ignore_errors=True)
    return out / "hero.png"


class Live:
    """Renders time-lapse frames straight from the solver state during the run (no cubes needed), so motion is
    smooth at the frame spacing (default 240 frames over the history, ~1.5 months apart), not a cross-fade."""

    def __init__(self, card, name, frames, size=512):
        self.card, self.name, self.frames, self.size = card, name, frames, size
        self.sky0 = None
        self.i = 0
        self.ref = self.oref = None
        self.out = bb.OUT / name
        self.tmp = self.out / "_frames"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.gif, self.mid = [], None

    def _setup(self, info):
        from pipeline.sim.hybrid.render import HybridSky
        from pipeline.sim.observe import schedule
        from pipeline.sim.sky import FieldSources
        v = self.card["view"]
        self.sky0 = HybridSky(self.name, n=self.size, meta=dict(info, times=[0.0]), **v)
        self.field = FieldSources(np.random.default_rng(self.card["seed"] + 7), self.size, self.sky0.nh,
                                  self.sky0.rate_total)
        self.yr = 1 / self.sky0.yr_code
        self.h = int(min(self.size // 2, 1.02 * self.sky0.ppc))
        self.rng = np.random.default_rng(self.card["seed"])
        self.ep0 = dict(schedule(np.random.default_rng(self.card["seed"]), "vela")[0], frametime=3.2)

    def obs(self, rate, year, live):
        from pipeline.sim.observe import observe_torch
        ep = dict(self.ep0, year=float(np.clip(year, 2000, 2025)), livetime=live)
        c = observe_torch(self.rng, rate, ep, nh=self.sky0.nh)[0]
        return (c.cpu().numpy() if torch.is_tensor(c) else c).astype(np.float32)

    def __call__(self, sim, t, info):
        from scipy.ndimage import gaussian_filter
        if self.sky0 is None:
            self._setup(info)
        y = self.sky0.year0 + t * self.yr
        lv = sim._levels() if hasattr(sim, "_levels") else None  # nested fine levels, if the run has them
        r = self.field.add_to(self.sky0.rate_state(bb.state(sim), [(bb.state(f), h) for f, h in lv] if lv else None), y)
        if self.i == self.frames // 2:
            self.mid = (r, y)
            if lv:  # nested run: also a 4x zoom on the inner nebula, where the fine levels resolve the shock
                from pipeline.sim.hybrid.render import HybridSky
                vz = dict(self.card["view"], zoom=4.0, los=320)
                skz = HybridSky(self.name, n=self.size, meta=dict(info, times=[0.0]), **vz)
                self.midz = (skz.rate_state(bb.state(sim), [(bb.state(f), h) for f, h in lv]), y)
        a, self.ref = _tone(_crop(r, self.h), self.ref)
        c = self.obs(r, y, 4e4)
        b, self.oref = _tone(np.stack([gaussian_filter(x, 1.0) for x in _crop(c, self.h)]), self.oref)
        im = Image.new("RGB", (2 * self.size, self.size))
        im.paste(Image.fromarray(a), (0, 0))
        im.paste(Image.fromarray(b), (self.size, 0))
        ImageDraw.Draw(im).text((6, 4), f"{self.name}  year {y - self.sky0.year0:5.1f}   truth | Chandra 40 ks",
                                fill=(255, 255, 255))
        im.save(self.tmp / f"f{self.i:04d}.png")
        if self.i % 3 == 0:
            self.gif.append(im.resize((self.size, self.size // 2)))
        self.i += 1

    def finish(self):
        from scipy.ndimage import gaussian_filter
        r, y = self.mid
        t_img, _ = _tone(_crop(r, self.h, out=self.size))
        c = self.obs(r, y, 3e5)
        c_img, _ = _tone(np.stack([gaussian_filter(b, 0.8) for b in _crop(c, self.h, out=self.size)]))
        S = self.size
        hero = Image.new("RGB", (2 * S, S + 22))
        hero.paste(Image.fromarray(t_img), (0, 22))
        hero.paste(Image.fromarray(c_img), (S, 22))
        f, w, v = self.card["flow"], self.card["flow"]["world"], self.card["view"]
        ImageDraw.Draw(hero).text((6, 4), f"{self.name}   truth (left), Chandra 300 ks (right)   sigma {f['sigma']:.3f}  "
                                  f"clumps {w['clump_ln']:.2f}  push {w['p_asym']:.2f}  clouds {len(w['clouds'])}  "
                                  f"kick {np.linalg.norm(w['kick']):.3f}  kT {v['kt0']:.2f} keV  {'+'.join(v['mixes'])}",
                                  fill=(255, 255, 255))
        hero.save(self.out / "hero.png")
        if getattr(self, "midz", None) is not None:
            rz, yz = self.midz
            tz, _ = _tone(rz.cpu().numpy() if torch.is_tensor(rz) else rz)
            cz = self.obs(rz, yz, 3e5)
            oz, _ = _tone(np.stack([gaussian_filter(b, 0.8) for b in (cz.cpu().numpy() if torch.is_tensor(cz) else cz)]))
            hz = Image.new("RGB", (2 * S, S + 22))
            hz.paste(Image.fromarray(tz), (0, 22))
            hz.paste(Image.fromarray(oz), (S, 22))
            ImageDraw.Draw(hz).text((6, 4), f"{self.name}   inner nebula, 4x zoom (nested grid)   truth | Chandra 300 ks"
                                    f" (at 4x the real pixel scale)", fill=(255, 255, 255))
            hz.save(self.out / "hero_zoom.png")
        self.gif[0].save(self.out / "timelapse.gif", save_all=True, append_images=self.gif[1:], duration=80, loop=0)
        ff = shutil.which("ffmpeg")
        if ff:
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "24", "-i", str(self.tmp / "f%04d.png"),
                            "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "18", str(self.out / "timelapse.mp4")],
                           check=False)
        shutil.rmtree(self.tmp, ignore_errors=True)
        return self.out / "hero.png"


def crab_card():
    """Crab-like nebula (2026-12-09): relativistic MHD, particle-efficiency law on. Spin axis off the grid axes
    (50 deg, az 30: least grid locking measured). View: torus axis 63 deg from the line of sight, position angle
    126 deg, N_H 0.3e22 (Crab values, paper: Ng & Romani 2004; Weisskopf et al. 2000). Brightness capped at the
    generator's top rate. The sigma scale 0.3 of the efficiency law is the value that lit the inner arc in tests.
    sigma 1 (wind magnetisation at the shock, as in Porth et al. 2014): the bead scan of 2026-12-09 found the shock
    ripples and forms fast knots only at sigma ~ 1; at 0.05 it stays round."""
    flow = dict(R_n=0.5, R_ts=0.15, sigma=1.0, b_lat=0.03, stripe=0.15, chi=100.0, beta_n=20.0, tilt_deg=50.0,
                tilt_az_deg=30.0, diss=2, rel=1, gamma_w=5.0,
                world=dict(seed=1054, neb_off=[0.03, -0.02, 0.02], clump_ln=0.3, clump_slope=11 / 3, clump_kmin=2.0,
                           rs_dir=[1.0, 0.0, 0.0], grad=0.1, p_asym=0.0, kick=[0.0, 0.0, 0.0], clouds=[]))
    view = dict(inc_deg=63.0, pa_deg=126.0, nh=0.3, ts_px=26.0, gamma0=1.6, k_cool=0.3, th_share=0.05, kt0=0.5,
                mixes=["o", "fe"], comp_seed=1054, psr_share=0.05, rate_total=80.0)
    return dict(seed=1054, flow=flow, view=view, diss_par=[1.0, 0.5, 1000.0, 10.0, 0.05])


DEFAULT_NEST, DEFAULT_NEST_N = [0.5, 0.25, 0.19642857], [224, 224, 352]  # 8x around the shock


def history(seed: int, n: int = 224, render_only: bool = False, dt_rec: float = 0.5, frames: int = 240,
            card=None, name=None, nest=None, nest_rinj=None, physics=2, two_way=False, nest_n=None, pert=None,
            spin_n=None, t_spin=12.0, t_rec=10.0, size=512, store="q8"):
    card = card or draw(seed, physics)
    name = name or f"gen-{seed:04d}"
    if card.get("diss_par"):
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(card["diss_par"])
    t0 = time.time()
    if render_only:
        with torch.no_grad():
            p = render(card, name)
    else:
        live = Live(card, name, frames, size=size) if frames > 0 else None
        bb.run(name, n=n, t_spin=t_spin, t_rec=t_rec, dt_rec=dt_rec, log_every=10 ** 9, ptot=1, breg=1,
               r_inj_cells=n / 24, keep_every=2, store=store, checkpoint=spin_n is None,
               frame_dt=t_rec / (frames - 1) * 0.9999 if live else None, on_frame=live,
               nest=nest, nest_rinj=nest_rinj, two_way=two_way, nest_n=nest_n, pert=pert, spin_n=spin_n,
               **card["flow"])
        (bb.OUT / name / "card.json").write_text(json.dumps(card, indent=1))
        with torch.no_grad():
            p = live.finish() if live else bb.OUT / name
    (bb.OUT / name / "card.json").write_text(json.dumps(card, indent=1))
    print(f"{name}: {time.time() - t0:.0f} s in all -> {p}", flush=True)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*")
    ap.add_argument("--n", type=int, default=224)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--crab", default=None, help="name: run the Crab-like card (crab_card) under this name")
    ap.add_argument("--diss-par", type=float, nargs="+", default=None, help="override the card's particle law")
    ap.add_argument("--flow", nargs="*", default=[], help="override flow keys, k=v")
    ap.add_argument("--nest", type=float, nargs="*", default=None, help="nested levels during recording, e.g. 0.5 0.25")
    ap.add_argument("--nest-rinj", type=float, default=None)
    ap.add_argument("--two-way", action="store_true", help="feed the nested levels back to their parents")
    ap.add_argument("--nest-n", type=int, nargs="*", default=None, help="cells per side of each nested level")
    ap.add_argument("--pert", type=float, nargs=3, default=None, metavar=("AMP", "KMAX", "TCORR"), help="perturbed wind")
    ap.add_argument("--coarse-only", action="store_true", help="--crab: no nested levels (default: the 8x set)")
    ap.add_argument("--physics", type=int, default=2, help="1: Newtonian, no particle law (the first batch)")
    a = ap.parse_args()
    if a.crab:
        c = crab_card()
        if a.diss_par:
            c["diss_par"] = list(a.diss_par)
        from pipeline.sim.hybrid.quick import _set
        _set(c["flow"], a.flow)
        # Crab default (2026-12-09): 8x nesting around the shock (0.5, 0.25 at 224^3, 352^3 at 0.1964), two-way,
        # wind sphere 0.05 on the finest level, 5% perturbed wind. The setup of the bead tests (GOALS.md).
        if a.nest is None and not a.coarse_only:
            a.nest, a.nest_n, a.nest_rinj, a.two_way = DEFAULT_NEST, DEFAULT_NEST_N, 0.05, True
            a.pert = a.pert or [0.05, 6.0, 0.3]
        history(0, a.n, a.render_only, frames=a.frames, card=c, name=a.crab, nest=a.nest, nest_rinj=a.nest_rinj,
                two_way=a.two_way, nest_n=a.nest_n, pert=a.pert)
    for s in a.seeds:
        history(s, a.n, a.render_only, frames=a.frames, nest=a.nest, nest_rinj=a.nest_rinj, physics=a.physics,
                two_way=a.two_way, nest_n=a.nest_n, pert=a.pert)
