"""Bead lab: run a nested branch once, then look at the termination shock many ways (GOALS.md section 10).

    python -m pipeline.sim.hybrid.beads crab-rel-n224 --run 1 --nest 0.5 0.25 --kcool 0.3 1 3 --zoom 4

Writes data/hybrid/<name>/beads.png:
    row 1   truth images (Chandra RGB) for each cooling strength k_cool
    row 2   finest-level slices in the equatorial plane of the spin axis: log p, Lorentz factor, fresh radiating
            energy f p / (1 + k tau)^2 (where X-ray particles are young), and |B'| (comoving field)
Also prints a bead statistic: azimuthal contrast of the fresh-emission ring at the shock (rms / mean of the
ring brightness over 64 azimuth bins), so runs can be compared by number, not only by eye.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image, ImageDraw

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid.generate import Live, _crop, _tone, draw
from pipeline.sim.hybrid.nest import Nest
from pipeline.sim.hybrid.quick import _set


def _colour(a, lo, hi):
    x = np.clip((a - lo) / (hi - lo), 0, 1)
    return (np.stack([x ** 0.7, x ** 1.5, 0.3 + 0.7 * x ** 3], -1) * 255).astype(np.uint8)


def eq_slice(sim, half, axis, m=256, extent=None):
    """Fields on the equatorial plane of the spin axis through the pulsar, sampled from one level."""
    a = torch.tensor(axis, device=sim.U.device, dtype=torch.float32)
    e1 = torch.linalg.cross(a, torch.tensor([0.0, 0.0, 1.0], device=a.device))
    if e1.norm() < 1e-3:
        e1 = torch.tensor([1.0, 0.0, 0.0], device=a.device)
    e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(a, e1)
    ext = extent or half
    u = (torch.arange(m, device=a.device, dtype=torch.float32) + 0.5) / m * 2 * ext - ext
    U_, V_ = torch.meshgrid(u, u, indexing="ij")
    P = U_[..., None] * e1 + V_[..., None] * e2  # (m, m, 3) as x, y, z
    grid = (P / half)[None, None]  # grid_sample wants x, y, z order in the last dim
    S = bb.state(sim)
    return Fn.grid_sample(S[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0], ext


def ring_contrast(fresh, ext, R_ts, m):
    """rms/mean of fresh emission in 64 azimuth bins over an annulus 0.9-1.4 R_ts (the downstream ring)."""
    u = (torch.arange(m, device=fresh.device, dtype=torch.float32) + 0.5) / m * 2 * ext - ext
    U_, V_ = torch.meshgrid(u, u, indexing="ij")
    r, ph = torch.sqrt(U_ ** 2 + V_ ** 2), torch.atan2(V_, U_)
    sel = (r > 0.9 * R_ts) & (r < 1.4 * R_ts)
    b = ((ph[sel] + np.pi) / (2 * np.pi) * 64).long().clamp(0, 63)
    prof = torch.zeros(64, device=fresh.device).index_add_(0, b, fresh[sel])
    cnt = torch.zeros(64, device=fresh.device).index_add_(0, b, torch.ones_like(fresh[sel]))
    prof = prof / cnt.clamp(min=1)
    # contrast at small scales: remove the smooth (m <= 2) azimuthal modes first
    F = torch.fft.rfft(prof)
    F[:3] = 0
    small = torch.fft.irfft(F, n=64)
    return float(small.std() / prof.mean().clamp(min=1e-30)), prof.cpu().numpy()


def bead_count(prof, k=1.5):
    """Local maxima of the azimuthal ring profile above k x its median (periodic)."""
    p = np.asarray(prof)
    med = np.median(p)
    return int(((p > np.roll(p, 1)) & (p >= np.roll(p, -1)) & (p > k * med)).sum())


def ring_doppler(top, sim, info, nvec, g0, k, m=256):
    """Ring profile (64 azimuth bins) of fresh emission x Doppler boost D^(g0+1) in the equatorial plane, finest
    level. The Doppler factor uses the observer direction, so knots that move toward us stand out as on the sky."""
    fs, hf = (top.f, top.half) if top is not sim else (sim, 1.0)
    S, ext = eq_slice(fs, hf, info["axis"], m=m, extent=min(hf, 2.2 * info["R_ts"]))
    p, v, B, sw, tau = S[0], S[1:4], S[4:7], S[7], S[8]
    fr = S[10] if S.shape[0] > 10 else sw
    vv = v.norm(dim=0).clamp(min=1e-9)
    v = v * (vv.clamp(max=0.98) / vv)
    G = 1 / torch.sqrt(1 - (v ** 2).sum(0))
    D = 1 / (G * (1 - (v * nvec[:, None, None]).sum(0)))
    em = fr * p * (B ** 2).sum(0).sqrt() ** g0 / (1 + k * tau) ** 2 * D ** (g0 + 1)
    return ring_contrast(em, ext, info["R_ts"], m)


def watch(a, card, info, sim, top, d):
    """Long nested run with snapshots: kymograph of the ring (azimuth across, time down), frames, statistics."""
    from pipeline.sim.hybrid.render import HybridSky
    size = 256
    v = dict(card["view"], zoom=a.zoom, los=int(160 * a.zoom ** 0.5))
    sky = HybridSky(a.name, n=size, meta=dict(info, times=[0.0]), **v)
    nvec = sky._sample_grid()[1]
    g0, k = float(v["gamma0"]), float(a.kcool[len(a.kcool) // 2])
    t_end = sim.t + a.run
    rows, frames, stats, ref = [], [], [], None
    tw = time.time()
    while True:
        lv = [(bb.state(f), h) for f, h in top.levels()] if top is not sim else None
        r = sky.rate_state(bb.state(sim), lv)
        im, ref = _tone(_crop(r, size // 2, size), ref)  # one stretch for all frames: variability shows
        frames.append(Image.fromarray(im))
        live = d / f"live{('-' + a.tag) if a.tag else ''}"  # each frame on disk as it renders, to watch mid-run
        live.mkdir(exist_ok=True)
        frames[-1].save(live / f"frame_{len(frames) - 1:03d}.png")
        frames[-1].save(live / "latest.png")
        del r, lv
        torch.cuda.empty_cache()  # return render scratch so the solver keeps its memory
        con, prof = ring_doppler(top, sim, info, nvec, g0, k)
        rows.append(prof)
        stats.append((sim.t, con, bead_count(prof)))
        print(f"watch t {sim.t:.2f}  contrast {con:.3f}  beads {bead_count(prof)}  ({time.time() - tw:.0f} s)", flush=True)
        if sim.t >= t_end - 1e-9:
            break
        top.advance(min(sim.t + a.watch, t_end))
    K = np.array(rows)
    K = K / np.maximum(np.median(K, axis=1, keepdims=True), 1e-30)  # each time row relative to its median
    ky = _colour(np.log10(np.clip(K, 1e-2, None)), -0.5, 0.7)
    ky = np.repeat(np.repeat(ky, 4, 1), max(1, 256 // len(rows)), 0)
    tag = ("-" + a.tag) if a.tag else ""
    Image.fromarray(ky).save(d / f"kymo{tag}.png")
    frames[0].save(d / f"watch{tag}.gif", save_all=True, append_images=frames[1:], duration=150, loop=0)
    pick = np.linspace(0, len(frames) - 1, min(12, len(frames))).round().astype(int)
    sheet = Image.new("RGB", (size * 6, size * ((len(pick) + 5) // 6) + 18))
    for j, i in enumerate(pick):
        sheet.paste(frames[i], ((j % 6) * size, 18 + (j // 6) * size))
        ImageDraw.Draw(sheet).text(((j % 6) * size + 4, 20 + (j // 6) * size), f"t+{stats[i][0] - stats[0][0]:.2f}",
                                   fill=(255, 255, 0))
    cs = np.array([x[1] for x in stats])
    nb = np.array([x[2] for x in stats])
    ImageDraw.Draw(sheet).text((4, 2), f"{a.name} {a.tag} watch every {a.watch}: ring contrast mean {cs.mean():.3f} "
                               f"max {cs.max():.3f}; beads mean {nb.mean():.1f} max {nb.max()}", fill=(255, 255, 255))
    sheet.save(d / f"watch{tag}.png")
    np.save(d / f"kymo{tag}.npy", np.array(rows))
    print(f"watch done: contrast mean {cs.mean():.3f} max {cs.max():.3f}, beads mean {nb.mean():.1f} max {nb.max()}"
          f" -> {d / f'watch{tag}.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--run", type=float, default=1.0)
    ap.add_argument("--nest", type=float, nargs="*", default=None, help="default: the 8x set (generate.DEFAULT_NEST)")
    ap.add_argument("--nest-n", type=int, nargs="*", default=None, help="cells per side of each nested level")
    ap.add_argument("--nest-rinj", type=float, default=None)
    ap.add_argument("--two-way", action="store_true", help="feed the fine levels back to their parents")
    ap.add_argument("--flow", nargs="*", default=[])
    ap.add_argument("--kcool", type=float, nargs="+", default=[0.3, 1.0, 3.0])
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pert", type=float, nargs=3, default=None, metavar=("AMP", "KMAX", "TCORR"),
                    help="perturbed wind (windpert.py): energy-flux rms, max angular wavenumber, correlation time")
    ap.add_argument("--save", action="store_true", help="save every level's end state (lvl<i>-<tag>.pt) to diagnose")
    ap.add_argument("--watch", type=float, default=0.0, help="shock watch: every this many code units, render a small"
                    " zoomed frame and record the ring profile (kymograph, contact sheet, GIF)")
    ap.add_argument("--spin", type=float, default=0.0, help="fresh spin-up of the Crab card for this long (scan mode:"
                    " name is a new directory under data/hybrid/beadscan; --flow overrides the card)")
    ap.add_argument("--diss-par", type=float, nargs="+", default=None, help="sigma_c eta_sub t_cold [J0]")
    a = ap.parse_args()
    if a.nest is None:  # default 2026-12-09: 8x around the shock
        from pipeline.sim.hybrid.generate import DEFAULT_NEST, DEFAULT_NEST_N
        a.nest, a.nest_n = DEFAULT_NEST, a.nest_n or DEFAULT_NEST_N
        a.nest_rinj, a.two_way = a.nest_rinj or 0.05, True
    if a.spin:
        from pipeline.sim.hybrid.generate import crab_card
        d = bb.OUT / "beadscan" / a.name
        d.mkdir(parents=True, exist_ok=True)
        card = crab_card()
    else:
        d = bb.OUT / a.name
        card = json.loads((d / "card.json").read_text()) if (d / "card.json").exists() else draw(int(a.name.split("-")[-1]))
    _set(card["flow"], a.flow)
    if a.diss_par or card.get("diss_par"):
        import pipeline.sim.hybrid.mhd_cuda as mc
        mc.DISS_PAR = tuple(a.diss_par or card["diss_par"])
    t0w = time.time()
    with torch.no_grad():
        if a.spin:
            n = 224
            sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **card["flow"])
            if (d / "spun.pt").exists():
                bb.load_state(sim, d / "spun.pt")
            else:
                sim.advance(a.spin)
                bb.save_state(sim, d / "spun.pt")
                (d / "card.json").write_text(json.dumps(card, indent=1))
                (d / "meta.json").write_text(json.dumps(dict(info, times=[0.0]), indent=1, default=str))
            t0w = time.time()
        else:
            meta = json.loads((d / "meta.json").read_text())
            n = meta["n"]
            sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **card["flow"])
            bb.load_state(sim, d / "spun.pt")
        par = sim
        for i, h in enumerate(a.nest):
            par = Nest(par, info, card["flow"], half=h, n=(a.nest_n[i] if a.nest_n else None), r_inj=a.nest_rinj if i == len(a.nest) - 1 else None,
                       two_way=a.two_way)
        top = par if a.nest else sim
        import gc
        gc.collect()
        torch.cuda.empty_cache()  # build temporaries out before the 8x level runs
        if a.pert:
            from pipeline.sim.hybrid.windpert import WindPert
            lv = [(sim, 1.0)] + (list(top.levels()) if a.nest else [])
            wp = WindPert([(f, h) for f, h in lv if f.r_inj > 0], amp=a.pert[0], kmax=a.pert[1], tcorr=a.pert[2])
            adv = top.advance

            def advance(t_end, _adv=adv):  # update the wind pattern once per coarse step
                while sim.t < t_end - 1e-12:
                    wp.update(sim.t)
                    top.step(dt_max=t_end - sim.t)
            top.advance = advance
        if a.watch:
            watch(a, card, info, sim, top, d)
        else:
            top.advance(sim.t + a.run)
        torch.cuda.synchronize()
        if a.save:
            for i, so in enumerate([sim] + ([f for f, _ in top.levels()] if a.nest else [])):
                bb.save_state(so, d / f"lvl{i}-{a.tag}.pt")
        t_run = time.time() - t0w
        levels = [(bb.state(f), h) for f, h in top.levels()] if a.nest else None
        for nm, so in [("coarse", sim)] + ([(f"h{h}", f) for f, h in top.levels()] if a.nest else []):
            bad = (~torch.isfinite(so.W())).sum((1, 2, 3))
            if bad.sum():
                print(f"non-finite on {nm}: per variable {bad.tolist()}", flush=True)
        C = bb.state(sim)
        tops = []
        for k in a.kcool:
            v = dict(card["view"], zoom=a.zoom, k_cool=k, los=int(160 * a.zoom ** 0.5))
            c2 = dict(card, view=v)
            live = Live(c2, a.name + "-beads", frames=10 ** 9, size=a.size)
            live.tmp.rmdir()
            live._setup(info)
            r = live.sky0.rate_state(C, levels)
            im, _ = _tone(_crop(r, live.h, a.size), None)
            tops.append(Image.fromarray(im))
        # equatorial slices on the finest level
        fs, hf = (top.f, top.half) if a.nest else (sim, 1.0)
        S, ext = eq_slice(fs, hf, info["axis"], m=a.size, extent=min(hf, 2.2 * info["R_ts"]))
        p, v, B, sw, tau = S[0], S[1:4], S[4:7], S[7], S[8]
        fr = S[10] if S.shape[0] > 10 else sw
        G = 1 / torch.sqrt((1 - (v ** 2).sum(0)).clamp(min=1e-6))
        k = a.kcool[len(a.kcool) // 2]
        fresh = fr * p * (B ** 2).sum(0).sqrt() ** 1.6 / (1 + k * tau) ** 2
        con, prof = ring_contrast(fresh, ext, info["R_ts"], a.size)
        maps = [_colour(np.log10(p.clamp(min=1e-6).cpu().numpy()), -2.5, 0.5),
                _colour(G.cpu().numpy(), 1, 6),
                _colour(np.log10(fresh.clamp(min=1e-9).cpu().numpy()), float(np.log10(fresh.max().item() + 1e-30)) - 3,
                        float(np.log10(fresh.max().item() + 1e-30))),
                _colour(np.log10((B ** 2).sum(0).sqrt().clamp(min=1e-6).cpu().numpy()), -1.5, 0.3)]
    S_ = a.size
    cols = max(len(tops), len(maps))
    W = Image.new("RGB", (S_ * cols, 2 * S_ + 22))
    for i, im in enumerate(tops):
        W.paste(im, (i * S_, 22))
    for i, mp in enumerate(maps):
        W.paste(Image.fromarray(mp), (i * S_, 22 + S_))
    dr = ImageDraw.Draw(W)
    msg = (f"{a.name} {a.tag} {' '.join(a.flow)} nest {a.nest} run {a.run} ({t_run:.0f}s)  k_cool {a.kcool}  | slices: "
           f"log p, Lorentz, fresh emission, |B|  ring contrast {con:.3f}  beads {bead_count(prof)}")
    dr.text((4, 4), msg, fill=(255, 255, 0))
    out = d / f"beads{('-' + a.tag) if a.tag else ''}.png"
    W.save(out)
    print(msg, "->", out, flush=True)
    np.save(d / f"ringprof{('-' + a.tag) if a.tag else ''}.npy", prof)


if __name__ == "__main__":
    main()
