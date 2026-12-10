"""Resolution test of the particle law (2026-12-09): branch the same saved nested state with and without the
finest level and compare fresh emission in the volume they share.

    python -m pipeline.sim.hybrid.restest crab-s1-tw x8L --run 0.5 --every 0.05

Branch A: coarse + 0.5 + 0.25 + 8x level (half 0.1964, 352^3), loaded from lvl<i>-<tag>.pt.
Branch B: the same without the 8x level; the 0.25 level holds the two-way average of the 8x data at the start.
Measured on the 0.25 level (A: refreshed from 8x by two-way restriction every step), inside |x| < 0.19:
  E    = sum of fresh emission fr p |B|^1.6 / (1 + k tau)^2   (no Doppler)
  frs  = mass-weighted radiating share of shocked wind matter (s_w > 0.5, r > 1.1 R_ts)
  hot  = volume share of shocked wind with fr > 0.5
If the law is resolution independent, A and B should track each other within the noise of the flow.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid import mhd_cuda as mc
from pipeline.sim.hybrid.nest import Nest
from pipeline.sim.hybrid.windpert import WindPert

ROOT = Path("data/hybrid")


def measure(f, half, R_ts, k, box=0.19):
    S = bb.state(f)
    n = f.nx
    c = (torch.arange(n, device=S.device, dtype=torch.float32) + 0.5) * (2 * half / n) - half
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    r = torch.sqrt(x * x + y * y + z * z)
    inb = (x.abs() < box) & (y.abs() < box) & (z.abs() < box)
    p, B, sw, tau, rho = S[0], S[4:7], S[7], S[8], S[9]
    fr = S[10] if S.shape[0] > 10 else sw
    em = fr * p.clamp(min=0) * (B ** 2).sum(0).sqrt() ** 1.6 / (1 + k * tau.clamp(min=0)) ** 2
    E = float(em[inb].sum()) * (2 * half / n) ** 3
    sh = inb & (sw > 0.5) & (r > 1.1 * R_ts)
    frs = float((fr * rho)[sh].sum() / (sw * rho)[sh].sum().clamp(min=1e-30))
    hot = float(((fr > 0.5) & sh).float().sum() / sh.float().sum().clamp(min=1))
    return E, frs, hot


def branch(name, tag, fine, run, every, pert):
    d = ROOT / name
    card = json.loads((d / "card.json").read_text())
    mc.DISS_PAR = tuple(card["diss_par"])
    meta = json.loads((d / "meta.json").read_text())
    n = meta["n"]
    sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **card["flow"])
    bb.load_state(sim, d / f"lvl0-{tag}.pt")
    a = Nest(sim, info, card["flow"], half=0.5, two_way=True)
    bb.load_state(a.f, d / f"lvl3-{tag}.pt")
    b = Nest(a, info, card["flow"], half=0.25, r_inj=0.05, two_way=True)
    bb.load_state(b.f, d / f"lvl2-{tag}.pt")
    top = b
    if fine:
        top = Nest(b, info, card["flow"], half=0.19642857, n=352, r_inj=0.05, two_way=True)
        bb.load_state(top.f, d / f"lvl1-{tag}.pt")
    import gc
    gc.collect()
    torch.cuda.empty_cache()  # drop the load and build temporaries: the 8x branch needs ~16 GB of 24
    print(f'built: {torch.cuda.memory_allocated() / 1e9:.1f} GB allocated, {torch.cuda.memory_reserved() / 1e9:.1f} GB reserved', flush=True)
    lv = [(sim, 1.0)] + list(top.levels())
    wp = WindPert([(f, h) for f, h in lv if f.r_inj > 0], amp=pert[0], kmax=pert[1], tcorr=pert[2]) if pert else None
    k = 0.3
    rows = []
    t0, tw = sim.t, time.time()
    while True:
        rows.append((sim.t - t0,) + measure(b.f, 0.25, info["R_ts"], k))
        print(f"{'A 8x' if fine else 'B 4x'} t+{rows[-1][0]:.2f}  E {rows[-1][1]:.3e}  fr_shocked {rows[-1][2]:.3f}  "
              f"hot {rows[-1][3]:.3f}  ({time.time() - tw:.0f} s)", flush=True)
        if sim.t >= t0 + run - 1e-9:
            break
        t1 = min(sim.t + every, t0 + run)
        while sim.t < t1 - 1e-12:
            if wp:
                wp.update(sim.t)
            top.step(dt_max=t1 - sim.t)
    del top, b, a, sim, lv, wp  # the wind perturbation holds the solvers too
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("tag")
    ap.add_argument("--run", type=float, default=0.5)
    ap.add_argument("--every", type=float, default=0.05)
    ap.add_argument("--only", choices=["A", "B"], default=None)
    ap.add_argument("--pert", type=float, nargs=3, default=[0.05, 6, 0.3])
    a = ap.parse_args()
    with torch.no_grad():
        B = branch(a.name, a.tag, False, a.run, a.every, a.pert) if a.only != "A" else []
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f'between branches: {torch.cuda.memory_allocated() / 1e9:.1f} GB held', flush=True)
        A = branch(a.name, a.tag, True, a.run, a.every, a.pert) if a.only != "B" else []
    print("t      E(8x)/E(4x)  fr_shocked 8x / 4x   hot 8x / 4x")
    for ra, rb in zip(A, B):
        print(f"{ra[0]:.2f}   {ra[1] / max(rb[1], 1e-30):6.3f}      {ra[2]:.3f} / {rb[2]:.3f}      {ra[3]:.3f} / {rb[3]:.3f}")


if __name__ == "__main__":
    main()
