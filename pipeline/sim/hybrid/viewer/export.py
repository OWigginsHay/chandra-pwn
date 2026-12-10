"""Export a history as small 3D volumes for the WebGL2 viewer (viewer/index.html).

Each frame is one RG8 volume (m^3, default 128): R = log X-ray emissivity (fr p |B|^1.6 / (1 + k tau)^2, the rest-frame
law the renderer uses, no Doppler: that depends on the viewer), G = log density (ejecta shell and filaments).
Both on one log scale per run, so brightness changes over time are real.

Sources:
    python -m pipeline.sim.hybrid.viewer.export cubes crab-s1-tw            saved cube_###.npy / .npz
    python -m pipeline.sim.hybrid.viewer.export snr crab1k8x/C 9            snr.py checkpoint, one run per scale
    python -m pipeline.sim.hybrid.viewer.export birth newborn 8 0.2 R_n=0.12 p_ej=0.01   live run from wind switch-on
Output: data/hybrid/<run>/vol/vol_###.bin + vol.json; data/hybrid/viewer_index.json lists all exported runs.
Serve D:/Astrophysics (python -m http.server 8765) and open /pipeline/sim/hybrid/viewer/index.html.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "hybrid"
DEC_E, DEC_R = 5.0, 4.0  # decades shown for emission and density


def fields(S, k=0.3):
    p, B, tau, rho = S[0], S[4:7], S[8], S[9]
    fr = S[10] if S.shape[0] > 10 else S[7]
    em = fr.clamp(min=0) * p.clamp(min=0) * (B ** 2).sum(0).sqrt() ** 1.6 / (1 + k * tau.clamp(min=0)) ** 2
    return em, rho


def shrink(x, m):
    return F.interpolate(x[None, None].float(), size=(m, m, m), mode="area")[0, 0] if x.shape[0] != m else x


class Writer:
    def __init__(self, run, m, meta):
        self.d = DATA / run / "vol"
        self.d.mkdir(parents=True, exist_ok=True)
        for f in self.d.glob("vol_*.bin"):
            f.unlink()
        self.run, self.m, self.meta, self.raw, self.times = run, m, meta, [], []

    def add(self, S, t):
        em, rho = fields(S)
        self.raw.append((shrink(em, self.m).clamp(min=1e-30).log10().cpu(), shrink(rho, self.m).clamp(min=1e-30).log10().cpu()))
        self.times.append(float(t))
        print(f"frame {len(self.times) - 1} t {t:.2f}", flush=True)

    def close(self):
        # One scale per run: emission top = 99.99th percentile over all frames, density from its full range.
        etop = max(float(torch.quantile(e.flatten()[::7], 0.9999)) for e, _ in self.raw)
        rtop = max(float(r.max()) for _, r in self.raw)
        for i, (e, r) in enumerate(self.raw):
            q = torch.stack([((e - etop) / DEC_E + 1).clamp(0, 1), ((r - rtop) / DEC_R + 1).clamp(0, 1)], -1)
            (q * 255).round().to(torch.uint8).numpy().tofile(self.d / f"vol_{i:03d}.bin")  # x fastest, then y, z, channel innermost
        meta = dict(self.meta, run=self.run, m=self.m, frames=len(self.times), times=self.times,
                    scale=dict(em_top_log10=etop, em_decades=DEC_E, rho_top_log10=rtop, rho_decades=DEC_R))
        (self.d / "vol.json").write_text(json.dumps(meta, indent=1, default=str))
        idx = DATA / "viewer_index.json"
        runs = sorted({p.parent.parent.name for p in DATA.glob("*/vol/vol.json")})
        idx.write_text(json.dumps(runs, indent=1))
        print(f"wrote {len(self.times)} frames -> {self.d}", flush=True)


def from_cubes(name, m):
    from pipeline.sim.hybrid.render import load_q
    d = DATA / name
    info = json.loads((d / "meta.json").read_text())
    w = Writer(name, m, dict(axis=info.get("axis", [0, 0, 1]), R_ts=info.get("R_ts"), source="cubes"))
    times = info.get("times") or []
    for i, f in enumerate(sorted(d.glob("cube_*.np[yz]"))):
        S = load_q(f) if f.suffix == ".npz" else torch.from_numpy(np.load(f).astype(np.float32)).cuda()
        w.add(S, times[i] if i < len(times) else i)
        del S
    w.close()


def from_birth(tag, run, dt, m, over):
    from pipeline.sim.hybrid import backbone as bb
    import pipeline.sim.hybrid.mhd_cuda as mc
    card = json.loads((DATA / "crab-s1-tw" / "card.json").read_text())
    mc.DISS_PAR = tuple(card["diss_par"])
    flow = dict(card["flow"], **over)
    n = 224
    with torch.no_grad():
        sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **flow)
        w = Writer(tag, m, dict(axis=info["axis"], R_ts=info["R_ts"], source="birth", flow_over=over))
        while True:
            w.add(bb.state(sim), sim.t)
            if sim.t >= run - 1e-9:
                break
            sim.advance(min(sim.t + dt, run))
    w.close()




def composite(solvers, ext, m, H):
    """Render fields (as backbone.state) on an m^3 grid over [-ext, ext]^3 (code units), each point from the finest
    level that holds it. solvers: [(solver, half)] coarsest first."""
    from pipeline.sim.hybrid import backbone as bb
    u = (torch.arange(m, device="cuda", dtype=torch.float32) + 0.5) / m * 2 * ext - ext
    Z, Y, X = torch.meshgrid(u, u, u, indexing="ij")
    out = None
    for f, h in solvers:
        if 2 * h / f.nx < (2 * ext / m) / 4 and out is not None:  # cells 4x finer than the voxels: skip
            continue
        S = bb.state(f)
        g = torch.stack([X, Y, Z], -1)[None] / h
        Sl = F.grid_sample(S[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0]
        ins = (g[0].abs() < 1 - 3.0 / f.nx).all(-1)
        out = Sl if out is None else torch.where(ins[None], Sl, out)
        del S, Sl
        torch.cuda.empty_cache()
    return out


def from_snr(src, keep, m=160, exts=(18.2857, 4.0, 1.0, 0.4)):
    """One saved multi-level state (snr.py checkpoint RUN/TAG) as one viewer run per scale: <run>-<pc>pc."""
    import argparse as _a
    from pipeline.sim.hybrid import snr
    run, tag = src.split("/")
    mt = json.loads((DATA / "snr" / run / "meta.json").read_text())["args"]
    a = _a.Namespace(**dict(mt, name=run + "-export", resume=src, keep=keep, size=256, size_c=256, phys=1))
    with torch.no_grad():
        R = snr.Run(a)
        sv = R.solvers()
        for ext in exts:
            S = composite(sv, ext, m, R.H)
            name = f"{run}-{tag}-{2 * 0.613 * ext:.2g}pc"
            w = Writer(name, m, dict(axis=R.info.get("axis", [0, 0, 1]), R_ts=R.info.get("R_ts"), source=src,
                                     extent_code=ext, extent_pc=2 * 0.613 * ext))
            w.add(S, R.sim.t)
            w.close()
            del S
            torch.cuda.empty_cache()


if __name__ == "__main__":
    a = sys.argv[1:]
    m = int(next((x.split("=")[1] for x in a if x.startswith("m=")), 128))
    a = [x for x in a if not x.startswith("m=")]
    if a[0] == "cubes":
        from_cubes(a[1], m)
    elif a[0] == "snr":  # snr RUN/TAG KEEP: one viewer run per scale (22, 4.9, 1.2, 0.5 pc)
        from_snr(a[1], int(a[2]), m if m != 128 else 160)
    else:
        over = {k: float(v) for k, v in (x.split("=") for x in a[4:])}
        from_birth(a[1], float(a[2]), float(a[3]), m, over)
