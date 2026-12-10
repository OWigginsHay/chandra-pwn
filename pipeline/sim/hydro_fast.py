"""Faster runs of the 2D jet solver (pipeline/sim/hydro2d.py): same equations, same numbers.

The plain solver is launch-bound. One step fires a few hundred small GPU kernels on a 768 x 384 grid,
and it stops the GPU every step to read the time step back to Python. Four changes, each tested:

  batch      B scenes in one array (vars, B, ny, nx). Kernel count stays the same, so B runs cost
             about one until the GPU is actually busy.
  no sync    each member's time step, clock, nozzle sway and stop time live on the GPU. Python checks
             progress only every few hundred steps.
  graph      one step (or several) is recorded once as a CUDA graph and replayed, which removes the
             Python and launch cost of every kernel.
  branch     the jet's run up to the cloud is shared. Run it once, copy the state B times, give each
             copy its own random nozzle sway, and run only the collision part per member.

Same physics as hydro2d.Sim: MUSCL-Hancock + HLLC, gamma 5/3, passive s, A, c. With nozzle sway off,
a batch member matches hydro2d.Sim to float32 rounding (python -m pipeline.sim.hydro_fast --check).

  python -m pipeline.sim.hydro_fast --bench
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from pipeline.sim.hydro2d import GAM, NS, build_scene, cons2prim, hllc_x, mc_slope, prim2cons


class BatchSim:
    def __init__(self, W0: torch.Tensor, jet: dict, cfl: float = 0.4):
        """W0: primitive state (4+NS, B, ny, nx). jet: per-member (B,) tensors rho_j, v_j, r_jet,
        sway (radians), flick (fractional speed spread), T_sway (code time)."""
        self.dev = W0.device
        V, B, ny, nx = W0.shape
        self.B, self.ny, self.nx = B, ny, nx
        self.U = prim2cons(W0).contiguous()
        self.cfl = cfl
        self.t = torch.zeros(B, device=self.dev)
        self.t_stop = torch.full((B,), float("inf"), device=self.dev)
        self.th = torch.zeros(B, device=self.dev)
        self.dv = torch.zeros(B, device=self.dev)
        self.jet = {k: torch.as_tensor(v, dtype=torch.float32, device=self.dev) for k, v in jet.items()}
        yc = torch.arange(ny, device=self.dev, dtype=torch.float32)
        r = self.jet["r_jet"][:, None]
        self.mask = ((yc[None] - ny / 2).abs() < r)  # (B, ny)
        yr = (yc[None] - ny / 2) / r
        self.A_in = 0.3 * yc[None] / ny + 0.05 * r / np.pi * (-torch.cos(np.pi * yr) - 1)
        self.sw = torch.tensor([0, 2, 1, 3] + list(range(4, 4 + NS)), device=self.dev)
        self.graph = None
        self.steps = 0

    def _inlet(self, dt):
        j = self.jet
        f = torch.exp(-dt / j["T_sway"])
        g = torch.sqrt((1 - f * f).clamp(min=0))
        z = torch.randn(2, self.B, device=self.dev)
        self.th.copy_(self.th * f + g * j["sway"] * z[0])
        self.dv.copy_(self.dv * f + g * j["flick"] * z[1])
        v = j["v_j"] * (1 + self.dv)
        Win = torch.zeros((4 + NS, self.B, self.ny), device=self.dev)
        Win[0] = j["rho_j"][:, None]
        Win[1] = (v * torch.cos(self.th))[:, None]
        Win[2] = (v * torch.sin(self.th))[:, None]
        Win[3] = 1.0 / GAM
        Win[4] = 1.0
        Win[5] = self.A_in
        return Win

    def _pad(self, W, Win):
        W = torch.cat([W[..., :1].expand(*W.shape[:-1], 2), W, W[..., -1:].expand(*W.shape[:-1], 2)], -1)
        W = torch.cat([W[..., :1, :].expand(*W.shape[:-2], 2, W.shape[-1]), W,
                       W[..., -1:, :].expand(*W.shape[:-2], 2, W.shape[-1])], -2)
        mm = torch.nn.functional.pad(self.mask, (2, 2))[None]  # (1, B, ny+4)
        Wi = torch.cat([Win[..., :1].expand(*Win.shape[:-1], 2), Win, Win[..., -1:].expand(*Win.shape[:-1], 2)], -1)
        cols = torch.where(mm[..., None], Wi[..., None], W[..., :2])
        return torch.cat([cols, W[..., 2:]], -1)

    def _step(self):
        W = cons2prim(self.U)
        c = torch.sqrt(GAM * W[3] / W[0])
        smax = torch.maximum(W[1].abs() + c, W[2].abs() + c).amax((-1, -2))  # (B,)
        dt = torch.minimum(self.cfl / smax, (self.t_stop - self.t).clamp(min=0))
        Win = self._inlet(dt)
        dtb = dt.view(1, -1, 1, 1)
        Wp = self._pad(W, Win)
        sx, sy = mc_slope(Wp, -1), mc_slope(Wp, -2)
        r, u, v, p = Wp[0], Wp[1], Wp[2], Wp[3]
        dW = torch.empty_like(Wp)
        dW[0] = u * sx[0] + r * sx[1] + v * sy[0] + r * sy[2]
        dW[1] = u * sx[1] + sx[3] / r + v * sy[1]
        dW[2] = u * sx[2] + v * sy[2] + sy[3] / r
        dW[3] = u * sx[3] + GAM * p * sx[1] + v * sy[3] + GAM * p * sy[2]
        dW[4:] = u * sx[4:] + v * sy[4:]
        Wh = Wp - 0.5 * dtb * dW
        Wh[0] = Wh[0].clamp(min=1e-6)
        Wh[3] = Wh[3].clamp(min=1e-8)

        def fl(a):
            a = a.clone()
            a[0] = a[0].clamp(min=1e-6)
            a[3] = a[3].clamp(min=1e-8)
            return a
        Fx = hllc_x(fl((Wh + 0.5 * sx)[..., 2:-2, 1:-2]), fl((Wh - 0.5 * sx)[..., 2:-2, 2:-1]))
        sw = self.sw  # swap u and v; a GPU index (a Python list would copy from the CPU, not allowed in a graph)
        Fy = hllc_x(fl((Wh + 0.5 * sy)[..., 1:-2, 2:-2].index_select(0, sw)),
                    fl((Wh - 0.5 * sy)[..., 2:-1, 2:-2].index_select(0, sw))).index_select(0, sw)
        self.U.copy_(self.U - dtb * (Fx[..., 1:] - Fx[..., :-1]) - dtb * (Fy[..., 1:, :] - Fy[..., :-1, :]))
        self.t.add_(dt)

    def capture(self, per_graph: int = 4):
        """Record per_graph steps as one CUDA graph. The warm-up steps advance the run (they are real steps)."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.steps += 3
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(per_graph):
                self._step()
        self.graph, self.per_graph = g, per_graph

    def advance(self, t_target, check_every: int = 200):
        """Run every member to time t_target (scalar or (B,)), stopping each exactly there."""
        self.t_stop.copy_(torch.as_tensor(t_target, dtype=torch.float32, device=self.dev).expand(self.B))
        k = 0
        while True:
            if self.graph is not None:
                self.graph.replay()
                self.steps += self.per_graph
                k += self.per_graph
            else:
                self._step()
                self.steps += 1
                k += 1
            if k >= check_every:
                k = 0
                if bool((self.t >= self.t_stop - 1e-4).all()):
                    return

    def prim(self):
        return cons2prim(self.U)

    def clone(self, n: int):
        """n copies of member 0 (for branching). Nozzle sway restarts independently in each."""
        W = self.prim()[:, :1].expand(-1, n, -1, -1).contiguous()
        jet = {k: v[:1].expand(n).clone() for k, v in self.jet.items()}
        out = BatchSim(W, jet, self.cfl)
        out.t.fill_(float(self.t[0]))
        return out


def batch_from_scenes(specs, nx, ny, device="cuda", sway_deg=3.0, flick=0.05):
    """specs: list of dicts for hydro2d.build_scene (name, seed, eta, mach, r_jet)."""
    Ws, jet = [], {k: [] for k in ("rho_j", "v_j", "r_jet", "sway", "flick", "T_sway")}
    for sp in specs:
        sim, meta = build_scene(nx=nx, ny=ny, device=device, **sp)
        Ws.append(cons2prim(sim.U))
        jet["rho_j"].append(meta["eta"])
        jet["v_j"].append(meta["v_jet"])
        jet["r_jet"].append(meta["r_jet"])
        jet["sway"].append(np.radians(sway_deg))
        jet["flick"].append(flick)
        jet["T_sway"].append(0.3 * nx / meta["v_jet"])
    return BatchSim(torch.stack(Ws, 1), jet)


def check(device="cuda"):
    """Batch member vs plain solver, nozzle sway off, 300 steps."""
    nx, ny = 384, 192
    sim, meta = build_scene("oblique", nx=nx, ny=ny, seed=1, device=device, r_jet=8.0, sway_deg=0.0, flick=0.0)
    bs = batch_from_scenes([dict(name="oblique", seed=1, r_jet=8.0), dict(name="headon", seed=2, r_jet=8.0)],
                           nx, ny, device, sway_deg=0.0, flick=0.0)
    # Plain solver with sway off: its inlet multiplies the noise by an amplitude; rebuild it with zero noise.
    for _ in range(300):
        sim.step()
        bs._step()
    a, b = sim.prim(), bs.prim()[:, 0]
    err = float(((a - b).abs() / (a.abs() + 1e-3)).amax())
    print(f"time: plain {sim.t:.4f}, batch {float(bs.t[0]):.4f}; max relative state difference {err:.2e}")
    return err


def bench(device="cuda", nx=768, ny=384, steps=300):
    out = {}
    sim, meta = build_scene("oblique", nx=nx, ny=ny, seed=0, device=device)
    for _ in range(10):
        sim.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        sim.step()
    torch.cuda.synchronize()
    out["plain, 1 scene"] = (time.time() - t0) / steps
    for B, graph in ((1, False), (1, True), (4, True), (8, True), (16, True)):
        specs = [dict(name=["oblique", "headon", "graze", "clumps"][i % 4], seed=i) for i in range(B)]
        try:
            bs = batch_from_scenes(specs, nx, ny, device)
            if graph:
                bs.capture(per_graph=4)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(steps // (4 if graph else 1)):
                bs.graph.replay() if graph else bs._step()
            torch.cuda.synchronize()
            out[f"batch {B}, {'graph' if graph else 'no graph'}"] = (time.time() - t0) / steps
            del bs
            torch.cuda.empty_cache()
        except RuntimeError as e:
            print(f"batch {B}: {e}")
    base = out["plain, 1 scene"]
    for k, v in out.items():
        B = int(k.split()[1].rstrip(",")) if k.startswith("batch") else 1
        print(f"{k:24s} {v * 1000:7.1f} ms/step   {v / B * 1000:6.2f} ms per scene-step   speed-up per scene x{base / (v / B):.1f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    if a.bench:
        bench()


if __name__ == "__main__":
    main()


def run_batch(specs, out_dir, nx=768, ny=384, frames=72, device="cuda", fused=True, timing=None, gif=False):
    """Run several scenes as one batch and write each one's movie, like hydro2d.run_scene."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if fused:
        from pipeline.sim.hydro_cuda import from_scenes
        bs = from_scenes(specs, nx, ny, device)
    else:
        bs = batch_from_scenes(specs, nx, ny, device)
    timing = {} if timing is None else timing
    timing.update(setup=time.time() - t0, solve=0.0, frames=0.0, write=0.0)
    eta = bs.jet["rho_j"].cpu().numpy()
    vj = bs.jet["v_j"].cpu().numpy()
    t_end = 1.6 * nx / (vj / (1 + 1 / np.sqrt(eta)))
    bs.capture(8 if fused else 4)
    names = [f"jet-{sp['name']}-s{sp['seed']}" + (f"-eta{sp['eta']:g}" if "eta" in sp else "") for sp in specs]
    imgs = [[] for _ in specs]
    snaps = [[] for _ in specs]
    norms = [None] * len(specs)
    for f in range(1, frames + 1):
        ta = time.time()
        bs.advance(t_end * f / frames)
        torch.cuda.synchronize()
        timing["solve"] += time.time() - ta
        ta = time.time()
        W = bs.prim()
        sync, therm, T, rho = emission_gpu(W)
        if norms[0] is None or f == frames // 3:
            norms = [_norms(sync[b], therm[b]) for b in range(len(specs))]
        frame = frames_gpu(sync, therm, T, rho, norms)  # (B, ny, nx/2, 3) uint8 on the CPU
        snap = torch.stack([sync, therm, T], 1).to(torch.float16).cpu().numpy()
        for b in range(len(specs)):
            snaps[b].append(snap[b])
            imgs[b].append(Image.fromarray(frame[b]))
        timing["frames"] += time.time() - ta
        if f % 12 == 0:
            print(f"frame {f}/{frames}, {bs.steps} steps, {time.time() - t0:.0f}s", flush=True)
    ta = time.time()
    ff = shutil.which("ffmpeg")
    for b, nm in enumerate(names):
        base = out_dir / nm
        np.save(str(base) + ".npy", np.stack(snaps[b]))
        Path(str(base) + ".json").write_text(json.dumps(dict(specs[b], nx=nx, ny=ny, t_end=float(t_end[b]),
                                                             v_jet=float(vj[b]), eta=float(eta[b]))))
        if gif:
            imgs[b][0].save(str(base) + ".gif", save_all=True, append_images=imgs[b][1:], duration=70, loop=0)
        imgs[b][-1].save(str(base) + "-last.png")
        if ff:
            w, h = imgs[b][0].size
            pr = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                   "-r", "15", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", str(base) + ".mp4"],
                                  stdin=subprocess.PIPE)
            for im in imgs[b]:
                pr.stdin.write(im.convert("RGB").tobytes())
            pr.stdin.close()
            pr.wait()
        print(base, flush=True)
    timing["write"] = time.time() - ta
    print(f"batch of {len(specs)} done in {time.time() - t0:.0f}s, {bs.steps} steps; " +
          ", ".join(f"{k} {v:.1f}s" for k, v in timing.items()), flush=True)


def emission_gpu(W, gamma_ph=1.7):
    """hydro2d.emission for a whole batch on the GPU. W (vars, B, ny, nx) -> four (B, ny, nx) tensors."""
    rho, p, s, A = W[0], W[3], W[4].clamp(0, 1), W[5]
    T = p / rho
    By = -(torch.roll(A, -1, -1) - torch.roll(A, 1, -1)) / 2
    Bx = (torch.roll(A, -1, -2) - torch.roll(A, 1, -2)) / 2
    sync = s * p * (Bx * Bx + By * By + 0.01 * p) ** (gamma_ph / 2)
    therm = (1 - s) * rho ** 2 * torch.sqrt(T) * torch.clamp(T - 1.0, 0, 1)
    return sync, therm, T, rho


def _norms(sync, therm):
    v = sync[sync > sync.max() * 1e-4].flatten()
    sn = float(torch.quantile(v[:: max(1, len(v) // 200000)], 0.99)) if len(v) else 1.0
    h = therm[therm > 0].flatten()
    tn = float(torch.quantile(h[:: max(1, len(h) // 200000)], 0.997)) if len(h) else 1.0
    return sn, tn


def frames_gpu(sync, therm, T, rho, norms, kT_scale=0.4):
    """hydro2d.rgb_frame over density, for a whole batch on the GPU; halved in size like the PIL resize."""
    dev = sync.device
    sn = torch.tensor([n[0] for n in norms], device=dev).view(-1, 1, 1, 1)
    tn = torch.tensor([n[1] for n in norms], device=dev).view(-1, 1, 1, 1)
    shp = torch.tensor([0.8, 0.95, 1.0], device=dev).view(1, 3, 1, 1)
    kT = (T * kT_scale).clamp(0.1, 5.0)[:, None]
    E = torch.tensor([0.8, 1.6, 4.0], device=dev).view(1, 3, 1, 1)
    th = torch.exp(-E / kT) * torch.tensor([0.7, 0.4, 1.8], device=dev).view(1, 3, 1, 1)
    th = th / th.amax(1, keepdim=True)
    img = shp * sync[:, None] / sn + th * therm[:, None] / tn
    img = (torch.asinh(6 * img) / np.arcsinh(6)).clamp(0, 1)
    d = torch.log10(rho)
    lo, hi = d.amin((-1, -2), keepdim=True), d.amax((-1, -2), keepdim=True)
    d = ((d - lo) / (hi - lo + 1e-9))[:, None].expand(-1, 3, -1, -1)
    full = torch.cat([img, d], -2)  # (B, 3, 2 ny, nx)
    half = torch.nn.functional.avg_pool2d(full, 2)
    return (half * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
