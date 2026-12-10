"""The 2D jet solver as two fused CUDA kernels: same scheme as hydro2d / hydro_fast, far fewer memory passes.

Profiling the torch version showed ~550 small kernels per step, each reading and writing whole arrays.
Here one step is:
  predict   per cell (plus one ghost ring): primitives of the cell and its 4 neighbours from U (with
            the outflow boundary and the jet nozzle built in), monotonised-central slopes in x and y,
            Hancock half-step. Writes Wh, sx, sy.
  update    per cell: the 4 face states, 4 HLLC fluxes, the conservative update into a second buffer,
            and the new signal speed folded into a per-member maximum (atomicMax) for the next dt.
plus a few tiny torch ops on (B,) vectors for dt and the nozzle sway. Buffers ping-pong, so a CUDA graph
of an even number of steps replays cleanly.

No compiler install is needed: kernels are compiled at run time by NVRTC (shipped with torch) and loaded
with the CUDA driver API through ctypes, on torch's current stream.

  python -m pipeline.sim.hydro_cuda --check   # against hydro_fast.BatchSim, nozzle sway off
  python -m pipeline.sim.hydro_cuda --bench
"""
from __future__ import annotations

import argparse
import ctypes
import os
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.sim.hydro2d import GAM, NS, cons2prim, prim2cons

V = 4 + NS

SRC = r"""
#define V 7
#define GAM (5.0f/3.0f)

__device__ __forceinline__ float mc(float l, float c, float r) {
    float dl = c - l, dr = r - c;
    float s = (float)((dl > 0.f) - (dl < 0.f) + (dr > 0.f) - (dr < 0.f));
    return 0.5f * s * fminf(fminf(fabsf(dl), fabsf(dr)) * 2.f, 0.5f * fabsf(dl + dr));
}

struct Grid { int B, ny, nx; long S; };   // S: stride between variables = B*ny*nx

__device__ __forceinline__ void prim_at(const float* __restrict__ U, Grid g, int b, int j, int i,
        const float* __restrict__ rho_j, const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ rjet, const float* __restrict__ A_in, float* W) {
    if (i < 0 && j >= 0 && j < g.ny && fabsf((float)j - 0.5f * g.ny) < rjet[b]) {
        W[0] = rho_j[b]; W[1] = vx[b]; W[2] = vy[b]; W[3] = 1.f / GAM;
        W[4] = 1.f; W[5] = A_in[b * g.ny + j]; W[6] = 0.f;
        return;
    }
    int jj = min(max(j, 0), g.ny - 1), ii = min(max(i, 0), g.nx - 1);
    const float* u = U + ((long)b * g.ny + jj) * g.nx + ii;
    float r = fmaxf(u[0], 1e-6f);
    float ux = u[g.S] / r, uy = u[2 * g.S] / r;
    W[0] = r; W[1] = ux; W[2] = uy;
    W[3] = fmaxf((GAM - 1.f) * (u[3 * g.S] - 0.5f * r * (ux * ux + uy * uy)), 1e-8f);
    #pragma unroll
    for (int k = 4; k < V; k++) W[k] = u[k * g.S] / r;
}

extern "C" __global__ void predict(const float* __restrict__ U, float* __restrict__ Wh,
        float* __restrict__ SX, float* __restrict__ SY, const float* __restrict__ dt,
        const float* __restrict__ rho_j, const float* __restrict__ vx, const float* __restrict__ vy,
        const float* __restrict__ rjet, const float* __restrict__ A_in, const int* __restrict__ xact,
        int B, int ny, int nx) {
    int ip = blockIdx.x * blockDim.x + threadIdx.x, jp = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    int NX = nx + 2, NY = ny + 2;
    if (ip >= NX || jp >= NY || ip > xact[b] + 2) return;
    int i = ip - 1, j = jp - 1;
    Grid g = {B, ny, nx, (long)B * ny * nx};
    float W[V], L[V], R[V], D[V], T[V], sx[V], sy[V];
    prim_at(U, g, b, j, i, rho_j, vx, vy, rjet, A_in, W);
    prim_at(U, g, b, j, i - 1, rho_j, vx, vy, rjet, A_in, L);
    prim_at(U, g, b, j, i + 1, rho_j, vx, vy, rjet, A_in, R);
    prim_at(U, g, b, j - 1, i, rho_j, vx, vy, rjet, A_in, D);
    prim_at(U, g, b, j + 1, i, rho_j, vx, vy, rjet, A_in, T);
    #pragma unroll
    for (int k = 0; k < V; k++) { sx[k] = mc(L[k], W[k], R[k]); sy[k] = mc(D[k], W[k], T[k]); }
    float r = W[0], u = W[1], v = W[2], p = W[3], h = 0.5f * dt[b];
    float dW[V];
    dW[0] = u * sx[0] + r * sx[1] + v * sy[0] + r * sy[2];
    dW[1] = u * sx[1] + sx[3] / r + v * sy[1];
    dW[2] = u * sx[2] + v * sy[2] + sy[3] / r;
    dW[3] = u * sx[3] + GAM * p * sx[1] + v * sy[3] + GAM * p * sy[2];
    #pragma unroll
    for (int k = 4; k < V; k++) dW[k] = u * sx[k] + v * sy[k];
    long S2 = (long)B * NY * NX, o = ((long)b * NY + jp) * NX + ip;
    #pragma unroll
    for (int k = 0; k < V; k++) {
        float w = W[k] - h * dW[k];
        if (k == 0) w = fmaxf(w, 1e-6f);
        if (k == 3) w = fmaxf(w, 1e-8f);
        Wh[k * S2 + o] = w; SX[k * S2 + o] = sx[k]; SY[k * S2 + o] = sy[k];
    }
}

__device__ __forceinline__ void face(const float* Wh, const float* Sl, long S2, long o, float sgn, float* out) {
    #pragma unroll
    for (int k = 0; k < V; k++) out[k] = Wh[k * S2 + o] + sgn * 0.5f * Sl[k * S2 + o];
    out[0] = fmaxf(out[0], 1e-6f); out[3] = fmaxf(out[3], 1e-8f);
}

// HLLC flux in x (Toro 2009, ch. 10), same expressions as hydro2d.hllc_x.
__device__ void hllc(const float* WL, const float* WR, float* F) {
    float rL = WL[0], uL = WL[1], vL = WL[2], pL = WL[3];
    float rR = WR[0], uR = WR[1], vR = WR[2], pR = WR[3];
    float cL = sqrtf(GAM * pL / rL), cR = sqrtf(GAM * pR / rR);
    float SL = fminf(uL - cL, uR - cR), SR = fmaxf(uL + cL, uR + cR);
    float SM = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR));
    float EL = pL / (GAM - 1.f) + 0.5f * rL * (uL * uL + vL * vL);
    float ER = pR / (GAM - 1.f) + 0.5f * rR * (uR * uR + vR * vR);
    const float* W; float r, u, v, p, E, S;
    if (SL >= 0.f || SM >= 0.f) { W = WL; r = rL; u = uL; v = vL; p = pL; E = EL; S = SL; }
    else                        { W = WR; r = rR; u = uR; v = vR; p = pR; E = ER; S = SR; }
    float Fk[V];
    Fk[0] = r * u; Fk[1] = r * u * u + p; Fk[2] = r * u * v; Fk[3] = (E + p) * u;
    #pragma unroll
    for (int k = 4; k < V; k++) Fk[k] = r * u * W[k];
    bool useF = (SL >= 0.f) || (SM < 0.f && SR <= 0.f);  // same branch order as hydro2d.hllc_x
    if (useF) {
        #pragma unroll
        for (int k = 0; k < V; k++) F[k] = Fk[k];
        return;
    }
    float f = r * (S - u) / (S - SM);
    float Us[V], Uc[V];
    Us[0] = f; Us[1] = f * SM; Us[2] = f * v; Us[3] = f * (E / r + (SM - u) * (SM + p / (r * (S - u))));
    Uc[0] = r; Uc[1] = r * u; Uc[2] = r * v; Uc[3] = E;
    #pragma unroll
    for (int k = 4; k < V; k++) { Us[k] = f * W[k]; Uc[k] = r * W[k]; }
    #pragma unroll
    for (int k = 0; k < V; k++) F[k] = Fk[k] + S * (Us[k] - Uc[k]);
}

extern "C" __global__ void update(const float* __restrict__ U, float* __restrict__ Un,
        const float* __restrict__ Wh, const float* __restrict__ SX, const float* __restrict__ SY,
        const float* __restrict__ dt, float* __restrict__ smax, const int* __restrict__ xact, int B, int ny, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y, b = blockIdx.z;
    if (i >= nx || j >= ny || i > xact[b]) return;
    int NX = nx + 2, NY = ny + 2;
    long S2 = (long)B * NY * NX;
    long c = ((long)b * NY + j + 1) * NX + i + 1;
    float WL[V], WR[V], Fm[V], Fp[V], Gm[V], Gp[V], t;
    face(Wh, SX, S2, c - 1, 1.f, WL); face(Wh, SX, S2, c, -1.f, WR); hllc(WL, WR, Fm);
    face(Wh, SX, S2, c, 1.f, WL); face(Wh, SX, S2, c + 1, -1.f, WR); hllc(WL, WR, Fp);
    face(Wh, SY, S2, c - NX, 1.f, WL); face(Wh, SY, S2, c, -1.f, WR);
    t = WL[1]; WL[1] = WL[2]; WL[2] = t; t = WR[1]; WR[1] = WR[2]; WR[2] = t;
    hllc(WL, WR, Gm); t = Gm[1]; Gm[1] = Gm[2]; Gm[2] = t;
    face(Wh, SY, S2, c, 1.f, WL); face(Wh, SY, S2, c + NX, -1.f, WR);
    t = WL[1]; WL[1] = WL[2]; WL[2] = t; t = WR[1]; WR[1] = WR[2]; WR[2] = t;
    hllc(WL, WR, Gp); t = Gp[1]; Gp[1] = Gp[2]; Gp[2] = t;
    long S = (long)B * ny * nx, o = ((long)b * ny + j) * nx + i;
    float d = dt[b], un[V];
    #pragma unroll
    for (int k = 0; k < V; k++) { un[k] = U[k * S + o] - d * (Fp[k] - Fm[k]) - d * (Gp[k] - Gm[k]); Un[k * S + o] = un[k]; }
    float r = fmaxf(un[0], 1e-6f), ux = un[1] / r, uy = un[2] / r;
    float p = fmaxf((GAM - 1.f) * (un[3] - 0.5f * r * (ux * ux + uy * uy)), 1e-8f);
    float cs = sqrtf(GAM * p / r), s = fmaxf(fabsf(ux) + cs, fabsf(uy) + cs);
    atomicMax((int*)&smax[b], __float_as_int(s));
}
"""


# ---------------------------------------------------------------- NVRTC + driver API via ctypes
class _Cuda:
    def __init__(self):
        torch.zeros(1, device="cuda")  # make torch create and bind the primary context
        lib = Path(torch.__file__).parent / "lib"
        os.add_dll_directory(str(lib))
        self.nvrtc = ctypes.CDLL(str(lib / "nvrtc64_120_0.dll"))
        self.cu = ctypes.CDLL("nvcuda.dll")
        ctx = ctypes.c_void_p()
        self._ok(self.cu.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            dev = ctypes.c_int()
            self._ok(self.cu.cuDeviceGet(ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
            self._ok(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "retain")
            self._ok(self.cu.cuCtxSetCurrent(ctx), "set")
        self.cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [ctypes.c_uint, ctypes.c_void_p,
                                                                                      ctypes.c_void_p, ctypes.c_void_p]

    @staticmethod
    def _ok(r, what):
        if r != 0:
            raise RuntimeError(f"CUDA driver error {r} in {what}")

    def compile(self, src, names):
        prog = ctypes.c_void_p()
        r = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"hydro.cu", 0, None, None)
        assert r == 0, r
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=compute_{major}{minor}".encode(), b"--use_fast_math", b"-std=c++14"]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        r = self.nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        n = ctypes.c_size_t()
        self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        self.nvrtc.nvrtcGetProgramLog(prog, log)
        if r != 0:
            raise RuntimeError("NVRTC compile failed:\n" + log.value.decode(errors="replace"))
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n))
        ptx = ctypes.create_string_buffer(n.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx)
        mod = ctypes.c_void_p()
        self._ok(self.cu.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
        fns = {}
        for nm in names:
            f = ctypes.c_void_p()
            self._ok(self.cu.cuModuleGetFunction(ctypes.byref(f), mod, nm.encode()), f"get {nm}")
            fns[nm] = f
        self._mod = mod
        return fns

    def set_shared(self, f, nbytes):
        """Allow a kernel more than 48 KB of dynamic shared memory (attribute 8)."""
        self._ok(self.cu.cuFuncSetAttribute(f, 8, int(nbytes)), "cuFuncSetAttribute")

    def launch(self, f, grid, block, args, shared=0):
        holders = []
        for a in args:
            if a is None:
                holders.append(ctypes.c_void_p(0))
            elif isinstance(a, torch.Tensor):
                holders.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, int):
                holders.append(ctypes.c_int(a))
            else:
                holders.append(ctypes.c_float(a))
        ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders])
        stream = torch.cuda.current_stream().cuda_stream
        self._ok(self.cu.cuLaunchKernel(f, *grid, *block, int(shared), stream, ptrs, None), "cuLaunchKernel")


_CU = None


def _cuda():
    global _CU
    if _CU is None:
        _CU = _Cuda()
        _CU.fns = _CU.compile(SRC, ["predict", "update"])
    return _CU


class CudaSim:
    """Drop-in for hydro_fast.BatchSim: same constructor, advance(), prim(), t, steps."""

    def __init__(self, W0: torch.Tensor, jet: dict, cfl: float = 0.5):
        self.cu = _cuda()
        self.dev = W0.device
        _, B, ny, nx = W0.shape
        self.B, self.ny, self.nx, self.cfl = B, ny, nx, cfl
        U0 = prim2cons(W0).contiguous()
        self.Ub = [U0, U0.clone()]
        # Active window: columns beyond xact are still ambient gas in pressure balance and are skipped.
        # A signal crosses at most cfl cells per step, so a margin of check_every * cfl cells is safe.
        self.p_amb = W0[3, :, :, -1].mean(-1)  # far-side ambient pressure per member
        self.window = True
        self.xact = torch.full((B,), nx - 1, dtype=torch.int32, device=self.dev)
        self.cur = 0
        shp = (V, B, ny + 2, nx + 2)
        self.Wh, self.SX, self.SY = (torch.empty(shp, device=self.dev) for _ in range(3))
        self.jet = {k: torch.as_tensor(v, dtype=torch.float32, device=self.dev).contiguous() for k, v in jet.items()}
        yc = torch.arange(ny, device=self.dev, dtype=torch.float32)
        r = self.jet["r_jet"][:, None]
        yr = (yc[None] - ny / 2) / r
        self.A_in = (0.3 * yc[None] / ny + 0.05 * r / np.pi * (-torch.cos(np.pi * yr) - 1)).contiguous()
        self.t = torch.zeros(B, device=self.dev)
        self.t_stop = torch.full((B,), float("inf"), device=self.dev)
        self.th = torch.zeros(B, device=self.dev)
        self.dv = torch.zeros(B, device=self.dev)
        self.vx = torch.zeros(B, device=self.dev)
        self.vy = torch.zeros(B, device=self.dev)
        self.dt = torch.zeros(B, device=self.dev)
        W = cons2prim(self.Ub[0])
        c = torch.sqrt(GAM * W[3] / W[0])
        self.smax = torch.maximum(W[1].abs() + c, W[2].abs() + c).amax((-1, -2)).contiguous()
        self.graph = None
        self.steps = 0
        self.block = (16, 16, 1)

    @property
    def U(self):
        return self.Ub[self.cur]

    def _step(self):
        j = self.jet
        self.dt.copy_(torch.minimum(self.cfl / self.smax, (self.t_stop - self.t).clamp(min=0)))
        f = torch.exp(-self.dt / j["T_sway"])
        g = torch.sqrt((1 - f * f).clamp(min=0))
        z = torch.randn(2, self.B, device=self.dev)
        self.th.copy_(self.th * f + g * j["sway"] * z[0])
        self.dv.copy_(self.dv * f + g * j["flick"] * z[1])
        v = j["v_j"] * (1 + self.dv)
        self.vx.copy_(v * torch.cos(self.th))
        self.vy.copy_(v * torch.sin(self.th))
        U, Un = self.Ub[self.cur], self.Ub[1 - self.cur]
        bx, by, _ = self.block
        self.cu.launch(self.cu.fns["predict"], ((self.nx + 2 + bx - 1) // bx, (self.ny + 2 + by - 1) // by, self.B), self.block,
                       [U, self.Wh, self.SX, self.SY, self.dt, j["rho_j"], self.vx, self.vy, j["r_jet"], self.A_in,
                        self.xact, self.B, self.ny, self.nx])
        self.smax.zero_()
        self.cu.launch(self.cu.fns["update"], ((self.nx + bx - 1) // bx, (self.ny + by - 1) // by, self.B), self.block,
                       [U, Un, self.Wh, self.SX, self.SY, self.dt, self.smax, self.xact, self.B, self.ny, self.nx])
        self.t.add_(self.dt)
        self.cur = 1 - self.cur

    def capture(self, per_graph: int = 8):
        assert per_graph % 2 == 0, "even, so the ping-pong buffers line up on replay"
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.steps += 2
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(per_graph):
                self._step()
        self.graph, self.per_graph = g, per_graph

    def update_window(self, steps_ahead: int):
        """Set each member's active x limit on the GPU (no sync): last disturbed column + safe margin."""
        if not self.window:
            return
        W = cons2prim(self.U)
        dist = (W[1].abs() + W[2].abs() > 1e-4) | ((W[3] - self.p_amb[:, None, None]).abs() > 1e-4 * self.p_amb[:, None, None])
        col = dist.any(-2)  # (B, nx)
        idx = torch.arange(self.nx, device=self.dev)
        front = torch.where(col, idx[None], torch.zeros_like(idx[None])).amax(-1)
        self.xact.copy_((front + int(steps_ahead * self.cfl) + 6).clamp(max=self.nx - 1).to(torch.int32))

    def advance(self, t_target, check_every: int = 96):
        self.t_stop.copy_(torch.as_tensor(t_target, dtype=torch.float32, device=self.dev).expand(self.B))
        k = 0
        self.update_window(check_every)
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
                self.update_window(check_every)
                if bool((self.t >= self.t_stop - 1e-4).all()):
                    return

    def prim(self):
        return cons2prim(self.U)


def from_scenes(specs, nx, ny, device="cuda", sway_deg=3.0, flick=0.05):
    from pipeline.sim.hydro_fast import batch_from_scenes
    bs = batch_from_scenes(specs, nx, ny, device, sway_deg, flick)
    return CudaSim(cons2prim(bs.U), {k: v.clone() for k, v in bs.jet.items()})


def check():
    from pipeline.sim.hydro_fast import batch_from_scenes
    nx, ny = 384, 192
    specs = [dict(name="oblique", seed=1, r_jet=8.0), dict(name="headon", seed=2, r_jet=8.0)]
    ref = batch_from_scenes(specs, nx, ny, sway_deg=0.0, flick=0.0)
    cs = from_scenes(specs, nx, ny, sway_deg=0.0, flick=0.0)
    for n in (1, 10, 300):
        while ref.steps < n:
            ref._step()
            ref.steps += 1
            cs._step()
            cs.steps += 1
        a, b = ref.prim(), cs.prim()
        d = (a - b).abs() / (a.abs() + 1e-3)
        print(f"{n:4d} steps: t {float(ref.t[0]):.4f} vs {float(cs.t[0]):.4f}; max rel diff {float(d.max()):.1e}, "
              f"99.9% {float(torch.quantile(d.flatten()[::7], 0.999)):.1e}, finite {bool(torch.isfinite(b).all())}")


def bench(nx=768, ny=384, steps=400):
    for B in (1, 4, 8, 16, 32):
        cs = from_scenes([dict(name=["oblique", "headon", "graze", "clumps"][i % 4], seed=i) for i in range(B)], nx, ny)
        cs.capture(8)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps // 8):
            cs.graph.replay()
        torch.cuda.synchronize()
        el = (time.time() - t0) / steps
        print(f"fused, batch {B:2d}: {el * 1000:6.2f} ms/step, {el / B * 1000:6.3f} ms per scene-step, "
              f"x{26.3 / (el / B * 1000):.0f} vs original, finite {bool(torch.isfinite(cs.U).all())}", flush=True)
        del cs
        torch.cuda.empty_cache()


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
