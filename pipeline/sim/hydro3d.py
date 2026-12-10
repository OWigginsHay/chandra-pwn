"""3D gas dynamics on the GPU: a pulsar jet running into dense gas, in fused CUDA kernels.

Same scheme as the 2D solver (pipeline/sim/hydro2d.py, hydro_cuda.py): Euler equations, gamma 5/3,
MUSCL-Hancock with monotonised-central slopes and an HLLC Riemann solver, second order. Variables:
    rho, u, v, w, p    gas
    s                  jet material share (synchrotron emitters)
    c                  cloud material share
Outflow on all faces; a round nozzle on the x = 0 face injects the jet, which sways in two angles
(OU noise) and flickers in speed.

Speed (see JOURNEY.md section 10):
  fused     two kernels per step (predict: primitives, slopes, Hancock half step; update: 6 HLLC
            fluxes and the conservative update) instead of hundreds of small torch operations
  graph     steps recorded once as a CUDA graph and replayed
  batch     several scenes in one array, each with its own time step
  window    columns beyond the disturbed region (still gas in pressure balance) are skipped; a signal
            crosses at most cfl cells a step, so the margin is safe

Known-answer tests (python -m pipeline.sim.hydro3d --test): Sod shock tube along x, y and z against the
exact solution; a spherical blast must stay round (x, y, z profiles agree).

Emission for rendering (emission()):
  synchrotron  s p B^Gamma with B^2 = eps p (tangled field in rough equipartition with the gas)
  thermal      (1 - s) rho^2 T^(1/2) for shocked gas (T above ambient), split into temperature bins
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from pipeline.sim.hydro_cuda import _Cuda

GAM = 5.0 / 3.0
V = 7

SRC = r"""
#define V 7
#define GAM (5.0f/3.0f)
typedef unsigned short half_t;  // IEEE half, converted with PTX (no headers under NVRTC)
__device__ __forceinline__ half_t f2h(float f) { half_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float h2f(half_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }

__device__ __forceinline__ float mc(float l, float c, float r) {
    float dl = c - l, dr = r - c;
    float s = (float)((dl > 0.f) - (dl < 0.f) + (dr > 0.f) - (dr < 0.f));
    return 0.5f * s * fminf(fminf(fabsf(dl), fabsf(dr)) * 2.f, 0.5f * fabsf(dl + dr));
}

struct G { int B, nz, ny, nx; long S; };

__device__ __forceinline__ void prim_at(const float* __restrict__ U, G g, int b, int k, int j, int i,
        const float* __restrict__ jet, float* W) {
    // jet: per member [rho_j, vx, vy, vz, r_jet]
    const float* J = jet + 5 * b;
    if (i < 0 && j >= 0 && j < g.ny && k >= 0 && k < g.nz) {
        float dy = (float)j - 0.5f * g.ny, dz = (float)k - 0.5f * g.nz;
        if (dy * dy + dz * dz < J[4] * J[4]) {
            W[0] = J[0]; W[1] = J[1]; W[2] = J[2]; W[3] = J[3]; W[4] = 1.f / GAM; W[5] = 1.f; W[6] = 0.f;
            return;
        }
    }
    int kk = min(max(k, 0), g.nz - 1), jj = min(max(j, 0), g.ny - 1), ii = min(max(i, 0), g.nx - 1);
    const float* u = U + (((long)b * g.nz + kk) * g.ny + jj) * g.nx + ii;
    float r = fmaxf(u[0], 1e-6f);
    float a = u[g.S] / r, bb = u[2 * g.S] / r, c = u[3 * g.S] / r;
    W[0] = r; W[1] = a; W[2] = bb; W[3] = c;
    W[4] = fmaxf((GAM - 1.f) * (u[4 * g.S] - 0.5f * r * (a * a + bb * bb + c * c)), 1e-8f);
    W[5] = u[5 * g.S] / r; W[6] = u[6 * g.S] / r;
}

extern "C" __global__ void predict(const float* __restrict__ U, float* __restrict__ Wh, half_t* __restrict__ SX,
        half_t* __restrict__ SY, half_t* __restrict__ SZ, const float* __restrict__ dt, const float* __restrict__ jet,
        const int* __restrict__ xact, int B, int nz, int ny, int nx) {
    int NX = nx + 2, NY = ny + 2, NZ = nz + 2;
    int nzb = (NZ + blockDim.z - 1) / blockDim.z;
    int b = blockIdx.z / nzb;
    int ip = blockIdx.x * blockDim.x + threadIdx.x, jp = blockIdx.y * blockDim.y + threadIdx.y;
    int kp = (blockIdx.z % nzb) * blockDim.z + threadIdx.z;
    if (ip >= NX || jp >= NY || kp >= NZ || ip > xact[b] + 2) return;
    int i = ip - 1, j = jp - 1, k = kp - 1;
    G g = {B, nz, ny, nx, (long)B * nz * ny * nx};
    float W[V], A[V], C[V], sx[V], sy[V], sz[V];
    prim_at(U, g, b, k, j, i, jet, W);
    prim_at(U, g, b, k, j, i - 1, jet, A); prim_at(U, g, b, k, j, i + 1, jet, C);
    #pragma unroll
    for (int q = 0; q < V; q++) sx[q] = mc(A[q], W[q], C[q]);
    prim_at(U, g, b, k, j - 1, i, jet, A); prim_at(U, g, b, k, j + 1, i, jet, C);
    #pragma unroll
    for (int q = 0; q < V; q++) sy[q] = mc(A[q], W[q], C[q]);
    prim_at(U, g, b, k - 1, j, i, jet, A); prim_at(U, g, b, k + 1, j, i, jet, C);
    #pragma unroll
    for (int q = 0; q < V; q++) sz[q] = mc(A[q], W[q], C[q]);
    float r = W[0], u = W[1], v = W[2], w = W[3], p = W[4], h = 0.5f * dt[b];
    float d[V];
    d[0] = u * sx[0] + v * sy[0] + w * sz[0] + r * (sx[1] + sy[2] + sz[3]);
    d[1] = u * sx[1] + v * sy[1] + w * sz[1] + sx[4] / r;
    d[2] = u * sx[2] + v * sy[2] + w * sz[2] + sy[4] / r;
    d[3] = u * sx[3] + v * sy[3] + w * sz[3] + sz[4] / r;
    d[4] = u * sx[4] + v * sy[4] + w * sz[4] + GAM * p * (sx[1] + sy[2] + sz[3]);
    d[5] = u * sx[5] + v * sy[5] + w * sz[5];
    d[6] = u * sx[6] + v * sy[6] + w * sz[6];
    long S2 = (long)B * NZ * NY * NX, o = (((long)b * NZ + kp) * NY + jp) * NX + ip;
    #pragma unroll
    for (int q = 0; q < V; q++) {
        float x = W[q] - h * d[q];
        if (q == 0) x = fmaxf(x, 1e-6f);
        if (q == 4) x = fmaxf(x, 1e-8f);
        Wh[q * S2 + o] = x; SX[q * S2 + o] = f2h(sx[q]); SY[q * S2 + o] = f2h(sy[q]); SZ[q * S2 + o] = f2h(sz[q]);
    }
}

__device__ __forceinline__ void face(const float* Wh, const half_t* Sl, long S2, long o, float sgn, float* out) {
    #pragma unroll
    for (int q = 0; q < V; q++) out[q] = Wh[q * S2 + o] + sgn * 0.5f * h2f(Sl[q * S2 + o]);
    out[0] = fmaxf(out[0], 1e-6f); out[4] = fmaxf(out[4], 1e-8f);
}

// HLLC flux along the first velocity component (Toro 2009 ch. 10); variables rho, u, v, w, p, s, c.
__device__ void hllc(const float* WL, const float* WR, float* F) {
    float rL = WL[0], uL = WL[1], pL = WL[4], rR = WR[0], uR = WR[1], pR = WR[4];
    float cL = sqrtf(GAM * pL / rL), cR = sqrtf(GAM * pR / rR);
    float SL = fminf(uL - cL, uR - cR), SR = fmaxf(uL + cL, uR + cR);
    float SM = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR));
    bool left = (SL >= 0.f) || (SM >= 0.f);
    const float* W = left ? WL : WR;
    float r = W[0], u = W[1], v = W[2], w = W[3], p = W[4], S = left ? SL : SR;
    float E = p / (GAM - 1.f) + 0.5f * r * (u * u + v * v + w * w);
    F[0] = r * u; F[1] = r * u * u + p; F[2] = r * u * v; F[3] = r * u * w; F[4] = (E + p) * u;
    F[5] = r * u * W[5]; F[6] = r * u * W[6];
    if ((SL >= 0.f) || (SM < 0.f && SR <= 0.f)) return;
    float f = r * (S - u) / (S - SM);
    F[0] += S * (f - r);
    F[1] += S * (f * SM - r * u);
    F[2] += S * (f * v - r * v);
    F[3] += S * (f * w - r * w);
    F[4] += S * (f * (E / r + (SM - u) * (SM + p / (r * (S - u)))) - E);
    F[5] += S * (f - r) * W[5];
    F[6] += S * (f - r) * W[6];
}

__device__ __forceinline__ void sw(float* a, int q) { float t = a[1]; a[1] = a[q]; a[q] = t; }

extern "C" __global__ void update(const float* __restrict__ U, float* __restrict__ Un, const float* __restrict__ Wh,
        const half_t* __restrict__ SX, const half_t* __restrict__ SY, const half_t* __restrict__ SZ,
        const float* __restrict__ dt, float* __restrict__ smax, const int* __restrict__ xact,
        int B, int nz, int ny, int nx) {
    int nzb = (nz + blockDim.z - 1) / blockDim.z;
    int b = blockIdx.z / nzb;
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = (blockIdx.z % nzb) * blockDim.z + threadIdx.z;
    bool live = !(i >= nx || j >= ny || k >= nz || i > xact[b]);
    float s = 0.f;
    if (live) {
    int NX = nx + 2, NY = ny + 2, NZ = nz + 2;
    long S2 = (long)B * NZ * NY * NX;
    long c = (((long)b * NZ + k + 1) * NY + j + 1) * NX + i + 1;
    long sxo = 1, syo = NX, szo = (long)NX * NY;
    float L[V], R[V], Fm[V], Fp[V], acc[V];
    #pragma unroll
    for (int q = 0; q < V; q++) acc[q] = 0.f;
    // x faces
    face(Wh, SX, S2, c - sxo, 1.f, L); face(Wh, SX, S2, c, -1.f, R); hllc(L, R, Fm);
    face(Wh, SX, S2, c, 1.f, L); face(Wh, SX, S2, c + sxo, -1.f, R); hllc(L, R, Fp);
    #pragma unroll
    for (int q = 0; q < V; q++) acc[q] += Fp[q] - Fm[q];
    // y faces: swap u and v
    face(Wh, SY, S2, c - syo, 1.f, L); face(Wh, SY, S2, c, -1.f, R); sw(L, 2); sw(R, 2); hllc(L, R, Fm); sw(Fm, 2);
    face(Wh, SY, S2, c, 1.f, L); face(Wh, SY, S2, c + syo, -1.f, R); sw(L, 2); sw(R, 2); hllc(L, R, Fp); sw(Fp, 2);
    #pragma unroll
    for (int q = 0; q < V; q++) acc[q] += Fp[q] - Fm[q];
    // z faces: swap u and w
    face(Wh, SZ, S2, c - szo, 1.f, L); face(Wh, SZ, S2, c, -1.f, R); sw(L, 3); sw(R, 3); hllc(L, R, Fm); sw(Fm, 3);
    face(Wh, SZ, S2, c, 1.f, L); face(Wh, SZ, S2, c + szo, -1.f, R); sw(L, 3); sw(R, 3); hllc(L, R, Fp); sw(Fp, 3);
    #pragma unroll
    for (int q = 0; q < V; q++) acc[q] += Fp[q] - Fm[q];
    long S = (long)B * nz * ny * nx, o = (((long)b * nz + k) * ny + j) * nx + i;
    float d = dt[b], un[V];
    #pragma unroll
    for (int q = 0; q < V; q++) { un[q] = U[q * S + o] - d * acc[q]; Un[q * S + o] = un[q]; }
    float r = fmaxf(un[0], 1e-6f), a = un[1] / r, bb = un[2] / r, cc = un[3] / r;
    float p = fmaxf((GAM - 1.f) * (un[4] - 0.5f * r * (a * a + bb * bb + cc * cc)), 1e-8f);
    float cs = sqrtf(GAM * p / r);
    s = fmaxf(fmaxf(fabsf(a), fabsf(bb)), fabsf(cc)) + cs;
    }
    // One atomic per warp: reduce the signal speed across the 32 lanes first (all lanes share b).
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffff, s, m));
    if ((threadIdx.x & 31) == 0 && s > 0.f) atomicMax((int*)&smax[b], __float_as_int(s));
}
"""


def prim2cons(W):
    rho = W[0]
    E = W[4] / (GAM - 1) + 0.5 * rho * (W[1] ** 2 + W[2] ** 2 + W[3] ** 2)
    return torch.stack([rho, rho * W[1], rho * W[2], rho * W[3], E, rho * W[5], rho * W[6]])


def cons2prim(U):
    rho = U[0].clamp(min=1e-6)
    u, v, w = U[1] / rho, U[2] / rho, U[3] / rho
    p = ((GAM - 1) * (U[4] - 0.5 * rho * (u * u + v * v + w * w))).clamp(min=1e-8)
    return torch.stack([rho, u, v, w, p, U[5] / rho, U[6] / rho])


_CU3 = None


def _cuda():
    global _CU3
    if _CU3 is None:
        _CU3 = _Cuda()
        _CU3.fns = _CU3.compile(SRC, ["predict", "update"])
    return _CU3


class Sim3D:
    """W0: primitive state (7, B, nz, ny, nx). jet: per-member (B,) rho_j, v_j, r_jet, sway (rad),
    flick, T_sway. Nozzle centred on the x = 0 face."""

    def __init__(self, W0, jet, cfl=0.4, block=(32, 4, 4)):
        self.cu = _cuda()
        self.dev = W0.device
        _, B, nz, ny, nx = W0.shape
        self.B, self.nz, self.ny, self.nx, self.cfl, self.block = B, nz, ny, nx, cfl, block
        U0 = prim2cons(W0).contiguous()
        self.Ub = [U0, U0.clone()]
        self.cur = 0
        shp = (V, B, nz + 2, ny + 2, nx + 2)
        self.Wh = torch.empty(shp, device=self.dev)
        # Slopes in half precision: ~37% fewer bytes through memory; limited slopes need no more digits.
        self.SX, self.SY, self.SZ = (torch.empty(shp, dtype=torch.float16, device=self.dev) for _ in range(3))
        self.jet = {k: torch.as_tensor(v, dtype=torch.float32, device=self.dev) for k, v in jet.items()}
        self.jbuf = torch.zeros((B, 5), device=self.dev)  # rho_j, vx, vy, vz, r_jet for the kernel
        self.jbuf[:, 0] = self.jet["rho_j"]
        self.jbuf[:, 4] = self.jet["r_jet"]
        self.th = torch.zeros((2, B), device=self.dev)
        self.dv = torch.zeros(B, device=self.dev)
        self.t = torch.zeros(B, device=self.dev)
        self.t_stop = torch.full((B,), float("inf"), device=self.dev)
        self.dt = torch.zeros(B, device=self.dev)
        W = cons2prim(U0)
        cs = torch.sqrt(GAM * W[4] / W[0])
        self.smax = (W[1:4].abs().amax(0) + cs).amax((-1, -2, -3)).contiguous()
        self.p_amb = W[4, :, :, :, -1].mean((-1, -2))
        self.window = True
        self.xact = torch.full((B,), nx - 1, dtype=torch.int32, device=self.dev)
        self.graph, self.steps = None, 0

    @property
    def U(self):
        return self.Ub[self.cur]

    def _step(self):
        j = self.jet
        self.dt.copy_(torch.minimum(self.cfl / self.smax, (self.t_stop - self.t).clamp(min=0)))
        f = torch.exp(-self.dt / j["T_sway"])
        gg = torch.sqrt((1 - f * f).clamp(min=0))
        z = torch.randn(3, self.B, device=self.dev)
        self.th.copy_(self.th * f + gg * j["sway"] * z[:2])
        self.dv.copy_(self.dv * f + gg * j["flick"] * z[2])
        v = j["v_j"] * (1 + self.dv)
        self.jbuf[:, 1] = v * torch.cos(self.th[0]) * torch.cos(self.th[1])
        self.jbuf[:, 2] = v * torch.sin(self.th[0])
        self.jbuf[:, 3] = v * torch.cos(self.th[0]) * torch.sin(self.th[1])
        U, Un = self.Ub[self.cur], self.Ub[1 - self.cur]
        bx, by, bz = self.block
        g1 = ((self.nx + 2 + bx - 1) // bx, (self.ny + 2 + by - 1) // by, ((self.nz + 2 + bz - 1) // bz) * self.B)
        self.cu.launch(self.cu.fns["predict"], g1, self.block,
                       [U, self.Wh, self.SX, self.SY, self.SZ, self.dt, self.jbuf, self.xact,
                        self.B, self.nz, self.ny, self.nx])
        self.smax.zero_()
        g2 = ((self.nx + bx - 1) // bx, (self.ny + by - 1) // by, ((self.nz + bz - 1) // bz) * self.B)
        self.cu.launch(self.cu.fns["update"], g2, self.block,
                       [U, Un, self.Wh, self.SX, self.SY, self.SZ, self.dt, self.smax, self.xact,
                        self.B, self.nz, self.ny, self.nx])
        self.t.add_(self.dt)
        self.cur = 1 - self.cur

    def capture(self, per_graph=8):
        assert per_graph % 2 == 0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.steps += 2
        g = torch.cuda.CUDAGraph()
        # thread_local: another thread (make.py renders the previous sky's epochs while this one builds) may
        # launch GPU work during the capture; the default "global" mode would fail it.
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            for _ in range(per_graph):
                self._step()
        self.graph, self.per_graph = g, per_graph

    def update_window(self, steps_ahead):
        if not self.window:
            return
        W = cons2prim(self.U)
        pa = self.p_amb.view(-1, 1, 1, 1)
        dist = (W[1:4].abs().sum(0) > 1e-4) | ((W[4] - pa).abs() > 1e-4 * pa)
        col = dist.any(-2).any(-2)  # (B, nx)
        idx = torch.arange(self.nx, device=self.dev)
        front = torch.where(col, idx[None], torch.zeros_like(idx[None])).amax(-1)
        self.xact.copy_((front + int(steps_ahead * self.cfl) + 6).clamp(max=self.nx - 1).to(torch.int32))

    def advance(self, t_target, check_every=96):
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


# ---------------------------------------------------------------- scenes
def grf3(gen, shape, slope=11 / 3, kmin=3.0, device="cuda"):
    """Gaussian random field on a 3D grid (nz, ny, nx), P(k) ~ k^-slope, zero mean, unit spread."""
    nz, ny, nx = shape
    kz = torch.fft.fftfreq(nz, device=device) * nz
    ky = torch.fft.fftfreq(ny, device=device) * ny
    kx = torch.fft.rfftfreq(nx, device=device) * nx * ny / nx
    kk = torch.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2)
    amp = torch.where(kk >= kmin, kk.clamp(min=1e-9) ** (-(slope + 2) / 2), torch.zeros_like(kk))
    noise = torch.complex(torch.randn(kk.shape, generator=gen, device=device),
                          torch.randn(kk.shape, generator=gen, device=device))
    f = torch.fft.irfftn(noise * amp, s=shape)
    return (f - f.mean()) / f.std()


SCENES = {
    "headon": dict(angle=0.0, dist=0.55, chi=30.0),
    "oblique": dict(angle=40.0, dist=0.5, chi=30.0),
    "graze": dict(angle=65.0, dist=0.45, chi=30.0),
    "clumps": dict(angle=None, dist=0.5, chi=60.0),
}


def build(specs, nx=256, ny=128, nz=128, device="cuda"):
    """specs: dicts with name, seed and optional eta (jet/gas density), mach, r_jet (cells)."""
    Ws, jet = [], {k: [] for k in ("rho_j", "v_j", "r_jet", "sway", "flick", "T_sway")}
    zz, yy, xx = torch.meshgrid(torch.arange(nz, device=device, dtype=torch.float32),
                                torch.arange(ny, device=device, dtype=torch.float32),
                                torch.arange(nx, device=device, dtype=torch.float32), indexing="ij")
    for sp in specs:
        g = torch.Generator(device=device).manual_seed(int(sp["seed"]) * 7919 + sum(map(ord, sp["name"])))
        sc = SCENES[sp["name"]]
        eta, mach = sp.get("eta", 0.05), sp.get("mach", 5.0)
        r_jet = sp.get("r_jet", ny / 24)
        rho = torch.exp(0.25 * grf3(g, (nz, ny, nx), device=device))
        x0 = sc["dist"] * nx
        if sc["angle"] == "free":
            cloud = torch.zeros_like(rho)  # free jet: no dense gas, just the rough nebula
        elif sc["angle"] is not None:
            a = np.radians(sc["angle"])
            phi = float(torch.rand(1, generator=g, device=device)) * 2 * np.pi  # which way the face tilts
            n = (np.cos(a), np.sin(a) * np.cos(phi), np.sin(a) * np.sin(phi))
            d = (xx - x0) * n[0] + (yy - ny / 2) * n[1] + (zz - nz / 2) * n[2]
            d = d + 0.05 * nx * grf3(g, (nz, ny, nx), slope=3.0, kmin=4.0, device=device)
            cloud = torch.sigmoid(d / 2.0)
        else:
            cloud = torch.zeros_like(rho)
            K = int(12 + 8 * float(torch.rand(1, generator=g, device=device)))
            rough = torch.exp(0.3 * grf3(g, (nz, ny, nx), 3.0, 6.0, device=device))
            for _ in range(K):
                u = torch.rand(4, generator=g, device=device)
                cx = x0 + (0.9 * nx - x0) * float(u[0])
                cy = ny / 2 + ny / 5 * float(torch.randn(1, generator=g, device=device))
                cz = nz / 2 + nz / 5 * float(torch.randn(1, generator=g, device=device))
                rc = (0.02 + 0.04 * float(u[3])) * nx
                dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) * rough
                cloud = torch.maximum(cloud, torch.sigmoid((rc - dist) / 1.5))
        chi = sc["chi"] * torch.exp(0.4 * grf3(g, (nz, ny, nx), 3.0, 5.0, device=device))
        rho = rho * (1 + (chi - 1) * cloud)
        if sp.get("env") is not None:
            # The nebula's own edge (pipeline/sim/nebflow.py): dense ejecta past the contact discontinuity.
            ej, chi_e = sp["env"]
            rho = rho * (1 + (chi_e - 1) * ej)
            cloud = torch.maximum(cloud, ej)
        zero = torch.zeros_like(rho)
        c_j = 1 / np.sqrt(eta)
        v_j = mach * c_j
        vx, s_j = zero.clone(), zero.clone()
        ch = sp.get("channel", 0.0)
        if ch > 0:
            # Start with the jet already running through its own channel out to ch * nx (stopping short of
            # any cloud): a jet that has been on for centuries has long since cleared its path, so drilling
            # it from scratch only spends steps on a start-up transient we never look at.
            r2 = (yy - ny / 2) ** 2 + (zz - nz / 2) ** 2
            inside = (r2 < r_jet ** 2) & (xx < ch * nx) & (cloud < 0.05)
            rho = torch.where(inside, torch.full_like(rho, eta), rho)
            vx = torch.where(inside, torch.full_like(rho, v_j), vx)
            s_j = inside.float()
        Ws.append(torch.stack([rho, vx, zero, zero, torch.full_like(rho, 1 / GAM), s_j, cloud]))
        for k, v in (("rho_j", eta), ("v_j", v_j), ("r_jet", r_jet), ("sway", np.radians(sp.get("sway_deg", 3.0))),
                     ("flick", sp.get("flick", 0.05)), ("T_sway", sp.get("T_sway_x", 0.3) * nx / v_j)):
            jet[k].append(v)
    return Sim3D(torch.stack(Ws, 1), jet)


def emission(W, eps=0.01, gamma_ph=1.7, kT_scale=0.4, kT_bins=(0.3, 0.6, 1.0, 1.6, 2.5, 4.0)):
    """Synchrotron cube and thermal cubes per temperature bin for one member, W (7, nz, ny, nx).
    Returns sync (nz, ny, nx) and therm (nbins, nz, ny, nx); bin centres in keV via kT_scale."""
    rho, p, s = W[0], W[4], W[5].clamp(0, 1)
    T = p / rho
    sync = s * p * (eps * p) ** (gamma_ph / 2)
    th = (1 - s) * rho ** 2 * torch.sqrt(T) * torch.clamp(T - 1.0, 0, 1)
    kT = T * kT_scale
    edges = torch.tensor([0.0] + [np.sqrt(a * b) for a, b in zip(kT_bins[:-1], kT_bins[1:])] + [1e9], device=W.device)
    idx = torch.bucketize(kT, edges) - 1
    therm = torch.stack([th * (idx == k) for k in range(len(kT_bins))])
    return sync, therm


# ---------------------------------------------------------------- tests
def sod_exact_rho(x, t, x0=0.5):
    from pipeline.sim.hydro2d import sod_exact
    return sod_exact(x, t, x0)


def test(device="cuda"):
    ok = True
    n = 200
    for axis in ("x", "y", "z"):
        shape = {"x": (4, 4, n), "y": (4, n, 4), "z": (n, 4, 4)}[axis]
        c = (torch.arange(n, device=device) + 0.5) / n
        left = {"x": c[None, None, :], "y": c[None, :, None], "z": c[:, None, None]}[axis].expand(shape) < 0.5
        W = torch.zeros((V, 1) + shape, device=device)
        W[0, 0] = torch.where(left, 1.0, 0.125)
        W[4, 0] = torch.where(left, 1.0, 0.1)
        sim = Sim3D(W, dict(rho_j=[1.0], v_j=[0.0], r_jet=[0.0], sway=[0.0], flick=[0.0], T_sway=[1.0]), cfl=0.3)
        sim.window = False
        while float(sim.t[0]) < 0.15 * n:
            sim._step()
        rho = sim.prim()[0, 0]
        prof = {"x": rho[2, 2, :], "y": rho[2, :, 2], "z": rho[:, 2, 2]}[axis].cpu().numpy()
        err = np.abs(prof - sod_exact_rho(c.cpu().numpy(), float(sim.t[0]) / n)).mean()
        print(f"Sod along {axis}: L1 density error {err:.4f} ({'pass' if err < 0.01 else 'FAIL'})")
        ok &= err < 0.01
    # Spherical blast: must stay round.
    m = 64
    W = torch.zeros((V, 1, m, m, m), device=device)
    W[0] = 1.0
    zz, yy, xx = torch.meshgrid(*(torch.arange(m, device=device, dtype=torch.float32) - m / 2 + 0.5,) * 3, indexing="ij")
    W[4, 0] = torch.where(xx ** 2 + yy ** 2 + zz ** 2 < 25, 10.0, 0.1)
    sim = Sim3D(W, dict(rho_j=[1.0], v_j=[0.0], r_jet=[0.0], sway=[0.0], flick=[0.0], T_sway=[1.0]), cfl=0.3)
    sim.window = False
    while float(sim.t[0]) < 6.0:
        sim._step()
    rho = sim.prim()[0, 0]
    h = m // 2
    px, py, pz = rho[h, h, h:], rho[h, h:, h], rho[h:, h, h]
    asym = float(torch.maximum((px - py).abs().max(), (px - pz).abs().max()) / rho.max())
    print(f"spherical blast: x/y/z profile mismatch {asym:.2e} of peak ({'pass' if asym < 1e-3 else 'FAIL'})")
    ok &= asym < 1e-3
    return ok


def bench(shapes=((128, 128, 256), (192, 192, 384)), steps=40):
    for (nz, ny, nx) in shapes:
        for B in (1, 2, 4):
            try:
                sim = build([dict(name=["oblique", "headon", "graze", "clumps"][i % 4], seed=i) for i in range(B)], nx, ny, nz)
            except RuntimeError as e:
                print(f"{nx}x{ny}x{nz} batch {B}: {e}")
                break
            sim.window = False
            sim.capture(8)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(steps // 8):
                sim.graph.replay()
            torch.cuda.synchronize()
            el = (time.time() - t0) / steps
            cells = nx * ny * nz
            print(f"{nx}x{ny}x{nz} batch {B}: {el * 1000:7.2f} ms/step, {el / B / cells * 1e9:5.2f} ns per cell-step, "
                  f"finite {bool(torch.isfinite(sim.U).all())}", flush=True)
            del sim
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.test:
        raise SystemExit(0 if test() else 1)
    if a.bench:
        bench()


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- rendering and example movies
KT_BINS = (0.3, 0.6, 1.0, 1.6, 2.5, 4.0)


def rotation(yaw_deg, pitch_deg):
    """Viewing rotation: turn the box by yaw about its y axis, then pitch about x."""
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


def project(cubes, R, scale=1.0):
    """Sum cubes (C, nz, ny, nx) along the line of sight after rotating by R. Optically thin X-rays: the
    image is just the line-of-sight integral. Returns (C, ny, nx)."""
    C, nz, ny, nx = cubes.shape
    th = torch.zeros((1, 3, 4), device=cubes.device)
    th[0, :, :3] = torch.tensor(R.T * scale, dtype=torch.float32)
    # Keep the box's aspect: normalised coords span -1..1 on each axis, so correct by the box sides.
    sides = torch.tensor([nx, ny, nz], dtype=torch.float32, device=cubes.device)
    th[0, :, :3] = th[0, :, :3] * (sides.max() / sides)[:, None] * (sides / sides.max())[None, :]
    grid = torch.nn.functional.affine_grid(th, (1, C, nz, ny, nx), align_corners=False)
    out = torch.nn.functional.grid_sample(cubes[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out[0].sum(1)


def colour(sync, therm, norms=None):
    """Chandra-like colour: synchrotron white-blue, thermal bins red to yellow by temperature."""
    dev = sync.device
    shp = torch.tensor([0.8, 0.95, 1.0], device=dev)
    E = torch.tensor([0.8, 1.6, 4.0], device=dev)
    kT = torch.tensor(KT_BINS, device=dev)
    tc = torch.exp(-E[None, :] / kT[:, None]) * torch.tensor([0.7, 0.4, 1.8], device=dev)
    tc = tc / tc.amax(1, keepdim=True)  # (bins, 3)
    th = (therm[:, None] * tc[:, :, None, None]).sum(0)
    if norms is None:
        v = sync[sync > sync.max() * 1e-4]
        sn = float(torch.quantile(v[:: max(1, len(v) // 100000)], 0.995)) if len(v) else 1.0
        t = th.sum(0)
        h = t[t > t.max() * 1e-4]
        tn = float(torch.quantile(h[:: max(1, len(h) // 100000)], 0.995)) if len(h) else 1.0
        norms = (sn, tn)
    img = shp[:, None, None] * sync[None] / norms[0] + th / norms[1]
    img = (torch.asinh(6 * img) / np.arcsinh(6)).clamp(0, 1)
    return (img * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(), norms


def examples(specs, out_dir, nx=256, ny=128, nz=128, frames=60, views=((0, 0), (35, 25)), cfl=0.4):
    """Run scenes as one batch; write per scene an MP4 with the side view, an oblique view and a density
    slice. Prints timing."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sim = build(specs, nx, ny, nz)
    sim.cfl = cfl
    eta = sim.jet["rho_j"].cpu().numpy()
    vj = sim.jet["v_j"].cpu().numpy()
    t_end = 1.4 * nx / (vj / (1 + 1 / np.sqrt(eta)))
    sim.capture(8)
    tm = dict(setup=time.time() - t0, solve=0.0, render=0.0)
    Rs = [rotation(*v) for v in views]
    vids = [[] for _ in specs]
    norms = [[None] * len(views) for _ in specs]
    for f in range(1, frames + 1):
        ta = time.time()
        sim.advance(t_end * f / frames)
        torch.cuda.synchronize()
        tm["solve"] += time.time() - ta
        ta = time.time()
        W = sim.prim()
        for b in range(len(specs)):
            sync, therm = emission(W[:, b], kT_bins=KT_BINS)
            cubes = torch.cat([sync[None], therm])
            tiles = []
            for v, R in enumerate(Rs):
                pr = project(cubes, R)
                renorm = norms[b][v] is None or f == frames // 2
                img, nn = colour(pr[0], pr[1:], None if renorm else norms[b][v])
                norms[b][v] = nn
                tiles.append(img)
            d = torch.log10(W[0, b, nz // 2])
            d = ((d - d.min()) / (d.max() - d.min() + 1e-9) * 255).to(torch.uint8).cpu().numpy()
            tiles.append(np.repeat(d[..., None], 3, 2))
            vids[b].append(np.concatenate(tiles, 0))
        tm["render"] += time.time() - ta
        if f % 10 == 0:
            print(f"frame {f}/{frames}, {sim.steps} steps, {time.time() - t0:.0f}s", flush=True)
    ff = shutil.which("ffmpeg")
    for b, sp in enumerate(specs):
        nm = out_dir / (f"jet3d-{sp['name']}-s{sp['seed']}" + ("" if "eta" not in sp else f"-eta{sp['eta']:g}"))
        nm = Path(str(nm))
        Image.fromarray(vids[b][-1]).save(str(nm) + "-last.png")
        Path(str(nm) + ".json").write_text(json.dumps(dict(sp, nx=nx, ny=ny, nz=nz, t_end=float(t_end[b]), views=views)))
        if ff:
            h, w, _ = vids[b][0].shape
            pr = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                   "-r", "15", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", str(nm) + ".mp4"], stdin=subprocess.PIPE)
            for fr in vids[b]:
                pr.stdin.write(fr.tobytes())
            pr.stdin.close()
            pr.wait()
        print(nm, flush=True)
    print(f"{len(specs)} scenes {nx}x{ny}x{nz}: {time.time() - t0:.0f}s total, {sim.steps} steps; " +
          ", ".join(f"{k} {v:.1f}s" for k, v in tm.items()), flush=True)
    return sim
