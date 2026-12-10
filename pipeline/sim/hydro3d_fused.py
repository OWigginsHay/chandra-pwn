"""One fused CUDA kernel per time step for the 3D jet solver (pipeline/sim/hydro3d.py).

Same scheme, same answers (MUSCL-Hancock, MC slopes, HLLC, half-precision slopes), different memory use.
The two-kernel solver writes the half-step state and three slope arrays to GPU memory and reads them
back: about 250 bytes per cell per step, which sets its speed (0.38 ns per cell-step on an RTX 3090,
~70% of the memory limit). Here each thread block owns a TX x TY tile in x and y and marches through
a run of z planes, keeping everything it needs in on-chip shared memory:
    gas state      3 planes (z-1, z, z+1) with a 2-cell rim, for slopes
    half step      2 planes with a 1-cell rim: state and x, y slopes; z slopes for the tile only
    face fluxes    one plane of x (then y) fluxes, each computed once and used by both cells
The z flux through the top of a cell is kept in registers and reused as the bottom flux of the cell
above. Only the old state is read and the new state written: ~56 bytes per cell per step, plus rim
re-reads that mostly hit the L2 cache.

Blocks start each z run with two extra planes (the run's lower rim), so runs of KZ planes cost
(KZ + 3) / KZ of the ideal; KZ splits the work into enough blocks to fill the GPU.
"""
from __future__ import annotations

import torch

from pipeline.sim import hydro3d as h3

HLLC_R = r"""
// HLLC as in hydro3d.hllc, but the upwind state is chosen value by value: picking it through a pointer
// (left ? WL : WR) forces both face states out of registers into slow local memory.
__device__ __forceinline__ void hllc_r(const float* WL, const float* WR, float* F) {
    float rL = WL[0], uL = WL[1], pL = WL[4], rR = WR[0], uR = WR[1], pR = WR[4];
    float cL = sqrtf(GAM * pL / rL), cR = sqrtf(GAM * pR / rR);
    float SL = fminf(uL - cL, uR - cR), SR = fmaxf(uL + cL, uR + cR);
    float SM = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR));
    bool left = (SL >= 0.f) || (SM >= 0.f);
    float r = left ? rL : rR, u = left ? uL : uR, v = left ? WL[2] : WR[2], w = left ? WL[3] : WR[3];
    float p = left ? pL : pR, s5 = left ? WL[5] : WR[5], s6 = left ? WL[6] : WR[6], S = left ? SL : SR;
    float E = p / (GAM - 1.f) + 0.5f * r * (u * u + v * v + w * w);
    F[0] = r * u; F[1] = r * u * u + p; F[2] = r * u * v; F[3] = r * u * w; F[4] = (E + p) * u;
    F[5] = r * u * s5; F[6] = r * u * s6;
    if ((SL >= 0.f) || (SM < 0.f && SR <= 0.f)) return;
    float f = r * (S - u) / (S - SM);
    F[0] += S * (f - r);
    F[1] += S * (f * SM - r * u);
    F[2] += S * (f * v - r * v);
    F[3] += S * (f * w - r * w);
    F[4] += S * (f * (E / r + (SM - u) * (SM + p / (r * (S - u)))) - E);
    F[5] += S * (f - r) * s5;
    F[6] += S * (f - r) * s6;
}

"""

FUSED = r"""
#define WX (TX + 4)
#define WY (TY + 4)
#define PX (TX + 2)
#define PY (TY + 2)
#define NW (WX * WY)
#define NP (PX * PY)
#define NI (TX * TY)
#define NF ((TX + 1) * TY > TX * (TY + 1) ? (TX + 1) * TY : TX * (TY + 1))

__device__ __forceinline__ int wslot(int k) { return (k + 3) % 3; }
__device__ __forceinline__ int pslot(int k) { return (k + 2) & 1; }

extern "C" __global__ void __launch_bounds__(NT) fused(const float* __restrict__ U, float* __restrict__ Un,
        const float* __restrict__ dt, const float* __restrict__ jet, float* __restrict__ smax,
        const int* __restrict__ act, int B, int nz, int ny, int nx, int KZ, int nzc) {
    extern __shared__ float sm[];
    float* Ws = sm;                                   // [3][V][NW]
    float* Whs = Ws + 3 * V * NW;                     // [2][V][NP]
    half_t* SXs = (half_t*)(Whs + 2 * V * NP);        // [2][V][NP]
    half_t* SYs = SXs + 2 * V * NP;                   // [2][V][NP]
    half_t* SZs = SYs + 2 * V * NP;                   // [2][V][NI]
    float* Fs = (float*)(SZs + 2 * V * NI);            // [V][NF]

    const int b = blockIdx.z / nzc, kz0 = (blockIdx.z % nzc) * KZ;
    const int kz1 = min(kz0 + KZ, nz);
    const int x0 = blockIdx.x * TX, y0 = blockIdx.y * TY;
    if (!act[(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x]) return;  // still gas: skip the tile
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;  // threads past NI only help load and predict
    const bool own = tid < NI;
    G g = {B, nz, ny, nx, (long)B * nz * ny * nx};
    const float h = 0.5f * dt[b], d = dt[b];

    // Load the gas state of plane k (2-cell rim) into its slot.
    auto loadW = [&](int k) {
        float* Wk = Ws + wslot(k) * V * NW;
        for (int idx = tid; idx < NW; idx += NT) {
            int ii = idx % WX, jj = idx / WX;
            float w[V];
            prim_at(U, g, b, k, y0 - 2 + jj, x0 - 2 + ii, jet, w);
            #pragma unroll
            for (int q = 0; q < V; q++) Wk[q * NW + idx] = w[q];
        }
    };
    // Half step for plane k (1-cell rim), from gas planes k-1, k, k+1.
    auto pred = [&](int k) {
        const float* Wm = Ws + wslot(k - 1) * V * NW;
        const float* Wc = Ws + wslot(k) * V * NW;
        const float* Wp = Ws + wslot(k + 1) * V * NW;
        float* Wh = Whs + pslot(k) * V * NP;
        half_t* SX = SXs + pslot(k) * V * NP;
        half_t* SY = SYs + pslot(k) * V * NP;
        half_t* SZ = SZs + pslot(k) * V * NI;
        for (int idx = tid; idx < NP; idx += NT) {
            int ii = idx % PX, jj = idx / PX;
            int c = (jj + 1) * WX + ii + 1;
            float W[V], sx[V], sy[V], sz[V];
            #pragma unroll
            for (int q = 0; q < V; q++) {
                const float* a = Wc + q * NW;
                W[q] = a[c];
                sx[q] = mc(a[c - 1], W[q], a[c + 1]);
                sy[q] = mc(a[c - WX], W[q], a[c + WX]);
                sz[q] = mc(Wm[q * NW + c], W[q], Wp[q * NW + c]);
            }
            float r = W[0], u = W[1], v = W[2], w = W[3], p = W[4];
            float dd[V];
            dd[0] = u * sx[0] + v * sy[0] + w * sz[0] + r * (sx[1] + sy[2] + sz[3]);
            dd[1] = u * sx[1] + v * sy[1] + w * sz[1] + sx[4] / r;
            dd[2] = u * sx[2] + v * sy[2] + w * sz[2] + sy[4] / r;
            dd[3] = u * sx[3] + v * sy[3] + w * sz[3] + sz[4] / r;
            dd[4] = u * sx[4] + v * sy[4] + w * sz[4] + GAM * p * (sx[1] + sy[2] + sz[3]);
            dd[5] = u * sx[5] + v * sy[5] + w * sz[5];
            dd[6] = u * sx[6] + v * sy[6] + w * sz[6];
            bool in = ii >= 1 && ii <= TX && jj >= 1 && jj <= TY;
            int ci = (jj - 1) * TX + ii - 1;
            #pragma unroll
            for (int q = 0; q < V; q++) {
                float x = W[q] - h * dd[q];
                if (q == 0) x = fmaxf(x, 1e-6f);
                if (q == 4) x = fmaxf(x, 1e-8f);
                Wh[q * NP + idx] = x; SX[q * NP + idx] = f2h(sx[q]); SY[q * NP + idx] = f2h(sy[q]);
                if (in) SZ[q * NI + ci] = f2h(sz[q]);
            }
        }
    };
    // z flux through the top face of the tile cell (tx, ty) in plane k: plane k below, k+1 above.
    auto zflux = [&](int k, float* F) {
        int pc = (ty + 1) * PX + tx + 1;
        const float* Wl = Whs + pslot(k) * V * NP; const half_t* Sl = SZs + pslot(k) * V * NI;
        const float* Wr = Whs + pslot(k + 1) * V * NP; const half_t* Sr = SZs + pslot(k + 1) * V * NI;
        float L[V], R[V];
        #pragma unroll
        for (int q = 0; q < V; q++) {
            L[q] = Wl[q * NP + pc] + 0.5f * h2f(Sl[q * NI + tid]);
            R[q] = Wr[q * NP + pc] - 0.5f * h2f(Sr[q * NI + tid]);
        }
        L[0] = fmaxf(L[0], 1e-6f); L[4] = fmaxf(L[4], 1e-8f); R[0] = fmaxf(R[0], 1e-6f); R[4] = fmaxf(R[4], 1e-8f);
        sw(L, 3); sw(R, 3); hllc_r(L, R, F); sw(F, 3);
    };

    // Prologue: gas planes kz0-2 .. kz0+1, half steps kz0-1 and kz0, and the flux into the run's bottom.
    loadW(kz0 - 2); loadW(kz0 - 1); loadW(kz0);
    __syncthreads();
    pred(kz0 - 1);
    __syncthreads();
    loadW(kz0 + 1);
    __syncthreads();
    pred(kz0);
    __syncthreads();
    float Fzm[V], Fzp[V];
    if (own) zflux(kz0 - 1, Fzm);
    float smx = 0.f;
    const int i = x0 + tx, j = y0 + ty;

    for (int k = kz0; k < kz1; k++) {
        // Half step for plane k+1 (gas plane k+2 replaces k-1, half step k+1 replaces k-1).
        loadW(k + 2);
        __syncthreads();
        pred(k + 1);
        __syncthreads();
        float acc[V];
        if (own) {
            zflux(k, Fzp);
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] = Fzp[q] - Fzm[q];
        }
        const float* Wh = Whs + pslot(k) * V * NP;
        const half_t* SX = SXs + pslot(k) * V * NP;
        const half_t* SY = SYs + pslot(k) * V * NP;
        // x faces: face fi sits left of tile column fi (fi = 0..TX), rows 0..TY-1.
        for (int idx = tid; idx < (TX + 1) * TY; idx += NT) {
            int fi = idx % (TX + 1), fj = idx / (TX + 1);
            int pl = (fj + 1) * PX + fi, pr = pl + 1;
            float L[V], R[V], F[V];
            #pragma unroll
            for (int q = 0; q < V; q++) {
                L[q] = Wh[q * NP + pl] + 0.5f * h2f(SX[q * NP + pl]);
                R[q] = Wh[q * NP + pr] - 0.5f * h2f(SX[q * NP + pr]);
            }
            L[0] = fmaxf(L[0], 1e-6f); L[4] = fmaxf(L[4], 1e-8f); R[0] = fmaxf(R[0], 1e-6f); R[4] = fmaxf(R[4], 1e-8f);
            hllc_r(L, R, F);
            #pragma unroll
            for (int q = 0; q < V; q++) Fs[q * NF + idx] = F[q];
        }
        __syncthreads();
        if (own) {
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] += Fs[q * NF + ty * (TX + 1) + tx + 1] - Fs[q * NF + ty * (TX + 1) + tx];
        }
        __syncthreads();
        // y faces: face fj sits below tile row fj (fj = 0..TY), columns 0..TX-1.
        for (int idx = tid; idx < TX * (TY + 1); idx += NT) {
            int fi = idx % TX, fj = idx / TX;
            int pl = fj * PX + fi + 1, pr = pl + PX;
            float L[V], R[V], F[V];
            #pragma unroll
            for (int q = 0; q < V; q++) {
                L[q] = Wh[q * NP + pl] + 0.5f * h2f(SY[q * NP + pl]);
                R[q] = Wh[q * NP + pr] - 0.5f * h2f(SY[q * NP + pr]);
            }
            L[0] = fmaxf(L[0], 1e-6f); L[4] = fmaxf(L[4], 1e-8f); R[0] = fmaxf(R[0], 1e-6f); R[4] = fmaxf(R[4], 1e-8f);
            sw(L, 2); sw(R, 2); hllc_r(L, R, F); sw(F, 2);
            #pragma unroll
            for (int q = 0; q < V; q++) Fs[q * NF + idx] = F[q];
        }
        __syncthreads();
        if (own) {
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] += Fs[q * NF + (ty + 1) * TX + tx] - Fs[q * NF + ty * TX + tx];
        }
        if (own && i < nx && j < ny) {
            long S = g.S, o = (((long)b * nz + k) * ny + j) * nx + i;
            float un[V];
            #pragma unroll
            for (int q = 0; q < V; q++) un[q] = U[q * S + o] - d * acc[q];
#ifdef RELFLOOR
            {   // Density floor rho >= F p (units c = 1), with velocity, pressure and tracer fractions kept.
                // Caps the sound speed at sqrt(GAM / F): F = 5/3 keeps it <= c (causality), F = 4 is a hot
                // plasma's enthalpy inertia (0.65 c; relativistic gas 0.58 c). Without it, near-empty cells
                // reached sound speeds of ~200 c and set every cell's time step.
                float r0 = fmaxf(un[0], 1e-6f), ke = 0.5f * (un[1] * un[1] + un[2] * un[2] + un[3] * un[3]) / r0;
                float p0 = fmaxf((GAM - 1.f) * (un[4] - ke), 1e-8f);
                if (r0 < RELFLOOR * p0) {
                    float f = RELFLOOR * p0 / r0;
                    un[0] = RELFLOOR * p0; un[1] *= f; un[2] *= f; un[3] *= f; un[5] *= f; un[6] *= f;
                    un[4] = p0 / (GAM - 1.f) + ke * f;
                }
            }
#endif
            #pragma unroll
            for (int q = 0; q < V; q++) Un[q * S + o] = un[q];
            float r = fmaxf(un[0], 1e-6f), a = un[1] / r, bb = un[2] / r, cc = un[3] / r;
            float p = fmaxf((GAM - 1.f) * (un[4] - 0.5f * r * (a * a + bb * bb + cc * cc)), 1e-8f);
            smx = fmaxf(smx, fmaxf(fmaxf(fabsf(a), fabsf(bb)), fabsf(cc)) + sqrtf(GAM * p / r));
        }
        #pragma unroll
        for (int q = 0; q < V; q++) Fzm[q] = Fzp[q];
        __syncthreads();  // Fs and the oldest slots are free for the next plane
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) smx = fmaxf(smx, __shfl_xor_sync(0xffffffff, smx, m));
    if ((tid & 31) == 0 && smx > 0.f) atomicMax((int*)&smax[b], __float_as_int(smx));
}
"""

_CACHE = {}


def smem_bytes(tx, ty):
    V = h3.V
    nw, np_, ni = (tx + 4) * (ty + 4), (tx + 2) * (ty + 2), tx * ty
    nf = max((tx + 1) * ty, tx * (ty + 1))
    return 4 * 3 * V * nw + 4 * 2 * V * np_ + 2 * (2 * V * np_ * 2 + 2 * V * ni) + 4 * V * nf


def kernel(tx, ty, nt, relfloor=False):
    key = (tx, ty, nt, relfloor)
    if key not in _CACHE:
        cu = h3._cuda()
        src = (f"#define TX {tx}\n#define TY {ty}\n#define NT {nt}\n" + (f"#define RELFLOOR {float(relfloor)}f\n" if relfloor else "")
               + h3.SRC + HLLC_R + FUSED)
        f = cu.compile(src, ["fused"])["fused"]
        nb = smem_bytes(tx, ty)
        if nb > 48 * 1024:
            cu.set_shared(f, nb)
        _CACHE[key] = (cu, f, nb)
    return _CACHE[key]


class Sim3DFused(h3.Sim3D):
    """Sim3D with the fused one-kernel step. tile = (TX, TY); kz = z planes per block."""

    def __init__(self, W0, jet, cfl=0.4, tile=(16, 8), kz=None, nt=256, relfloor=False):  # tile, nt: RTX 3090
        """relfloor: factor F, density >= F p after each step (0: off). Only for solvers in units of c (NebFlow)."""
        super().__init__(W0, jet, cfl=cfl)
        self.tile, self.nt = tile, max(nt, tile[0] * tile[1])
        self.cuf, self.fn, self.nbytes = kernel(*tile, self.nt, relfloor)
        self.kz = kz or self._pick_kz()
        # The two-kernel path's scratch arrays are not needed.
        self.Wh = self.SX = self.SY = self.SZ = None
        nzc, nby, nbx = self.tiles()
        self.act = torch.ones((self.B * nzc, nby, nbx), dtype=torch.int32, device=self.dev)
        torch.cuda.empty_cache()

    def _pick_kz(self):
        """z planes per block. Blocks run in waves of (SMs x blocks per SM); a part-filled last wave costs as
        much as a full one, and each run re-does 3 rim planes. Cost ~ waves x (kz + 3), with at least one
        block per SM. On the 96^3 flow: kz 48 (one wave) 0.28 ms a step, the old fixed 32 (two waves) 0.32."""
        pr = torch.cuda.get_device_properties(self.dev)
        smem_sm = {(8, 0): 164, (8, 6): 100, (8, 7): 164, (8, 9): 100, (9, 0): 228}.get((pr.major, pr.minor), 64) * 1024
        per_sm = max(1, min(smem_sm // (self.nbytes + 1024), 1536 // self.nt))
        slots = pr.multi_processor_count * per_sm
        tx, ty = self.tile
        plane = self.B * ((self.ny + ty - 1) // ty) * ((self.nx + tx - 1) // tx)
        best = None
        for kz in range(8, self.nz + 1, 4):
            blocks = plane * ((self.nz + kz - 1) // kz)
            waves = -(-blocks // slots)
            cost = waves * (kz + 3) * (1.0 if blocks >= pr.multi_processor_count else 1.5)
            if best is None or cost < best[0]:
                best = (cost, kz)
        return best[1]

    def tiles(self):
        tx, ty = self.tile
        return (self.nz + self.kz - 1) // self.kz, (self.ny + ty - 1) // ty, (self.nx + tx - 1) // tx

    def update_window(self, steps_ahead):
        """Mark tiles that hold moving or compressed gas, widened by how far a signal can travel before the
        next check (cfl cells a step, plus the 2-cell stencil rim and a little extra). Only those run.
        A skipped tile keeps its values: still gas in pressure balance stays as it is."""
        nzc, nby, nbx = self.tiles()
        if not self.window:
            self.act.fill_(1)
            return
        U = self.U
        e_amb = (self.p_amb / (h3.GAM - 1)).view(-1, 1, 1, 1)
        moving = (U[1].abs() + U[2].abs() + U[3].abs()) > 1e-4
        moving |= (U[4] - e_amb).abs() > 1e-4 * e_amb
        tx, ty = self.tile
        pz, py, px = nzc * self.kz - self.nz, nby * ty - self.ny, nbx * tx - self.nx
        m = torch.nn.functional.pad(moving.float(), (0, px, 0, py, 0, pz))  # (B, Z, Y, X)
        m = m.view(self.B, nzc, self.kz, nby, ty, nbx, tx).amax((2, 4, 6))  # any per tile
        reach = int(steps_ahead * self.cfl) + 4
        rz, ry, rx = -(-reach // self.kz), -(-reach // ty), -(-reach // tx)
        m = torch.nn.functional.max_pool3d(m, (2 * rz + 1, 2 * ry + 1, 2 * rx + 1), stride=1, padding=(rz, ry, rx))
        self.act.copy_(m.reshape(self.B * nzc, nby, nbx).to(torch.int32))

    def advance(self, t_target, check_every=32):
        # Checking every 32 steps keeps the safety rim thin (~17 cells); 96 left most tiles active.
        return super().advance(t_target, check_every)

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
        tx, ty = self.tile
        nzc = (self.nz + self.kz - 1) // self.kz
        grid = ((self.nx + tx - 1) // tx, (self.ny + ty - 1) // ty, nzc * self.B)
        self.smax.zero_()
        self.cuf.launch(self.fn, grid, (self.nt, 1, 1),
                        [U, Un, self.dt, self.jbuf, self.smax, self.act, self.B, self.nz, self.ny, self.nx, self.kz, nzc],
                        shared=self.nbytes)
        self.t.add_(self.dt)
        self.cur = 1 - self.cur


def from_sim(sim: h3.Sim3D, **kw) -> Sim3DFused:
    """A fused copy of a freshly built Sim3D (same state and jet)."""
    W = h3.cons2prim(sim.U)
    jet = {k: v.cpu().numpy() for k, v in sim.jet.items()}
    return Sim3DFused(W, jet, cfl=sim.cfl, **kw)
