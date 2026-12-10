"""Block-structured adaptive mesh refinement (AMR) for the 3D jet solver, on the GPU.

Same gas dynamics as pipeline/sim/hydro3d.py (MUSCL-Hancock, MC slopes, HLLC, gamma 5/3, 7 variables), but the
box is covered by blocks of 16^3 cells at different refinement levels instead of one uniform grid. Fine blocks go
where the gas changes sharply (jet edges, shocks, the cloud face, vortices); smooth or still gas sits in coarse
blocks with 8x fewer cells per level.

Layout
    level L        cell size dx_L = 2^(Lmax - L) finest cells; level 0 covers the box with nb0 blocks
    block          16^3 interior cells plus a 2-cell rim ("ghost cells"), stored as one 20^3 array
    pool           all blocks in one array U (7, N, 20, 20, 20); block n has a level lev[n] and block
                   coordinates crd[n] = (bz, by, bx) on its own level
    leaf maps      per level, an array over that level's block positions: block id if a block sits there,
                   -1 if the place is covered by a coarser block, -2 if by finer blocks

One step
    1. ghost fill  each rim cell takes its value from the block next door: a copy (same level), the average of
                   the 8 finer cells it covers (finer neighbour), or a trilinear blend of 8 coarser cell
                   centres (coarser neighbour). Outside the box: copy the nearest edge cell (outflow), except
                   the round nozzle on the x = 0 face, which holds the jet. All of this is precomputed as index
                   and weight lists at each regrid, so a step is two gathers.
    2. kernel      one fused kernel (as pipeline/sim/hydro3d_fused.py) updates every block, with its own dt/dx,
                   and also writes the fluxes through each block's 6 faces
    3. reflux      where a coarse block meets finer ones, the coarse cell's face flux is replaced by the
                   average of the 4 fine face fluxes, so mass, momentum and energy are conserved exactly
Time step: one dt for all levels (set by the finest cells). Coarse blocks then take smaller steps than they need;
letting each level take its own step (subcycling) is a later speed-up.

Regrid (every regrid_every steps)
    indicator      per block: largest jump between neighbouring cells in log density, log pressure, jet share,
                   cloud share, and velocity (in sound speeds)
    flags          refine if the indicator is above refine_thr, coarsen a family of 8 if all are below coarsen_thr
    2:1 balance    neighbouring blocks (including edges and corners) differ by at most one level; enforced by
                   repeatedly raising blocks next to much finer ones
    new data       kept blocks are copied; new children get their parent's cells plus limited slopes (keeps the
                   totals exactly); merged parents get the average of their children
"""
from __future__ import annotations

import time

import numpy as np
import torch

from pipeline.sim import hydro3d as h3
from pipeline.sim import hydro3d_fused as hf

BS = 16
G = 2
GB = BS + 2 * G
V = h3.V

KERNEL = r"""
#define BS 16
#define GB 20
#define TX 16
#define TY 8
#define NT 256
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

__device__ __forceinline__ void prim_u(const float* __restrict__ u, long S, float* W) {
    float r = fmaxf(u[0], 1e-6f);
    float a = u[S] / r, b = u[2 * S] / r, c = u[3 * S] / r;
    W[0] = r; W[1] = a; W[2] = b; W[3] = c;
    W[4] = fmaxf((GAM - 1.f) * (u[4 * S] - 0.5f * r * (a * a + b * b + c * c)), 1e-8f);
    W[5] = u[5 * S] / r; W[6] = u[6 * S] / r;
}

// One AMR block per (blockIdx.z); blockIdx.y picks the lower or upper 8 rows. U, Un: (V, N, 20, 20, 20) with rims.
// Ff: (V, N, 6, 16, 16) face fluxes: faces x-, x+, y-, y+, z-, z+; x faces [k][j], y faces [k][i], z faces [j][i].
extern "C" __global__ void __launch_bounds__(NT) amr_step(const float* __restrict__ U, float* __restrict__ Un,
        const float* __restrict__ dtdx, float* __restrict__ smax, float* __restrict__ Ff, int N) {
    extern __shared__ float sm[];
    float* Ws = sm;
    float* Whs = Ws + 3 * V * NW;
    half_t* SXs = (half_t*)(Whs + 2 * V * NP);
    half_t* SYs = SXs + 2 * V * NP;
    half_t* SZs = SYs + 2 * V * NP;
    float* Fs = (float*)(SZs + 2 * V * NI);

    const int n = blockIdx.z, y0 = blockIdx.y * TY;
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    const bool own = tid < NI;
    const long S = (long)N * GB * GB * GB, base = (long)n * GB * GB * GB;
    const long SF = (long)N * 6 * BS * BS, fb = (long)n * 6 * BS * BS;
    const float d = dtdx[n], h = 0.5f * d;

    auto loadW = [&](int k) {   // plane k = -2 .. 17 (local), rows y0-2 .. y0+TY+1, columns -2 .. 17
        float* Wk = Ws + wslot(k) * V * NW;
        for (int idx = tid; idx < NW; idx += NT) {
            int ii = idx % WX, jj = idx / WX;
            float w[V];
            prim_u(U + base + ((long)(k + 2) * GB + y0 + jj) * GB + ii, S, w);
            #pragma unroll
            for (int q = 0; q < V; q++) Wk[q * NW + idx] = w[q];
        }
    };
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

    loadW(-2); loadW(-1); loadW(0);
    __syncthreads();
    pred(-1);
    __syncthreads();
    loadW(1);
    __syncthreads();
    pred(0);
    __syncthreads();
    float Fzm[V], Fzp[V];
    const int i = tx, j = y0 + ty;
    if (own) {
        zflux(-1, Fzm);
        #pragma unroll
        for (int q = 0; q < V; q++) Ff[q * SF + fb + (4 * BS + j) * BS + i] = Fzm[q];
    }
    float smx = 0.f;

    for (int k = 0; k < BS; k++) {
        loadW(k + 2);
        __syncthreads();
        pred(k + 1);
        __syncthreads();
        float acc[V];
        if (own) {
            zflux(k, Fzp);
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] = Fzp[q] - Fzm[q];
            if (k == BS - 1) {
                #pragma unroll
                for (int q = 0; q < V; q++) Ff[q * SF + fb + (5 * BS + j) * BS + i] = Fzp[q];
            }
        }
        const float* Wh = Whs + pslot(k) * V * NP;
        const half_t* SX = SXs + pslot(k) * V * NP;
        const half_t* SY = SYs + pslot(k) * V * NP;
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
            if (fi == 0 || fi == TX) {
                int f = fi == 0 ? 0 : 1;
                #pragma unroll
                for (int q = 0; q < V; q++) Ff[q * SF + fb + ((long)f * BS + k) * BS + y0 + fj] = F[q];
            }
        }
        __syncthreads();
        if (own) {
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] += Fs[q * NF + ty * (TX + 1) + tx + 1] - Fs[q * NF + ty * (TX + 1) + tx];
        }
        __syncthreads();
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
            if ((fj == 0 && blockIdx.y == 0) || (fj == TY && blockIdx.y == 1)) {
                int f = fj == 0 ? 2 : 3;
                #pragma unroll
                for (int q = 0; q < V; q++) Ff[q * SF + fb + ((long)f * BS + k) * BS + fi] = F[q];
            }
        }
        __syncthreads();
        if (own) {
            #pragma unroll
            for (int q = 0; q < V; q++) acc[q] += Fs[q * NF + (ty + 1) * TX + tx] - Fs[q * NF + ty * TX + tx];
            long o = base + ((long)(k + 2) * GB + j + 2) * GB + i + 2;
            float un[V];
            #pragma unroll
            for (int q = 0; q < V; q++) { un[q] = U[q * S + o] - d * acc[q]; Un[q * S + o] = un[q]; }
            float r = fmaxf(un[0], 1e-6f), a = un[1] / r, bb = un[2] / r, cc = un[3] / r;
            float p = fmaxf((GAM - 1.f) * (un[4] - 0.5f * r * (a * a + bb * bb + cc * cc)), 1e-8f);
            smx = fmaxf(smx, fmaxf(fmaxf(fabsf(a), fabsf(bb)), fabsf(cc)) + sqrtf(GAM * p / r));
            #pragma unroll
            for (int q = 0; q < V; q++) Fzm[q] = Fzp[q];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) smx = fmaxf(smx, __shfl_xor_sync(0xffffffff, smx, m));
    if ((tid & 31) == 0 && smx > 0.f) atomicMax((int*)&smax[n], __float_as_int(smx));
}
"""

_K = None


def _kernel():
    global _K
    if _K is None:
        cu = h3._cuda()
        f = cu.compile(h3.SRC + hf.HLLC_R + KERNEL, ["amr_step"])["amr_step"]
        nb = hf.smem_bytes(16, 8)
        if nb > 48 * 1024:
            cu.set_shared(f, nb)
        _K = (cu, f, nb)
    return _K


# ---------------------------------------------------------------- the block tree (CPU bookkeeping)
class Tree:
    """Leaves of a block octree. lev[n], crd[n] = (bz, by, bx) on level lev[n]; nb0 = level-0 blocks per axis."""

    def __init__(self, nb0, Lmax, lev, crd):
        self.nb0, self.Lmax = tuple(int(x) for x in nb0), int(Lmax)
        self.lev = np.asarray(lev, np.int64)
        self.crd = np.asarray(crd, np.int64).reshape(-1, 3)
        self.maps = []
        for L in range(self.Lmax + 1):
            shp = tuple(n << L for n in self.nb0)
            self.maps.append(np.full(shp, -2, np.int64))  # -2: finer (set below), -1: coarser
        for n, (L, c) in enumerate(zip(self.lev, self.crd)):
            self.maps[L][tuple(c)] = n
            # Coarser levels see "finer" (-2, the default); finer levels see "coarser" (-1).
            for L2 in range(L + 1, self.Lmax + 1):
                s = 1 << (L2 - L)
                z, y, x = c * s
                self.maps[L2][z:z + s, y:y + s, x:x + s] = -1

    @property
    def N(self):
        return len(self.lev)

    def cells(self, L):
        return np.array([n << (L + 4) for n in self.nb0], np.int64)

    def nearest(self, L, c):
        """Pool index (block, local z, y, x with rim offset) of the leaf cell containing level-L cell c (M, 3)."""
        L = np.broadcast_to(np.asarray(L, np.int64), (len(c),)).copy()
        c = c.copy()
        out = np.full((len(c), 4), -1, np.int64)
        todo = np.ones(len(c), bool)
        for _ in range(2 * self.Lmax + 2):
            if not todo.any():
                break
            for Lv in np.unique(L[todo]):
                m = todo & (L == Lv)
                cc = c[m]
                v = self.maps[Lv][tuple((cc >> 4).T)]
                idx = np.flatnonzero(m)
                a = v >= 0
                out[idx[a], 0] = v[a]
                out[idx[a], 1:] = (cc[a] & 15) + G
                todo[idx[a]] = False
                b = v == -1  # covered by a coarser block: go up
                c[idx[b]] = cc[b] >> 1
                L[idx[b]] = Lv - 1
                f = v == -2  # covered by finer blocks: go down to one child
                c[idx[f]] = cc[f] * 2
                L[idx[f]] = Lv + 1
        assert not todo.any(), "tree lookup failed"
        return out

    def kind(self, L, c):
        """For level-L cells c: 0 = a leaf at level L holds it, 1 = a coarser leaf, 2 = finer leaves."""
        v = self.maps[L][tuple((c >> 4).T)]
        return np.where(v >= 0, 0, np.where(v == -1, 1, 2))


def flat(idx):
    """(M, 4) pool coordinates -> flat index into one variable of the pool (N, 20, 20, 20)."""
    return ((idx[:, 0] * GB + idx[:, 1]) * GB + idx[:, 2]) * GB + idx[:, 3]


def ghost_lists(tree: Tree, r_jet, noz_c):
    """Index and weight lists that fill every rim cell. Returns (t1, s1), (t8, s8, w8), nozzle targets."""
    loc = np.stack(np.meshgrid(*[np.arange(GB)] * 3, indexing="ij"), -1).reshape(-1, 3) - G  # (8000, 3) local
    rim = ((loc < 0) | (loc >= BS)).any(1)
    loc = loc[rim]
    t1, s1, t8, s8, w8, noz, noz_d = [], [], [], [], [], [], []
    for L in range(tree.Lmax + 1):
        blocks = np.flatnonzero(tree.lev == L)
        if not len(blocks):
            continue
        g = (tree.crd[blocks][:, None, :] * BS + loc[None]).reshape(-1, 3)  # global level-L cell coords
        tgt = np.concatenate([np.repeat(blocks, len(loc))[:, None], (np.tile(loc, (len(blocks), 1)) + G)], 1)
        ext = tree.cells(L)
        dx = 1 << (tree.Lmax - L)
        # Nozzle: rim cells beyond the x = 0 face whose centre is within r_jet of the axis (finest-cell units).
        yc = (g[:, 1] + 0.5) * dx - 0.5 - noz_c[0]  # finest-cell index of the centre, as hydro3d.prim_at
        zc = (g[:, 0] + 0.5) * dx - 0.5 - noz_c[1]
        nz_m = (g[:, 2] < 0) & (yc ** 2 + zc ** 2 < r_jet ** 2) & (g[:, 1] >= 0) & (g[:, 1] < ext[1]) & \
            (g[:, 0] >= 0) & (g[:, 0] < ext[0])
        noz.append(flat(tgt[nz_m]))
        noz_d.append(np.full(nz_m.sum(), dx))
        gc = np.clip(g, 0, ext - 1)  # outflow: copy the nearest cell inside the box
        k = tree.kind(L, gc)
        m0 = k == 0
        t1.append(flat(tgt[m0]))
        s1.append(flat(tree.nearest(L, gc[m0])))
        # Coarser neighbour: trilinear blend of the 8 surrounding coarse cell centres.
        m1 = k == 1
        if m1.any():
            xc = (gc[m1] + 0.5) / 2 - 0.5
            b0 = np.floor(xc).astype(np.int64)
            fr = xc - b0
            extc = tree.cells(L - 1)
            src, wt = [], []
            for oz in (0, 1):
                for oy in (0, 1):
                    for ox in (0, 1):
                        o = np.array([oz, oy, ox])
                        cc = np.clip(b0 + o, 0, extc - 1)
                        src.append(flat(tree.nearest(L - 1, cc)))
                        wt.append(np.prod(np.where(o == 1, fr, 1 - fr), 1))
            t8.append(flat(tgt[m1]))
            s8.append(np.stack(src, 1))
            w8.append(np.stack(wt, 1))
        # Finer neighbours: average of the 8 fine cells this rim cell covers.
        m2 = k == 2
        if m2.any():
            src = []
            for oz in (0, 1):
                for oy in (0, 1):
                    for ox in (0, 1):
                        src.append(flat(tree.nearest(L + 1, gc[m2] * 2 + np.array([oz, oy, ox]))))
            t8.append(flat(tgt[m2]))
            s8.append(np.stack(src, 1))
            w8.append(np.full((m2.sum(), 8), 0.125))
    cat = lambda a, shape: np.concatenate(a) if a else np.zeros(shape, np.int64)
    return (cat(t1, (0,)), cat(s1, (0,))), (cat(t8, (0,)), cat(s8, (0, 8)), cat(w8, (0, 8)).astype(np.float32)), \
        (cat(noz, (0,)), cat(noz_d, (0,)))


def reflux_lists(tree: Tree):
    """Where a block's face touches finer blocks: (coarse cell, coarse face flux, 4 fine face fluxes, sign)."""
    cell, fc, ff, sg = [], [], [], []
    a, b = np.meshgrid(np.arange(BS), np.arange(BS), indexing="ij")
    a, b = a.ravel(), b.ravel()
    for n in range(tree.N):
        L = tree.lev[n]
        if L == tree.Lmax:
            continue
        ext = tree.cells(L)
        for f in range(6):
            ax, side = (2, 1, 0)[f // 2], f % 2  # face 0,1: x; 2,3: y; 4,5: z (array axes z=0, y=1, x=2)
            nbc = tree.crd[n].copy()
            nbc[ax] += 1 if side else -1
            if nbc[ax] < 0 or nbc[ax] >= (tree.nb0[ax] << L):
                continue
            if tree.maps[L][tuple(nbc)] != -2:
                continue
            # Coarse face cells: local (z, y, x) on this block's face; face-array indices (a, b).
            lc = np.zeros((BS * BS, 3), np.int64)
            fixed = BS - 1 if side else 0
            other = [x for x in (0, 1, 2) if x != ax]  # the two in-face axes, in (z, y, x) order
            lc[:, ax] = fixed
            lc[:, other[0]] = a
            lc[:, other[1]] = b
            gl = tree.crd[n] * BS + lc  # coarse global cells
            # The 4 fine cells across the face.
            fine_ax = (gl[:, ax] + (1 if side else 0)) * 2 - (0 if side else 1)
            subs = []
            for d0 in (0, 1):
                for d1 in (0, 1):
                    gf = np.zeros_like(gl)
                    gf[:, ax] = fine_ax
                    gf[:, other[0]] = gl[:, other[0]] * 2 + d0
                    gf[:, other[1]] = gl[:, other[1]] * 2 + d1
                    p = tree.nearest(L + 1, gf)
                    assert (tree.lev[p[:, 0]] == L + 1).all(), "2:1 balance broken at a face"
                    lf = p[:, 1:] - G
                    fo = f ^ 1  # the fine block's opposite face
                    subs.append(((p[:, 0] * 6 + fo) * BS + lf[:, other[0]]) * BS + lf[:, other[1]])
            cell.append(flat(np.concatenate([np.full((BS * BS, 1), n), lc + G], 1)))
            fc.append(((n * 6 + f) * BS + a) * BS + b)
            ff.append(np.stack(subs, 1))
            sg.append(np.full(BS * BS, -1.0 if side else 1.0))
    cat = lambda x, shape: np.concatenate(x) if x else np.zeros(shape)
    return cat(cell, (0,)).astype(np.int64), cat(fc, (0,)).astype(np.int64), cat(ff, (0, 4)).astype(np.int64), \
        cat(sg, (0,)).astype(np.float32)


# ---------------------------------------------------------------- the solver
class AMR3D:
    """W_fine: primitive state (7, NZ, NY, NX) on the finest grid (finest-cell units); its size must be a multiple of
    16 * 2^Lmax on each axis. jet: dict of floats rho_j, v_j, r_jet, sway (rad), flick, T_sway. lev0: initial
    levels (all blocks start at level 0, then refine where the indicator asks, Lmax times)."""

    def __init__(self, W_fine, jet, Lmax=2, cfl=0.4, refine_thr=0.25, coarsen_thr=0.06, regrid_every=32,
                 active_thr=0.02, device="cuda"):
        self.dev = device
        self.Lmax, self.cfl = Lmax, cfl
        self.refine_thr, self.coarsen_thr, self.regrid_every = refine_thr, coarsen_thr, regrid_every
        self.active_thr = active_thr
        _, NZ, NY, NX = W_fine.shape
        s = BS << Lmax
        assert NZ % s == 0 and NY % s == 0 and NX % s == 0, (NZ, NY, NX, s)
        self.shape = (NZ, NY, NX)
        nb0 = (NZ // s, NY // s, NX // s)
        self.jet = {k: float(v) for k, v in jet.items()}
        self.noz_c = (NY / 2, NZ / 2)
        self.U_fine0 = h3.prim2cons(W_fine[:, None])[:, 0]  # initial state, used to fill new blocks at start
        self.t, self.steps, self.dt = 0.0, 0, 0.0
        self.th = np.zeros(2)
        self.dv = 0.0
        self.p_amb = float(W_fine[4, :, :, -1].mean())
        self.cu, self.fn, self.nbytes = _kernel()
        self.timing = dict(ghost=0.0, kernel=0.0, reflux=0.0, regrid=0.0)
        crd = np.stack(np.meshgrid(*[np.arange(n) for n in nb0], indexing="ij"), -1).reshape(-1, 3)
        self._set_tree(Tree(nb0, Lmax, np.zeros(len(crd)), crd), from_fine=True)
        for _ in range(Lmax):
            self.regrid(from_fine=True)
        self.U_fine0 = None

    # ---- data movement
    def _set_tree(self, tree, from_fine=False, old=None, oldU=None):
        self.tree = tree
        N = tree.N
        U = torch.zeros((V, N, GB, GB, GB), device=self.dev)
        if from_fine:
            for L in range(self.Lmax + 1):
                ids = np.flatnonzero(tree.lev == L)
                if not len(ids):
                    continue
                f = 1 << (self.Lmax - L)
                Uc = torch.nn.functional.avg_pool3d(self.U_fine0[None], f)[0] if f > 1 else self.U_fine0
                for n in ids:
                    z, y, x = tree.crd[n] * BS
                    U[:, n, G:G + BS, G:G + BS, G:G + BS] = Uc[:, z:z + BS, y:y + BS, x:x + BS]
        else:
            self._transfer(old, oldU, U)
        self.Ub = [U, U.clone()]
        self.cur = 0
        self.Ff = torch.zeros((V, N, 6, BS, BS), device=self.dev)
        self.smax = torch.zeros(N, device=self.dev)
        self.dx = torch.as_tensor(2.0 ** (self.Lmax - tree.lev), dtype=torch.float32, device=self.dev)
        T = lambda a: torch.as_tensor(a, device=self.dev)
        self.g1, self.g8, self.noz = ghost_lists_gpu(TreeGPU(tree, self.dev), self.jet["r_jet"], self.noz_c)
        c, fc, ff, sg = reflux_lists(tree)
        self.rf = (T(c), T(fc), T(ff), T(sg))
        self.rf_dx = T(2.0 ** (self.Lmax - tree.lev[c // GB ** 3]).astype(np.float32)) if len(c) else T(np.zeros(0, np.float32))
        self._fill(self.U)
        self._smax_from(self.U)

    def _transfer(self, old: Tree, oldU, U):
        """New blocks from old ones: copy, split (parent cells + limited slopes) or merge (average children).
        All blocks of each kind are moved at once."""
        new = self.tree
        dev = self.dev
        v = np.array([old.maps[L][tuple(c)] for L, c in zip(new.lev, new.crd)])
        cp = np.flatnonzero(v >= 0)
        if len(cp):
            U[:, torch.as_tensor(cp, device=dev)] = oldU[:, torch.as_tensor(v[cp], device=dev)]
        sp = np.flatnonzero(v == -1)
        if len(sp):
            par = np.array([old.maps[new.lev[n] - 1][tuple(new.crd[n] >> 1)] for n in sp])
            assert (par >= 0).all(), "regrid refined by more than one level"
            h = BS // 2
            off = torch.as_tensor((new.crd[sp] & 1) * h + G - 1, device=dev)  # (m, 3) start of 10^3 parent region
            r = torch.arange(h + 2, device=dev)
            iz, iy, ix = (off[:, k, None] + r[None] for k in range(3))
            P = oldU[:, torch.as_tensor(par, device=dev)]  # (V, m, 20, 20, 20), rims filled
            m = torch.arange(len(sp), device=dev)
            Pp = P[:, m[:, None, None, None], iz[:, :, None, None], iy[:, None, :, None], ix[:, None, None, :]]
            c0 = Pp[:, :, 1:-1, 1:-1, 1:-1]

            def mm(x, y):
                return torch.where(x * y > 0, torch.sign(x) * torch.minimum(x.abs(), y.abs()), torch.zeros_like(x))

            sz = mm(c0 - Pp[:, :, :-2, 1:-1, 1:-1], Pp[:, :, 2:, 1:-1, 1:-1] - c0)
            sy = mm(c0 - Pp[:, :, 1:-1, :-2, 1:-1], Pp[:, :, 1:-1, 2:, 1:-1] - c0)
            sx = mm(c0 - Pp[:, :, 1:-1, 1:-1, :-2], Pp[:, :, 1:-1, 1:-1, 2:] - c0)

            def up(x):
                return x.repeat_interleave(2, 2).repeat_interleave(2, 3).repeat_interleave(2, 4)

            sg = torch.tensor([-0.25, 0.25], device=dev).repeat(h)
            ch = up(c0) + up(sz) * sg[:, None, None] + up(sy) * sg[None, :, None] + up(sx) * sg[None, None, :]
            U[:, torch.as_tensor(sp, device=dev), G:G + BS, G:G + BS, G:G + BS] = ch
        mg = np.flatnonzero(v == -2)
        if len(mg):
            h = BS // 2
            kids = np.array([[old.maps[new.lev[n] + 1][tuple(new.crd[n] * 2 + np.array([oz, oy, ox]))]
                              for oz in (0, 1) for oy in (0, 1) for ox in (0, 1)] for n in mg])
            assert (kids >= 0).all(), "regrid coarsened by more than one level"
            K = oldU[:, torch.as_tensor(kids.ravel(), device=dev), G:G + BS, G:G + BS, G:G + BS]
            K = torch.nn.functional.avg_pool3d(K.reshape(V * kids.size, 1, BS, BS, BS), 2).reshape(V, len(mg), 2, 2, 2, h, h, h)
            K = K.permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(V, len(mg), BS, BS, BS)
            U[:, torch.as_tensor(mg, device=dev), G:G + BS, G:G + BS, G:G + BS] = K

    @property
    def U(self):
        return self.Ub[self.cur]

    def _fill(self, U):
        Uf = U.view(V, -1)
        cu, k = _ghost_kernels()
        S = Uf.shape[1]
        t1, s1 = self.g1
        if len(t1):
            cu.launch(k["ghost1"], ((len(t1) + 255) // 256, 1, 1), (256, 1, 1), [Uf, t1, s1, len(t1), S])
        t8, s8, w8 = self.g8
        if len(t8):
            cu.launch(k["ghost8"], ((len(t8) + 255) // 256, 1, 1), (256, 1, 1), [Uf, t8, s8, w8, len(t8), S])
        if len(self.noz):
            j = self.jet
            rho, (vx, vy, vz) = j["rho_j"], self.jvel
            E = (1 / h3.GAM) / (h3.GAM - 1) + 0.5 * rho * (vx * vx + vy * vy + vz * vz)
            jc = torch.tensor([rho, rho * vx, rho * vy, rho * vz, E, rho, 0.0], dtype=torch.float32, device=self.dev)
            Uf[:, self.noz] = jc[:, None]

    @property
    def jvel(self):
        v = self.jet["v_j"] * (1 + self.dv)
        return (v * np.cos(self.th[0]) * np.cos(self.th[1]), v * np.sin(self.th[0]), v * np.cos(self.th[0]) * np.sin(self.th[1]))

    def _smax_from(self, U):
        W = h3.cons2prim(U[:, :, G:-G, G:-G, G:-G])
        cs = torch.sqrt(h3.GAM * W[4] / W[0])
        self.smax.copy_((W[1:4].abs().amax(0) + cs).amax((-1, -2, -3)))

    # ---- stepping
    def step(self, t_stop=float("inf"), rng=np.random):
        j = self.jet
        dt = float(self.cfl * (self.dx / self.smax.clamp(min=1e-6)).min())
        dt = min(dt, max(t_stop - self.t, 0.0))
        if dt <= 0:
            return False
        f = np.exp(-dt / j["T_sway"])
        gg = np.sqrt(max(1 - f * f, 0.0))
        z = rng.standard_normal(3)
        self.th = self.th * f + gg * j["sway"] * z[:2]
        self.dv = self.dv * f + gg * j["flick"] * z[2]
        U, Un = self.Ub[self.cur], self.Ub[1 - self.cur]
        self._fill(U)
        dtdx = dt / self.dx
        self.smax.zero_()
        self.cu.launch(self.fn, (1, 2, self.tree.N), (256, 1, 1), [U, Un, dtdx.contiguous(), self.smax, self.Ff, self.tree.N],
                       shared=self.nbytes)
        c, fc, ff, sg = self.rf
        if len(c):
            Ffv = self.Ff.view(V, -1)
            corr = sg[None] * (dt / self.rf_dx)[None] * (Ffv[:, ff].mean(-1) - Ffv[:, fc])
            Un.view(V, -1).index_add_(1, c, corr)
        self.cur = 1 - self.cur
        self.t += dt
        self.dt = dt
        self.steps += 1
        if self.steps % self.regrid_every == 0:
            self.regrid()
        return True

    def advance(self, t_target, rng=np.random):
        while self.t < t_target - 1e-6:
            if not self.step(t_target, rng):
                break

    # ---- refinement
    def indicator(self, U):
        """Per block: largest neighbour jump in log p, 4 x jet share and |v| / sound speed; plus log rho and 4 x cloud
        share, but only in blocks where gas moves or is compressed. Still gas never needs refining however rough it
        is: the dense cloud is built clumpy down to single cells, and refining it everywhere cost 5x the uniform grid."""
        W = h3.cons2prim(U[:, :, 1:-1, 1:-1, 1:-1])  # interior plus a 1-cell rim
        lr, lp = torch.log(W[0]), torch.log(W[4])
        cs = torch.sqrt(h3.GAM * W[4] / W[0])
        act = ((W[1:4].abs().sum(0) / cs + (W[4] / self.p_amb - 1).abs()).amax((1, 2, 3)) > self.active_thr).float()
        out = torch.zeros(U.shape[1], device=self.dev)
        for ax in (1, 2, 3):
            def jump(x):
                return (x.narrow(ax, 1, x.shape[ax] - 1) - x.narrow(ax, 0, x.shape[ax] - 1)).abs().amax((1, 2, 3))
            vj = sum((W[q].narrow(ax, 1, W.shape[ax + 1] - 1) - W[q].narrow(ax, 0, W.shape[ax + 1] - 1)).abs() for q in (1, 2, 3))
            vj = (vj / cs.narrow(ax, 0, cs.shape[ax] - 1)).amax((1, 2, 3))
            m = torch.stack([jump(lp), 4 * jump(W[5]), vj, act * jump(lr), act * 4 * jump(W[6])]).amax(0)
            out = torch.maximum(out, m)
        return out

    def regrid(self, from_fine=False):
        t0 = time.time()
        tr = self.tree
        U = self.U
        self._fill(U)
        ind = self.indicator(U).cpu().numpy()
        want = tr.lev.copy()
        want[(ind > self.refine_thr) & (tr.lev < self.Lmax)] += 1
        down = (ind < self.coarsen_thr) & (tr.lev > 0)
        # Keep the nozzle at the finest level (the jet is born there).
        noz_blocks = np.unique(self.noz.cpu().numpy() // GB ** 3) if len(self.noz) else []
        want[noz_blocks] = self.Lmax
        down[noz_blocks] = False
        new = build_tree(tr, want, down)
        if new is not None:
            if from_fine:
                self._set_tree(new, from_fine=True)
            else:
                self._set_tree(new, old=tr, oldU=U)
        self.timing["regrid"] = self.timing.get("regrid", 0.0) + time.time() - t0

    # ---- output
    def uniform(self, L=None):
        """Primitive state on a uniform grid at level L (default finest): coarse blocks repeated, fine ones averaged."""
        L = self.Lmax if L is None else L
        tr = self.tree
        ext = tr.cells(L)
        out = torch.zeros((V,) + tuple(int(e) for e in ext), device=self.dev)
        Ui = self.U[:, :, G:-G, G:-G, G:-G]
        for Lb in range(self.Lmax + 1):
            ids = np.flatnonzero(tr.lev == Lb)
            if not len(ids):
                continue
            blk = Ui[:, ids]
            if Lb < L:
                f = 1 << (L - Lb)
                blk = blk.repeat_interleave(f, 2).repeat_interleave(f, 3).repeat_interleave(f, 4)
            elif Lb > L:
                f = 1 << (Lb - L)
                blk = torch.nn.functional.avg_pool3d(blk.reshape(V * len(ids), 1, BS, BS, BS), f).reshape(V, len(ids), BS // f, BS // f, BS // f)
            s = blk.shape[-1]
            for k, n in enumerate(ids):
                z, y, x = (tr.crd[n] * BS * (2.0 ** (L - Lb))).astype(int)
                out[:, z:z + s, y:y + s, x:x + s] = blk[:, k]
        return h3.cons2prim(out[:, None])[:, 0]

    def cells(self):
        return self.tree.N * BS ** 3

    def stats(self):
        lev = self.tree.lev
        return {f"L{L}": int((lev == L).sum()) for L in range(self.Lmax + 1)}


def _paint(lev, crd, fshape, Lm):
    D = np.zeros(fshape, np.int64)
    for L, c in zip(lev, crd):
        k = 1 << (Lm - L)
        z, y, x = c * k
        D[z:z + k, y:y + k, x:x + k] = L
    return D


def build_tree(tr: Tree, want, down):
    """New leaves from wanted levels (refine +1 where asked; a family of 8 coarsens only if all 8 ask), at most one
    level of change per block, with 2:1 balance across faces, edges and corners. Returns None if nothing changes.

    Works on the finest block grid: D holds each place's level. Leaves are aligned cubes; a level-l cube is a leaf
    if max(D over it) <= l. Balance: a place next to a level-l place must be at least l - 1 (3x3x3 max filter).
    The old tree is balanced and every change is +-1, so raising can never push a place past old + 1."""
    Lm = tr.Lmax
    fshape = tuple(n << Lm for n in tr.nb0)
    old = _paint(tr.lev, tr.crd, fshape, Lm)
    wl = want - ((down & (want == tr.lev)).astype(np.int64))
    D = _paint(wl, tr.crd, fshape, Lm)
    # Buffer: blocks next to one whose gas needs level l also get l, so a moving shock or jet head always arrives
    # in cells that are already fine (it can cross a block between regrids). Only blocks that need their level
    # (not asking to coarsen) spread it, or fine regions would grow by a block every regrid.
    src = _paint(np.where(down, 0, want), tr.crd, fshape, Lm)
    buf = torch.nn.functional.max_pool3d(torch.as_tensor(src, dtype=torch.float32)[None, None], 3, stride=1,
                                         padding=1)[0, 0].numpy().astype(np.int64)
    D = np.clip(np.maximum(D, buf), old - 1, old + 1)
    for _ in range(4 * Lm + 4):
        lev, crd = _leaves(D, tr.nb0, Lm)
        Dc = _paint(lev, crd, fshape, Lm)
        nb = torch.nn.functional.max_pool3d(torch.as_tensor(Dc, dtype=torch.float32)[None, None], 3, stride=1,
                                            padding=1)[0, 0].numpy().astype(np.int64) - 1
        Dn = np.maximum(Dc, nb)
        if np.array_equal(Dn, Dc):
            break
        D = Dn
    else:
        raise RuntimeError("2:1 balance did not settle")
    if np.array_equal(Dc, old):
        return None
    assert (np.abs(Dc - old) <= 1).all()
    return Tree(tr.nb0, Lm, lev, crd)


def _leaves(D, nb0, Lm):
    """Aligned octree leaves from a per-finest-block level field: a level-l cube is a leaf if max(D over it) <= l."""
    lev, crd = [], []

    def rec(L, c):
        s = 1 << (Lm - L)
        z, y, x = c * s
        if L == Lm or D[z:z + s, y:y + s, x:x + s].max() <= L:
            lev.append(L)
            crd.append(c)
            return
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    rec(L + 1, c * 2 + np.array([oz, oy, ox]))

    for c in np.stack(np.meshgrid(*[np.arange(n) for n in nb0], indexing="ij"), -1).reshape(-1, 3):
        rec(0, c)
    return np.array(lev), np.array(crd)


# ---------------------------------------------------------------- GPU versions of the bookkeeping
# The NumPy lookups above are clear but slow (~0.6 s per regrid at 120 blocks). These do the same on the GPU.
GHOST_SRC = r"""
extern "C" __global__ void ghost1(float* U, const int* __restrict__ t, const int* __restrict__ s, int M, int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    int a = t[i], b = s[i];
    #pragma unroll
    for (int q = 0; q < 7; q++) U[(long)q * S + a] = U[(long)q * S + b];
}
extern "C" __global__ void ghost8(float* U, const int* __restrict__ t, const int* __restrict__ s,
                                  const float* __restrict__ w, int M, int S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    float acc[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int m = 0; m < 8; m++) {
        int b = s[8 * i + m]; float wt = w[8 * i + m];
        #pragma unroll
        for (int q = 0; q < 7; q++) acc[q] += wt * U[(long)q * S + b];
    }
    int a = t[i];
    #pragma unroll
    for (int q = 0; q < 7; q++) U[(long)q * S + a] = acc[q];
}
"""
_GK = None


def _ghost_kernels():
    global _GK
    if _GK is None:
        cu = h3._cuda()
        _GK = (cu, cu.compile(GHOST_SRC, ["ghost1", "ghost8"]))
    return _GK


class TreeGPU:
    """Leaf maps of a Tree on the GPU, for fast lookups."""

    def __init__(self, tree: Tree, dev):
        self.t, self.dev = tree, dev
        self.maps = [torch.as_tensor(m, device=dev) for m in tree.maps]
        self.Lmax = tree.Lmax

    def cells(self, L):
        return torch.as_tensor(self.t.cells(L), device=self.dev)

    def nearest(self, L, c):
        """Flat pool index of the leaf cell holding level-L cells c (M, 3) (int64 tensors)."""
        L = torch.full((len(c),), int(L), device=self.dev, dtype=torch.int64)
        c = c.clone()
        out = torch.full((len(c),), -1, device=self.dev, dtype=torch.int64)
        todo = torch.ones(len(c), dtype=torch.bool, device=self.dev)
        for _ in range(2 * self.Lmax + 2):
            if not bool(todo.any()):
                break
            for Lv in range(self.Lmax + 1):
                idx = torch.nonzero(todo & (L == Lv)).flatten()
                if not len(idx):
                    continue
                cc = c[idx]
                b = cc >> 4
                v = self.maps[Lv][b[:, 0], b[:, 1], b[:, 2]]
                a = v >= 0
                loc = (cc & 15) + G
                out[idx[a]] = ((v[a] * GB + loc[a, 0]) * GB + loc[a, 1]) * GB + loc[a, 2]
                todo[idx[a]] = False
                up = v == -1
                c[idx[up]] = cc[up] >> 1
                L[idx[up]] = Lv - 1
                dn = v == -2
                c[idx[dn]] = cc[dn] * 2
                L[idx[dn]] = Lv + 1
        assert not bool(todo.any()), "tree lookup failed"
        return out

    def kind(self, L, c):
        b = c >> 4
        v = self.maps[L][b[:, 0], b[:, 1], b[:, 2]]
        return torch.where(v >= 0, 0, torch.where(v == -1, 1, 2))


def ghost_lists_gpu(tg: TreeGPU, r_jet, noz_c):
    """GPU version of ghost_lists: ((t1, s1), (t8, s8, w8), nozzle targets), int32 flat indices."""
    dev = tg.dev
    tree = tg.t
    ar = torch.arange(GB, device=dev)
    loc = torch.stack(torch.meshgrid(ar, ar, ar, indexing="ij"), -1).reshape(-1, 3) - G
    loc = loc[((loc < 0) | (loc >= BS)).any(1)]
    lev = torch.as_tensor(tree.lev, device=dev)
    crd = torch.as_tensor(tree.crd, device=dev)
    t1, s1, t8, s8, w8, noz = [], [], [], [], [], []

    def flat4(blk, lz):
        return ((blk * GB + lz[:, 0]) * GB + lz[:, 1]) * GB + lz[:, 2]

    for L in range(tree.Lmax + 1):
        blocks = torch.nonzero(lev == L).flatten()
        if not len(blocks):
            continue
        g = (crd[blocks][:, None, :] * BS + loc[None]).reshape(-1, 3)
        tgt = flat4(blocks.repeat_interleave(len(loc)), loc.repeat(len(blocks), 1) + G)
        ext = tg.cells(L)
        dx = 1 << (tree.Lmax - L)
        yc = (g[:, 1] + 0.5) * dx - 0.5 - noz_c[0]
        zc = (g[:, 0] + 0.5) * dx - 0.5 - noz_c[1]
        nz_m = (g[:, 2] < 0) & (yc ** 2 + zc ** 2 < r_jet ** 2) & (g[:, 1] >= 0) & (g[:, 1] < ext[1]) & \
            (g[:, 0] >= 0) & (g[:, 0] < ext[0])
        noz.append(tgt[nz_m])
        gc = torch.minimum(torch.clamp(g, min=0), ext - 1)
        k = tg.kind(L, gc)
        m0 = k == 0
        t1.append(tgt[m0])
        s1.append(tg.nearest(L, gc[m0]))
        m1 = k == 1
        if bool(m1.any()):
            xc = (gc[m1].double() + 0.5) / 2 - 0.5
            b0 = torch.floor(xc).long()
            fr = (xc - b0).float()
            extc = tg.cells(L - 1)
            src, wt = [], []
            for oz in (0, 1):
                for oy in (0, 1):
                    for ox in (0, 1):
                        o = torch.tensor([oz, oy, ox], device=dev)
                        cc = torch.minimum(torch.clamp(b0 + o, min=0), extc - 1)
                        src.append(tg.nearest(L - 1, cc))
                        wt.append(torch.where(o == 1, fr, 1 - fr).prod(1))
            t8.append(tgt[m1])
            s8.append(torch.stack(src, 1))
            w8.append(torch.stack(wt, 1))
        m2 = k == 2
        if bool(m2.any()):
            src = []
            for oz in (0, 1):
                for oy in (0, 1):
                    for ox in (0, 1):
                        src.append(tg.nearest(L + 1, gc[m2] * 2 + torch.tensor([oz, oy, ox], device=dev)))
            t8.append(tgt[m2])
            s8.append(torch.stack(src, 1))
            w8.append(torch.full((int(m2.sum()), 8), 0.125, device=dev))

    def cat(a, *shape):
        return torch.cat(a) if a else torch.zeros(shape, device=dev, dtype=torch.int64)

    def i32(x):
        return x.to(torch.int32).contiguous()

    w = torch.cat(w8) if w8 else torch.zeros((0, 8), device=dev)
    return (i32(cat(t1, 0)), i32(cat(s1, 0))), (i32(cat(t8, 0)), i32(cat(s8, 0, 8)), w.float().contiguous()), cat(noz, 0)
