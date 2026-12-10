"""Fused CUDA kernels for the hybrid MHD backbone (same scheme and answers as pipeline/sim/hybrid/mhd.py).

The torch solver runs ~40 separate passes over memory per stage and stores every intermediate. Here a stage is
    faces   (one launch per direction)  one thread per face: loads the 4 cells it needs, MC-limited slopes, the
            GLM sub-system, HLL flux; writes the face flux once (each flux serves the cells on both sides)
    update  one thread per cell: flux divergence, RK2 combination, and on the last stage the sources (GLM
            damping, synchrotron cooling tracer, wind reset inside r_inj); then the primitive state for the
            next stage and the largest signal speed (atomic max) for the next time step
Ghost cells are index clamping (outflow) or wrapping (periodic): no padding copies.
Compiled at first use with NVRTC through the CUDA library bundled with torch (pipeline/sim/hydro_cuda._Cuda).
"""
from __future__ import annotations

import numpy as np
import torch

from pipeline.sim.hydro_cuda import _Cuda
from pipeline.sim.hybrid.mhd import NB, cons2prim, prim2cons, fast_speed

SRC = r"""
#define NBASE 9

// Particle energisation by dissipation (GOALS.md section 10, 2026-12-09). DISS_IDX holds rho * s_a, the entropy the
// gas would have with no dissipation (advected, reset each step). Where the true entropy p / rho^GAM rises above s_a,
// a shock or field annihilation (numerical reconnection) turned ordered energy into heat. That heat is taken to be
// freshly accelerated particles of age 0, so the energy-weighted particle age tau (index ti, stored rho * tau) is
// diluted by e_old / (e_old + dQ) = p_a / p. One rule for shocks and reconnection; no place is hard-coded.
__device__ __forceinline__ void diss_age(float* u, int ti, float rho_floor, float p_floor, float dt, float dx) {
#if DISS_IDX >= 0
    const float r = fmaxf(u[0], rho_floor);
    const float ke = 0.5f * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / r;
    const float p = fmaxf((GAM - 1.f) * (u[4] - ke - 0.5f * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7])), p_floor);
    const float rg = __powf(r, GAM);
    const float s = p / rg, sa = u[DISS_IDX] / r;
    if (s > sa && ti >= 0) {
        const float pa = fmaxf(sa * rg, 0.f);
#if DISS_MODE == 2
        // Efficiency eta of particle acceleration from local conditions (relativistic-shock plasma simulations,
        // Sironi & Spitkovsky 2009, 2011): weakly magnetised shocks accelerate (eta ~ exp(-sigma / SIGC)); strongly
        // magnetised ones only when the field runs within ~34 deg of the flow (subluminal). The rest of the heat goes
        // to particles too cold for X-rays. Guesses for SIGC, ETA_SUB: tune against the Crab.
        const float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
        const float sig = 0.5f * B2 * (GAM - 1.f) / (GAM * p);  // magnetic energy / enthalpy
        const float vb = u[1] * u[5] + u[2] * u[6] + u[3] * u[7];
        const float c2 = vb * vb / fmaxf((u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) * B2, 1e-30f);
        float eta = fmaxf(__expf(-sig / DISS_SIGC), c2 > 0.687f ? DISS_ETA_SUB : 0.f);
#if DISS_J0_ON
        // Strong-jump selection (2026-12-09): diffusive shock acceleration makes X-ray particles at strong shocks;
        // weak dissipation (grid-scale turbulent mixing, weak shocks) heats without them. Shock strength without a
        // stencil: the entropy jump this step scaled to one crossing of a 3-cell shock layer, ln J = ln(s / s_a)
        // * 3 dx / (|v| dt), so it does not depend on the time step or on how many steps the shock takes. Weight 0
        // below J = DISS_J0, 1 at DISS_J0^2 (guess; the cold wind at the termination shock jumps > 1000x).
        {
            // crossing speed: at least the sound speed (a shock moves through the gas at least that fast)
            const float vm = fmaxf(sqrtf(u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / r, sqrtf(GAM * p / r));
            const float lnJ = __logf(s / sa) * 3.f * dx / (fmaxf(vm, 0.05f) * dt);
            const float wj = fminf(fmaxf(lnJ / __logf(DISS_J0) - 1.f, 0.f), 1.f);
            // Re-acceleration (GOALS.md 10 B, 2026-12-09): the weak dissipation (grid-scale turbulent cascade) drives
            // stochastic acceleration of the particles already there. A share DISS_ETA_T of it goes to the radiating
            // population as fresh energy (guess, sub-grid). DISS_ETA_T = 0: strong shocks only.
            eta *= wj + (1.f - wj) * DISS_ETA_T;
        }
#endif
        // Two populations: radiating (X-ray) particles hold energy share f (tracer DISS_IDX - 1, stored rho f) and
        // have energy-weighted age tau; the rest of the pressure is cold. Fresh radiating energy eta dQ has age 0.
        // only pulsar-wind pairs join the radiating population (ejecta electrons stay thermal): weight s_w
        const float ex = u[DISS_IDX - 1] / r * pa, add = eta * fminf(fmaxf(u[NBASE] / r, 0.f), 1.f) * (p - pa);
        if (ex + add > 0.f) u[ti] *= ex / (ex + add);
        u[DISS_IDX - 1] = r * (ex + add) / p;
#else
        u[ti] *= pa / p;
#endif
    }
    u[DISS_IDX] = r * s;
#endif
}
__device__ __forceinline__ int wrapi(int a, int n, int per) {
    if (per) { a %= n; if (a < 0) a += n; return a; }
    return a < 0 ? 0 : (a >= n ? n - 1 : a);
}
__device__ __forceinline__ float mc(float dl, float dr) {
    float s = (dl > 0.f ? 1.f : (dl < 0.f ? -1.f : 0.f)) + (dr > 0.f ? 1.f : (dr < 0.f ? -1.f : 0.f));
    float a = fabsf(dl), b = fabsf(dr);
    return 0.5f * s * fminf(fminf(0.5f * (a + b), 2.f * a), 2.f * b);
}

// Packed conserved storage (CPACK, math review 2026-12-09): B and psi are identical in U and W after every cell
// update, so the conserved arrays keep only D, S, tau and the tracers (NV - 4 slots); B and psi live in W.
#if CPACK
#define CSTORE(v) ((v) < 5 || (v) >= 9)
#define CI(v) ((v) < 5 ? (v) : (v) - 4)
#else
#define CSTORE(v) true
#define CI(v) (v)
#endif
#if REL
// ---------------- Special-relativistic MHD (c = 1), GOALS.md section 10 C, 2026-12-09.
// Primitives: rho (rest frame), v, p, B (lab), psi, scalars s. Conserved: D = rho g, S = (w g^2 + B^2) v - (v.B) B,
// tau = E - D (total energy without rest mass, for float32 precision), B, psi, D s. w = rho h = rho + GAM/(GAM-1) p.
// Fluxes: Del Zanna et al. 2003 (A&A 400, 397). Primitive recovery: 1D Newton in W = w g^2 (Mignone & McKinney
// 2007, MNRAS 378, 1118), started from the cell's previous primitives.
__device__ __forceinline__ void rel_speeds(const float* W, int d, float& lm, float& lp) {
    const float r = W[0], p = W[4], vn = W[1 + d];
    const float v2 = fminf(W[1] * W[1] + W[2] * W[2] + W[3] * W[3], 1.f - 1e-7f);
    const float B2 = W[5] * W[5] + W[6] * W[6] + W[7] * W[7], vb = W[1] * W[5] + W[2] * W[6] + W[3] * W[7];
    const float wg = r + GAM / (GAM - 1.f) * p, b2 = B2 * (1.f - v2) + vb * vb;
    // a2 = cs2 + ca2 - cs2 ca2 with cs2 = GAM p / wg, ca2 = b2 / (wg + b2): since 1 - a2 = (1 - cs2)(1 - ca2), exactly
    // a2 = (GAM p + b2) / (wg + b2). One division instead of two, no cancellation (2026-12-09).
    const float a2 = fminf((GAM * p + b2) / (wg + b2), 1.f - 1e-7f);
    const float den = 1.f / (1.f - v2 * a2);
    const float sq = sqrtf(fmaxf(a2 * (1.f - v2) * ((1.f - v2 * a2) - vn * vn * (1.f - a2)), 0.f));
    lm = fmaxf((vn * (1.f - a2) - sq) * den, -1.f);
    lp = fminf((vn * (1.f - a2) + sq) * den, 1.f);
}
__device__ __forceinline__ float rel_smax(const float* W) {
    // For the isotropic fast-speed bound used by rel_speeds, max(-lm, lp)
    // increases with |v_n|. Evaluate only max(|vx|, |vy|, |vz|).
    // This identity does not replace direction-specific face wave speeds.
    const float r = W[0], p = W[4];
    const float vn = fmaxf(fabsf(W[1]), fmaxf(fabsf(W[2]), fabsf(W[3])));
    const float v2 = fminf(W[1] * W[1] + W[2] * W[2] + W[3] * W[3], 1.f - 1e-7f);
    const float B2 = W[5] * W[5] + W[6] * W[6] + W[7] * W[7], vb = W[1] * W[5] + W[2] * W[6] + W[3] * W[7];
    const float wg = r + GAM / (GAM - 1.f) * p, b2 = B2 * (1.f - v2) + vb * vb;
    const float a2 = fminf((GAM * p + b2) / (wg + b2), 1.f - 1e-7f);
    const float den = 1.f / (1.f - v2 * a2);
    const float sq = sqrtf(fmaxf(a2 * (1.f - v2) * ((1.f - v2 * a2) - vn * vn * (1.f - a2)), 0.f));
    return fminf((vn * (1.f - a2) + sq) * den, 1.f);  // math review 2026-12-09
}
#endif
__device__ __forceinline__ float cfast(const float* W, int d) {
    float r = W[0], a2 = GAM * W[4] / r;
    float b2 = (W[5] * W[5] + W[6] * W[6] + W[7] * W[7]) / r, bn2 = W[5 + d] * W[5 + d] / r;
    float s = a2 + b2;
    return sqrtf(0.5f * (s + sqrtf(fmaxf(s * s - 4.f * a2 * bn2, 0.f))));
}
// Flux and conserved state of primitive W along direction d (psi and B_n flux set by the caller).
__device__ __forceinline__ void flux(const float* W, int d, float* F, float* U) {
#if REL
    const float r = W[0], p = W[4], vn = W[1 + d], bnn = W[5 + d];
    const float v2 = fminf(W[1] * W[1] + W[2] * W[2] + W[3] * W[3], 1.f - 1e-7f);
    const float B2 = W[5] * W[5] + W[6] * W[6] + W[7] * W[7], vb = W[1] * W[5] + W[2] * W[6] + W[3] * W[7];
    const float gi2 = 1.f - v2, g = rsqrtf(gi2), g2 = g * g;
    const float kpp = GAM / (GAM - 1.f) * p, wg = r + kpp;  // D g hm1 = g^2 kp p: no 1 / r (2026-12-09)
    const float D = r * g;
    const float A = wg * g2 + B2;
    U[0] = D;
    #pragma unroll
    for (int m = 0; m < 3; m++) U[1 + m] = A * W[1 + m] - vb * W[5 + m];
    // tau = w g^2 - p + B^2/2 + (v^2 B^2 - (v.B)^2)/2 - D, with w g^2 - D = D (g - 1 + g hm1), g - 1 = g^2 v2 / (g + 1)
    U[4] = D * g2 * v2 / (g + 1.f) + g2 * kpp - p + 0.5f * B2 * (1.f + v2) - 0.5f * vb * vb;
    U[5] = W[5]; U[6] = W[6]; U[7] = W[7]; U[8] = W[8];
    const float pt = p + 0.5f * (B2 * gi2 + vb * vb);  // p + b^2 / 2
    F[0] = D * vn;
    #pragma unroll
    for (int m = 0; m < 3; m++) F[1 + m] = U[1 + m] * vn - (W[5 + m] * gi2 + vb * W[1 + m]) * bnn;  // - b_m B_n / g
    F[1 + d] += pt;
    F[4] = U[1 + d] - D * vn;
    F[5] = vn * W[5] - W[1] * bnn; F[6] = vn * W[6] - W[2] * bnn; F[7] = vn * W[7] - W[3] * bnn;
    F[8] = 0.f;
    #pragma unroll
    for (int v = NBASE; v < NV; v++) { U[v] = D * W[v]; F[v] = D * W[v] * vn; }
#else
    float r = W[0], vx = W[1], vy = W[2], vz = W[3], p = W[4], bx = W[5], by = W[6], bz = W[7];
    float vn = W[1 + d], bnn = W[5 + d];
    float B2 = bx * bx + by * by + bz * bz, pt = p + 0.5f * B2;
    float E = p / (GAM - 1.f) + 0.5f * r * (vx * vx + vy * vy + vz * vz) + 0.5f * B2;
    float vb = vx * bx + vy * by + vz * bz;
    U[0] = r; U[1] = r * vx; U[2] = r * vy; U[3] = r * vz; U[4] = E; U[5] = bx; U[6] = by; U[7] = bz; U[8] = W[8];
    F[0] = r * vn;
    F[1] = r * vx * vn - bx * bnn; F[2] = r * vy * vn - by * bnn; F[3] = r * vz * vn - bz * bnn;
    F[1 + d] += pt;
    F[4] = (E + pt) * vn - bnn * vb;
    F[5] = vn * bx - vx * bnn; F[6] = vn * by - vy * bnn; F[7] = vn * bz - vz * bnn;
    F[8] = 0.f;
    #pragma unroll
    for (int v = NBASE; v < NV; v++) { U[v] = r * W[v]; F[v] = r * W[v] * vn; }
#endif
}

// Rotation-invariant limiting of the vectors v (1-3) and B (5-7): one MC-like limiter on the whole vector,
// built only from norms and dot products, so it does not depend on the grid axes. Overwrites those WL, WR entries.
__device__ __forceinline__ void vec_limit(const float q[4][NV], float* WL, float* WR) {
    #pragma unroll
    for (int b0 = 1; b0 <= 5; b0 += 4) {
        #pragma unroll
        for (int side = 0; side < 2; side++) {
            int c0 = side == 0 ? 1 : 2;  // cell whose slope is needed (q[1] for WL, q[2] for WR)
            float dl[3], dr[3], ll = 0.f, rr = 0.f, lr = 0.f;
            #pragma unroll
            for (int m = 0; m < 3; m++) {
                dl[m] = q[c0][b0 + m] - q[c0 - 1][b0 + m]; dr[m] = q[c0 + 1][b0 + m] - q[c0][b0 + m];
                ll += dl[m] * dl[m]; rr += dr[m] * dr[m]; lr += dl[m] * dr[m];
            }
            float cc = 0.25f * (ll + rr + 2.f * lr);  // |centred slope|^2
            float lim = 0.f;
            if (lr > 0.f && cc > 0.f) lim = fminf(1.f, 2.f * sqrtf(fminf(ll, rr) / cc));
            #pragma unroll
            for (int m = 0; m < 3; m++) {
                float sl = lim * 0.5f * (dl[m] + dr[m]);
                if (side == 0) WL[b0 + m] = q[1][b0 + m] + 0.5f * sl; else WR[b0 + m] = q[2][b0 + m] - 0.5f * sl;
            }
        }
    }
}

// Total-pressure reconstruction (agent derivation, 2026-12-08): reconstruct P = p + B^2/2 with MC, then recover the
// face gas pressure from the face field (normal component = GLM b_f). Keeps p + B^2/2 consistent across a jet wall.
// Falls back to the ordinary gas-pressure reconstruction on both sides if either recovered pressure is bad.
__device__ __forceinline__ float dPt(const float* a, const float* b) {  // P_b - P_a without forming large totals
    return (b[4] - a[4]) + 0.5f * ((b[5] + a[5]) * (b[5] - a[5]) + (b[6] + a[6]) * (b[6] - a[6]) + (b[7] + a[7]) * (b[7] - a[7]));
}
__device__ __forceinline__ void ptot_recon(const float q[4][NV], float* WL, float* WR, int d, float ch, float p_floor) {
    float bn = 0.5f * (WL[5 + d] + WR[5 + d]) - 0.5f * (WR[8] - WL[8]) / ch;
    float d01 = dPt(q[0], q[1]), d12 = dPt(q[1], q[2]), d23 = dPt(q[2], q[3]);
    float pL = q[1][4] + 0.5f * mc(d01, d12), pR = q[2][4] - 0.5f * mc(d12, d23);
    #pragma unroll
    for (int m = 0; m < 3; m++) {
        float bl = m == d ? bn : WL[5 + m], br = m == d ? bn : WR[5 + m];
        pL -= 0.5f * (bl + q[1][5 + m]) * (bl - q[1][5 + m]);
        pR -= 0.5f * (br + q[2][5 + m]) * (br - q[2][5 + m]);
    }
    if (isfinite(pL) && isfinite(pR) && pL > p_floor && pR > p_floor) { WL[4] = pL; WR[4] = pR; }
}

// Flux through the face between cells c-1 and c along d (c given by face index i, j, k), all NV values.
__device__ __forceinline__ void face_flux(const float* __restrict__ W, int d, int i, int j, int k, int nz, int ny,
                                          int nx, int per, float ch, float rho_floor, float p_floor, float* Fo) {
    long S = (long)nz * ny * nx;
    float WL[NV], WR[NV];
    {
        float q[4][NV];
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int o = m - 2;
            int ii = d == 0 ? wrapi(i + o, nx, per) : i, jj = d == 1 ? wrapi(j + o, ny, per) : j,
                kk = d == 2 ? wrapi(k + o, nz, per) : k;
            long c = ((long)kk * ny + jj) * nx + ii;
            #pragma unroll
            for (int v = 0; v < NV; v++) q[m][v] = __ldg(W + v * S + c);
        }
        #pragma unroll
        for (int v = 0; v < NV; v++) {
            WL[v] = q[1][v] + 0.5f * mc(q[1][v] - q[0][v], q[2][v] - q[1][v]);
            WR[v] = q[2][v] - 0.5f * mc(q[2][v] - q[1][v], q[3][v] - q[2][v]);
        }
#if VLIM
        vec_limit(q, WL, WR);
#endif
#if PTOT
        ptot_recon(q, WL, WR, d, ch, p_floor);
#endif
    }
    WL[0] = fmaxf(WL[0], rho_floor); WR[0] = fmaxf(WR[0], rho_floor);
    WL[4] = fmaxf(WL[4], p_floor); WR[4] = fmaxf(WR[4], p_floor);
    float bn = 0.5f * (WL[5 + d] + WR[5 + d]) - 0.5f * (WR[8] - WL[8]) / ch;
    float ps = 0.5f * (WL[8] + WR[8]) - 0.5f * ch * (WR[5 + d] - WL[5 + d]);
    WL[5 + d] = bn; WR[5 + d] = bn;
    float cL = cfast(WL, d), cR = cfast(WR, d);
    float sL = fminf(fminf(WL[1 + d] - cL, WR[1 + d] - cR), 0.f);
    float sR = fmaxf(fmaxf(WL[1 + d] + cL, WR[1 + d] + cR), 0.f);
    float inv = 1.f / fmaxf(sR - sL, 1e-12f);
    float FL[NV], UL[NV];
    flux(WL, d, FL, UL);
    #pragma unroll
    for (int v = 0; v < NV; v++) Fo[v] = (sR * FL[v] - sL * sR * UL[v]) * inv;
    flux(WR, d, FL, UL);
    #pragma unroll
    for (int v = 0; v < NV; v++) Fo[v] += (-sL * FL[v] + sL * sR * UL[v]) * inv;
    Fo[5 + d] = ps;
    Fo[8] = ch * ch * bn;
}

// One RK stage in one pass: each cell computes its 6 face fluxes (each face is computed by both neighbours:
// ~2x the arithmetic, but no flux arrays through memory), then the same update as `update`.
extern "C" __global__ void stage(const float* __restrict__ W, const float* __restrict__ U0, const float* __restrict__ Us,
                                 float* __restrict__ Un, float* __restrict__ Wo, float dt, float a, float b, int last,
                                 float dx, float damp, const float* __restrict__ Uw, float r_inj, float x0, int wo, int wn, float* smax,
                                 int nz, int ny, int nx, int per, float ch, float rho_floor, float p_floor, int cool_idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y,
        k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    long S = (long)nz * ny * nx, c = ((long)k * ny + j) * nx + i;
    float L[NV], Fo[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) L[v] = 0.f;
    #pragma unroll 1
    for (int d = 0; d < 3; d++) {
        face_flux(W, d, i, j, k, nz, ny, nx, per, ch, rho_floor, p_floor, Fo);
        #pragma unroll
        for (int v = 0; v < NV; v++) L[v] += Fo[v];
        face_flux(W, d, i + (d == 0), j + (d == 1), k + (d == 2), nz, ny, nx, per, ch, rho_floor, p_floor, Fo);
        #pragma unroll
        for (int v = 0; v < NV; v++) L[v] -= Fo[v];
    }
    float u[NV];
    float idx_ = 1.f / dx;
    #pragma unroll
    for (int v = 0; v < NV; v++) u[v] = a * U0[v * S + c] + b * (Us[v * S + c] + dt * L[v] * idx_);
    if (last) {
        u[8] *= damp;
        if (cool_idx >= 0) u[cool_idx] += u[0] * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]) * dt; diss_age(u, cool_idx, rho_floor, p_floor, dt, dx);
        if (r_inj > 0.f) {
            // Wind template: a small cube of wn^3 cells starting at cell wo on each axis (2026-12-09; was the
            // whole grid). Outside the cube the source weight is ~0, so those cells skip the source.
            const int wa = i - wo, wb = j - wo, wc_ = k - wo;
            const bool win_ = wa >= 0 && wb >= 0 && wc_ >= 0 && wa < wn && wb < wn && wc_ < wn;
            const long WS = (long)wn * wn * wn, cw = win_ ? ((long)wc_ * wn + wb) * wn + wa : 0;
            float x = (i + 0.5f) * dx + x0, y = (j + 0.5f) * dx + x0, z = (k + 0.5f) * dx + x0;
#if WSM_ON
            // Smooth wind source: blend toward the wind state with a weight that depends only on r (no staircase).
            float f = 0.5f * (1.f - tanhf((sqrtf(x * x + y * y + z * z) - r_inj) / (WSM * dx)));
            if (win_ && f > 1e-4f) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] += f * (Uw[v * WS + cw] - u[v]);
            }
#else
            if (win_ && x * x + y * y + z * z < r_inj * r_inj) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] = Uw[v * WS + cw];
            }
#endif
        }
    }
    float w[NV];
    float r = fmaxf(u[0], rho_floor);
    w[0] = r; w[1] = u[1] / r; w[2] = u[2] / r; w[3] = u[3] / r;
    float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
    w[4] = fmaxf((GAM - 1.f) * (u[4] - 0.5f * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / r - 0.5f * B2), p_floor);
    w[5] = u[5]; w[6] = u[6]; w[7] = u[7]; w[8] = u[8];
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] / r;
    #pragma unroll
    for (int v = 0; v < NV; v++) { Un[v * S + c] = u[v]; Wo[v * S + c] = w[v]; }
    float sm = fmaxf(fmaxf(fabsf(w[1]) + cfast(w, 0), fabsf(w[2]) + cfast(w, 1)), fabsf(w[3]) + cfast(w, 2));
    atomicMax((int*)smax, __float_as_int(sm));
}

// HLL flux of two face states (B_n already the common GLM value). Psi and B_n fluxes are set by the caller.
template <int d>
__device__ __forceinline__ void hll_flux(const float* WL, const float* WR, float* Fo) {
    // Wave speeds first, then each side's flux added into Fo in turn: only one side's F and U (2 NV floats) are live
    // at a time instead of 4 NV (register pressure, 2026-12-09). Same sum, different rounding order.
#if REL
    float lmL, lpL, lmR, lpR;
    rel_speeds(WL, d, lmL, lpL);
    rel_speeds(WR, d, lmR, lpR);
    float sL = fminf(fminf(lmL, lmR), 0.f), sR = fmaxf(fmaxf(lpL, lpR), 0.f);
#else
    float cL = cfast(WL, d), cR = cfast(WR, d);
    float sL = fminf(fminf(WL[1 + d] - cL, WR[1 + d] - cR), 0.f);
    float sR = fmaxf(fmaxf(WL[1 + d] + cL, WR[1 + d] + cR), 0.f);
#endif
    float inv = 1.f / fmaxf(sR - sL, 1e-12f);
    float F[NV], U[NV];
    flux(WL, d, F, U);
    #pragma unroll
    for (int v = 0; v < NV; v++) Fo[v] = (sR * F[v] - sL * sR * U[v]) * inv;
    flux(WR, d, F, U);
    #pragma unroll
    for (int v = 0; v < NV; v++) Fo[v] += (-sL * F[v] + sL * sR * U[v]) * inv;
}

// HLLD flux (Miyoshi & Kusano 2005) in the compact form derived by the maths agent (2026-12-08): only the state at
// x/t = 0 is built, and its flux follows from the jump relations with the common star total pressure P. Every
// branch (supersonic left/right, outer star, inner star) ends in the same scalar flux formula: a supersonic side is
// that formula with (S_M, P) = (u, p_T) of the side. Returns false if the fan is not admissible.
template <int d>
__device__ __forceinline__ bool hlld_flux(const float* WL, const float* WR, float* Fo) {
    const int t1 = (d + 1) % 3, t2 = (d + 2) % 3;
    const float b = WL[5 + d], b2 = b * b;
    const float rL = WL[0], uL = WL[1 + d], aL = WL[1 + t1], cL = WL[1 + t2], gL = WL[5 + t1], hL = WL[5 + t2];
    const float rR = WR[0], uR = WR[1 + d], aR = WR[1 + t1], cR = WR[1 + t2], gR = WR[5 + t1], hR = WR[5 + t2];
    const float BL2 = b2 + gL * gL + hL * hL, BR2 = b2 + gR * gR + hR * hR;
    const float ptL = WL[4] + 0.5f * BL2, ptR = WR[4] + 0.5f * BR2;
    const float EL = WL[4] * (1.f / (GAM - 1.f)) + 0.5f * (rL * (uL * uL + aL * aL + cL * cL) + BL2);
    const float ER = WR[4] * (1.f / (GAM - 1.f)) + 0.5f * (rR * (uR * uR + aR * aR + cR * cR) + BR2);
    const float fL = cfast(WL, d), fR = cfast(WR, d);
    const float SL = fminf(uL - fL, uR - fR), SR = fmaxf(uL + fL, uR + fR);
    float rho, Sm, Pt, T1, T2, G1, G2, E;
    bool left, ok = true;
    if (SL >= 0.f || SR <= 0.f) {  // supersonic: the upwind side's own physical flux
        left = SL >= 0.f;
        rho = left ? rL : rR; Sm = left ? uL : uR; Pt = left ? ptL : ptR;
        T1 = left ? aL : aR; T2 = left ? cL : cR; G1 = left ? gL : gR; G2 = left ? hL : hR; E = left ? EL : ER;
    } else {
        const float qL = rL * (SL - uL), qR = rR * (SR - uR);
        Sm = (qR * uR - qL * uL + ptL - ptR) / (qR - qL);
        Pt = ptL + qL * (Sm - uL);
        const float hsL = SL - Sm, hsR = SR - Sm;
        const float rsL = qL / hsL, rsR = qR / hsR;
        const float DL = qL * hsL - b2, DR = qR * hsR - b2;
        const float KL = fabsf(DL) > 1e-6f * (fabsf(qL * hsL) + b2) ? (Sm - uL) / DL : 0.f;
        const float KR = fabsf(DR) > 1e-6f * (fabsf(qR * hsR) + b2) ? (Sm - uR) / DR : 0.f;
        const float mL = 1.f + qL * KL, mR = 1.f + qR * KR;
        const float a_sL = aL - b * KL * gL, c_sL = cL - b * KL * hL, g_sL = mL * gL, h_sL = mL * hL;
        const float a_sR = aR - b * KR * gR, c_sR = cR - b * KR * hR, g_sR = mR * gR, h_sR = mR * hR;
        left = Sm >= 0.f;
        rho = left ? rsL : rsR;
        const float da = left ? SL - uL : SR - uR, ha = left ? hsL : hsR, ua = left ? uL : uR;
        const float Hs_a = left ? a_sL * g_sL + c_sL * h_sL : a_sR * g_sR + c_sR * h_sR;  // transverse v*.B*
        const float Ha = ua * b + (left ? aL * gL + cL * hL : aR * gR + cR * hR);
        E = (da * (left ? EL : ER) - (left ? ptL : ptR) * ua + Pt * Sm + b * (Ha - Sm * b - Hs_a)) / ha;
        T1 = left ? a_sL : a_sR; T2 = left ? c_sL : c_sR; G1 = left ? g_sL : g_sR; G2 = left ? h_sL : h_sR;
        if (Sm * Sm * rho < b2) {  // inner (Alfven-rotated) state: |S_M| < |b| / sqrt(rho*_a)
            const float sqL = sqrtf(rsL), sqR = sqrtf(rsR), eta = b >= 0.f ? 1.f : -1.f, iv = 1.f / (sqL + sqR);
            const float N1 = (sqL * a_sL + sqR * a_sR + eta * (g_sR - g_sL)) * iv;
            const float N2 = (sqL * c_sL + sqR * c_sR + eta * (h_sR - h_sL)) * iv;
            const float ep = left ? -eta * sqL : eta * sqR;  // eps_a * eta * sqrt(rho*_a)
            const float M1 = G1 - ep * (N1 - T1), M2 = G2 - ep * (N2 - T2);
            E += ep * (Hs_a - N1 * M1 - N2 * M2);
            T1 = N1; T2 = N2; G1 = M1; G2 = M2;
        }
        ok = rsL > 0.f && rsR > 0.f;
    }
    const float Fr = rho * Sm;
    Fo[0] = Fr;
    Fo[1 + d] = Fr * Sm + Pt - b2;
    Fo[1 + t1] = Fr * T1 - b * G1;
    Fo[1 + t2] = Fr * T2 - b * G2;
    Fo[4] = (E + Pt) * Sm - b * (Sm * b + T1 * G1 + T2 * G2);
    Fo[5 + d] = 0.f;
    Fo[5 + t1] = Sm * G1 - b * T1;
    Fo[5 + t2] = Sm * G2 - b * T2;
    Fo[8] = 0.f;
    #pragma unroll
    for (int v = NBASE; v < NV; v++) Fo[v] = (left ? WL[v] : WR[v]) * Fr;
    return ok && isfinite(Fo[0]) && isfinite(Fo[1 + d]) && isfinite(Fo[4]) && isfinite(Fo[5 + t1]);
}

// Rare fallback, kept out of line so its registers do not count against the main path.
template <int d>
__device__ __noinline__ void hll_fallback(const float* WL, const float* WR, float* Fo) { hll_flux<d>(WL, WR, Fo); }

// The face direction d is a compile-time constant: with a runtime d, indexing like WL[5 + d] forced the state
// arrays into local memory (176 B per thread) and made this kernel ~4x slower than its memory traffic allows.
// One face flux from the 4 cells around it along d (q[0..3]): reconstruction, GLM, Riemann solver.
template <int d>
__device__ __forceinline__ void face_q(const float q[4][NV], float ch, float rho_floor, float p_floor, float* Fo,
                                       const float* s1, const float* s2) {
    // s1, s2: the centre states the slopes are added to. q[1], q[2] for RK2; the half-step MUSCL-Hancock
    // predictions W* for the MH corrector (slopes still from the time-n stencil q).
    float WL[NV], WR[NV];
#if ORD1
    // VL2 predictor (2026-12-09): first-order states, no slopes (Stone & Gardiner 2009)
    #pragma unroll
    for (int v = 0; v < NV; v++) { WL[v] = q[1][v]; WR[v] = q[2][v]; }
#else
    #pragma unroll
    for (int v = 0; v < NV; v++) {
        WL[v] = s1[v] + 0.5f * mc(q[1][v] - q[0][v], q[2][v] - q[1][v]);
        WR[v] = s2[v] - 0.5f * mc(q[2][v] - q[1][v], q[3][v] - q[2][v]);
    }
#if VLIM
    vec_limit(q, WL, WR);
#endif
#if PTOT
    ptot_recon(q, WL, WR, d, ch, p_floor);
#endif
#endif
    WL[0] = fmaxf(WL[0], rho_floor); WR[0] = fmaxf(WR[0], rho_floor);
    WL[4] = fmaxf(WL[4], p_floor); WR[4] = fmaxf(WR[4], p_floor);
#if REL
    if (WL[1] * WL[1] + WL[2] * WL[2] + WL[3] * WL[3] > 0.9999f) { WL[1] = s1[1]; WL[2] = s1[2]; WL[3] = s1[3]; }
    if (WR[1] * WR[1] + WR[2] * WR[2] + WR[3] * WR[3] > 0.9999f) { WR[1] = s2[1]; WR[2] = s2[2]; WR[3] = s2[3]; }
#endif
    float bn = 0.5f * (WL[5 + d] + WR[5 + d]) - 0.5f * (WR[8] - WL[8]) / ch;
    float ps = 0.5f * (WL[8] + WR[8]) - 0.5f * ch * (WR[5 + d] - WL[5 + d]);
    WL[5 + d] = bn; WR[5 + d] = bn;
#if HLLD
    if (!hlld_flux<d>(WL, WR, Fo)) hll_flux<d>(WL, WR, Fo);
#else
    hll_flux<d>(WL, WR, Fo);
#endif
    Fo[5 + d] = ps;
    Fo[8] = ch * ch * bn;
}

template <int d>
__device__ __forceinline__ void faces_body(const float* __restrict__ W, float* __restrict__ F, int nz, int ny, int nx,
                                           int per, float ch, float rho_floor, float p_floor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y,
        k = blockIdx.z * blockDim.z + threadIdx.z;
    int fx = nx + (d == 0), fy = ny + (d == 1), fz = nz + (d == 2);
    if (i >= fx || j >= fy || k >= fz) return;
    long S = (long)nz * ny * nx;
    float q[4][NV];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        int o = m - 2;
        int ii = d == 0 ? wrapi(i + o, nx, per) : i, jj = d == 1 ? wrapi(j + o, ny, per) : j,
            kk = d == 2 ? wrapi(k + o, nz, per) : k;
        long c = ((long)kk * ny + jj) * nx + ii;
        #pragma unroll
        for (int v = 0; v < NV; v++) q[m][v] = W[v * S + c];
    }
    float Fo[NV];
    face_q<d>(q, ch, rho_floor, p_floor, Fo, q[1], q[2]);
    long FS = (long)(nz + 1) * (ny + 1) * (nx + 1);
    long f = ((long)k * (ny + 1) + j) * (nx + 1) + i;
    #pragma unroll
    for (int v = 0; v < NV; v++) F[v * FS + f] = Fo[v];
}
#define FACES_K(D) extern "C" __global__ void faces##D(const float* __restrict__ W, float* __restrict__ F, int nz,     int ny, int nx, int per, float ch, float rho_floor, float p_floor) {     faces_body<D>(W, F, nz, ny, nx, per, ch, rho_floor, p_floor); }
FACES_K(0)
FACES_K(1)
FACES_K(2)

// Primitive state of cell g from the conserved array U: identical formulas and floors to finish_cell, so the march
// kernel can read U directly and the primitive copy never has to go through memory.
__device__ __forceinline__ void load_prim(const float* __restrict__ U, long g, long S, float rho_floor, float p_floor,
                                          float* w) {
    float u[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) u[v] = U[v * S + g];
    float r = fmaxf(u[0], rho_floor);
    float ir = 1.f / r;
    w[0] = r; w[1] = u[1] * ir; w[2] = u[2] * ir; w[3] = u[3] * ir;
    float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
    w[4] = fmaxf((GAM - 1.f) * (u[4] - 0.5f * (u[1] * w[1] + u[2] * w[2] + u[3] * w[3]) - 0.5f * B2), p_floor);
    w[5] = u[5]; w[6] = u[6]; w[7] = u[7]; w[8] = u[8];
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] * ir;
}

#if REL
// Conserved u -> primitives w; wg0: the cell's previous primitives (Newton start). Returns false on failure (then
// the previous velocity is kept and the pressure floored).
__device__ __forceinline__ bool rel_c2p(const float* u, const float* wg0, float* w, float rho_floor, float p_floor, int* nit = nullptr) {
    const float D = fmaxf(u[0], rho_floor), tau = u[4];
    const float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
    const float S2 = u[1] * u[1] + u[2] * u[2] + u[3] * u[3], SB = u[1] * u[5] + u[2] * u[6] + u[3] * u[7];
    const float SB2 = SB * SB, kq = (GAM - 1.f) / GAM;
    // Unknown x = W - D >= 0 (the rest mass taken out, so cold gas keeps its pressure digits in float32).
    // p = kq ((1 - v^2) W - D / g) = kq ((1 - v^2) x - D gi v^2 / (1 + gi)),  gi = 1 / g.
    float v2g = fminf(wg0[1] * wg0[1] + wg0[2] * wg0[2] + wg0[3] * wg0[3], 1.f - 1e-6f);
    const float gg = rsqrtf(1.f - v2g);  // previous Lorentz factor; W - D = rho g (g - 1) + kp p g^2
    float x = fmaxf(wg0[0] * (gg - 1.f) * gg + GAM / (GAM - 1.f) * wg0[4] * gg * gg, 0.f);
    // Safeguarded Newton: the root lies in (0, GAM tau] (f > 0 above, since p <= kq x and the field terms >= 0).
    float lo = 0.f, hi = fmaxf(1.01f * GAM * tau, 1e-30f);
    x = fminf(x, hi);
    bool ok = false;
    float v2 = 0.f, W = D + x;
    int it = 0;
    #pragma unroll 1
    for (; it < C2P_IT; it++) {
        // Reciprocals once per iteration (2026-12-09): 5 special-function ops instead of 8, and no W^6 product
        // (it overflowed float above W ~ 2e6).
        W = D + x;
        const float iW = 1.f / W, iWB = 1.f / (W + B2), iW2 = iW * iW, iWB2 = iWB * iWB;
        v2 = (S2 + SB2 * (B2 + 2.f * W) * iW2) * iWB2;
        float xn;
        if (!(v2 < 1.f - 1e-7f)) {  // W too small for this momentum: bisect upward
            lo = x;
            xn = 0.5f * (lo + hi);
        } else {
            const float g = rsqrtf(1.f - v2), gi = (1.f - v2) * g;
            const float pr = kq * ((1.f - v2) * x - D * gi * v2 / (1.f + gi));
            const float f = x - pr + 0.5f * B2 * (1.f + v2) - 0.5f * SB2 * iW2 - tau;
#if C2P_NEW
            // Math review 2026-12-09: accept a root before making x a bracket end. The old order set hi = x, then
            // rejected the Newton step xn = x as not strictly inside (lo, hi) and bisected ~20 more times.
            if (f == 0.f) { ok = true; break; }
#else
            if (f < 0.f) lo = x; else hi = x;
#endif
            const float iW3 = iW2 * iW;
            // dv2/dW = -2 / (W + B2) (v2 + SB2 / W^3): exact, same as the expanded form (math review)
            const float dv2 = -2.f * iWB * (v2 + SB2 * iW3);
            const float dp = kq * ((1.f - v2) + dv2 * (0.5f * D * g - W));
            const float df = 1.f - dp + 0.5f * B2 * dv2 + SB2 * iW3;
            xn = x - f / df;
#if C2P_NEW
            if (isfinite(df) && df > 0.f && xn >= lo && xn <= hi && fabsf(xn - x) <= 1e-6f * x + 1e-30f) {
                x = xn; ok = true; break;
            }
            if (f < 0.f) lo = x; else hi = x;
#endif
            if (!(xn > lo && xn < hi)) xn = 0.5f * (lo + hi);
        }
        const float dx = fabsf(x - xn);
        x = xn;
        if (dx <= 1e-6f * x + 1e-30f || hi - lo <= 1e-6f * x) { ok = true; break; }
    }
    if (nit) *nit = it + 1;
    W = D + x;
    const float iWB = 1.f / (W + B2), SBW = SB / W;
    w[1] = (u[1] + SBW * u[5]) * iWB; w[2] = (u[2] + SBW * u[6]) * iWB; w[3] = (u[3] + SBW * u[7]) * iWB;
    v2 = w[1] * w[1] + w[2] * w[2] + w[3] * w[3];
    if (!(v2 < 1.f - 1e-7f) || !isfinite(W)) {
        ok = false;
        w[1] = wg0[1]; w[2] = wg0[2]; w[3] = wg0[3];
        v2 = w[1] * w[1] + w[2] * w[2] + w[3] * w[3];
        if (v2 > 1.f - 1e-6f) { const float sc = sqrtf((1.f - 1e-6f) / v2); w[1] *= sc; w[2] *= sc; w[3] *= sc; v2 = 1.f - 1e-6f; }
    }
    const float gi = sqrtf(1.f - v2);
    w[0] = fmaxf(D * gi, rho_floor);
    w[4] = isfinite(x) ? fmaxf(kq * ((1.f - v2) * x - D * gi * v2 / (1.f + gi)), p_floor) : p_floor;
    w[5] = u[5]; w[6] = u[6]; w[7] = u[7]; w[8] = u[8];
    const float iD = 1.f / D;
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] * iD;
    return ok;
}

// Cooling tracer and the particle law with relativistic primitives (comoving b^2, rest density, proper time).
__device__ __forceinline__ void rel_sources(float* u, float* w, int ti, float dt, float dx) {
    const float v2 = w[1] * w[1] + w[2] * w[2] + w[3] * w[3], gi2 = fmaxf(1.f - v2, 1e-7f);
    const float B2 = w[5] * w[5] + w[6] * w[6] + w[7] * w[7], vb = w[1] * w[5] + w[2] * w[6] + w[3] * w[7];
    const float b2 = B2 * gi2 + vb * vb;
    const float D = u[0];
    if (ti >= 0) u[ti] += D * b2 * dt * sqrtf(gi2);  // d tau / d(proper time) = b^2
#if DISS_IDX >= 0
    const float r = w[0], p = w[4];
    const float rg = __powf(r, GAM);
    const float sv = p / rg, sa = u[DISS_IDX] / D;
    if (sv > sa && ti >= 0) {
        const float pa = fmaxf(sa * rg, 0.f);
#if DISS_MODE == 2
        const float sig = 0.5f * b2 * (GAM - 1.f) / (GAM * p);
        const float c2 = vb * vb / fmaxf(v2 * B2, 1e-30f);
        float eta = fmaxf(__expf(-sig / DISS_SIGC), c2 > 0.687f ? DISS_ETA_SUB : 0.f);
#if DISS_J0_ON
        // Strong-jump selection (2026-12-09): diffusive shock acceleration makes X-ray particles at strong shocks;
        // weak dissipation (grid-scale turbulent mixing, weak shocks) heats without them. Shock strength without a
        // stencil: the entropy jump this step scaled to one crossing of a 3-cell shock layer, ln J = ln(s / s_a)
        // * 3 dx / (|v| dt), so it does not depend on the time step or on how many steps the shock takes. Weight 0
        // below J = DISS_J0, 1 at DISS_J0^2 (guess; the cold wind at the termination shock jumps > 1000x).
        {
            const float cs = sqrtf(GAM * p / (r + GAM / (GAM - 1.f) * p));  // relativistic sound speed
            const float lnJ = __logf(sv / sa) * 3.f * dx / (fmaxf(fmaxf(sqrtf(v2), cs), 0.05f) * dt);
            const float wj = fminf(fmaxf(lnJ / __logf(DISS_J0) - 1.f, 0.f), 1.f);
            // Re-acceleration (GOALS.md 10 B, 2026-12-09): the weak dissipation (grid-scale turbulent cascade) drives
            // stochastic acceleration of the particles already there. A share DISS_ETA_T of it goes to the radiating
            // population as fresh energy (guess, sub-grid). DISS_ETA_T = 0: strong shocks only.
            eta *= wj + (1.f - wj) * DISS_ETA_T;
        }
#endif
        const float ex = u[DISS_IDX - 1] / D * pa, add = eta * fminf(fmaxf(u[NBASE] / D, 0.f), 1.f) * (p - pa);
        if (isfinite(ex) && isfinite(add) && ex + add > 0.f) {  // guard: s_a can overflow in near-empty cells
            u[ti] *= ex / (ex + add);
            u[DISS_IDX - 1] = D * (ex + add) / p;
        }
#else
        u[ti] *= pa / p;
#endif
    }
    u[DISS_IDX] = D * sv;
#endif
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] / D;
}
#endif

// Last part of a cell update, shared by `march`: sources on the last RK stage, primitives, stores, signal speed.
__device__ __forceinline__ void finish_cell(float* u, long c, long S, int i, int j, int k, int last, float dt, float dx,
                                            float damp, const float* __restrict__ Uw, float r_inj, float x0, int wo, int wn,
                                            float* __restrict__ Un, float* __restrict__ Wo, float* smax,
                                            float rho_floor, float p_floor, int cool_idx, const float* wg0) {
#if REL
    float wr[NV];
    if (last) {
        u[8] *= damp;
        if (r_inj > 0.f) {
            // Wind template: a small cube of wn^3 cells starting at cell wo on each axis (2026-12-09; was the
            // whole grid). Outside the cube the source weight is ~0, so those cells skip the source.
            const int wa = i - wo, wb = j - wo, wc_ = k - wo;
            const bool win_ = wa >= 0 && wb >= 0 && wc_ >= 0 && wa < wn && wb < wn && wc_ < wn;
            const long WS = (long)wn * wn * wn, cw = win_ ? ((long)wc_ * wn + wb) * wn + wa : 0;
            float x = (i + 0.5f) * dx + x0, y = (j + 0.5f) * dx + x0, z = (k + 0.5f) * dx + x0;
            if (win_ && x * x + y * y + z * z < r_inj * r_inj) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] = Uw[v * WS + cw];
            }
        }
    }
#if C2P_STAT
    int nit = 0;
    const bool ok = rel_c2p(u, wg0, wr, rho_floor, p_floor, &nit);
    {   // Newton iteration statistics (C2P_STAT=1 only): per-cell histogram, per-warp maximum histogram, sums
        const unsigned m = __activemask();
        const int wm = __reduce_max_sync(m, nit);
        atomicAdd((unsigned int*)smax + 16 + min(nit, 63), 1u);
        atomicAdd((unsigned long long*)(smax + 4), (unsigned long long)nit);
        if ((threadIdx.x & 31) == __ffs(m) - 1) {
            atomicAdd((unsigned long long*)(smax + 6), (unsigned long long)wm);
            atomicAdd((unsigned long long*)(smax + 8), 1ull);
            atomicAdd((unsigned int*)smax + 80 + min(wm, 63), 1u);
        }
    }
#else
    const bool ok = rel_c2p(u, wg0, wr, rho_floor, p_floor);
#endif
    {   // Lorentz-factor cap (standard in relativistic MHD codes): in near-empty, strongly magnetised cells the
        // inversion can return g >> the wind's. Rescale v to g = GMAX and rebuild u from the primitives (not
        // conservative; counts as a floor). Scalars per unit rest mass are kept.
        const float v2 = wr[1] * wr[1] + wr[2] * wr[2] + wr[3] * wr[3], vm2 = 1.f - 1.f / (GMAX * GMAX);
        // Also when the inversion failed (unphysical u, e.g. |S| > E): u is rebuilt from the fallback primitives.
        // Failed inversion (2026-12-09): fall back to the cell's whole previous state (rho, v, p), not to the
        // velocity alone with rho and p from a failed root. That mix put cells at the density floor with p ~ 1e6
        // (p / rho ~ 1e9) at the termination shock, and each rebuild injected energy (measured, spike hunt).
        if (!ok) {
#if C2P_FB == 1  // whole previous state (breaks mass conservation: made failures feed on themselves, measured)
            wr[0] = fmaxf(wg0[0], rho_floor); wr[4] = fmaxf(wg0[4], p_floor);
            wr[1] = wg0[1]; wr[2] = wg0[2]; wr[3] = wg0[3];
#elif C2P_FB == 2  // mass-conserving: v and p from the previous state, rho from D with that v
            wr[1] = wg0[1]; wr[2] = wg0[2]; wr[3] = wg0[3];
            const float vv = fminf(wg0[1] * wg0[1] + wg0[2] * wg0[2] + wg0[3] * wg0[3], 1.f - 1e-6f);
            wr[0] = fmaxf(fmaxf(u[0], rho_floor) * sqrtf(1.f - vv), rho_floor); wr[4] = fmaxf(fminf(wr[4], wg0[4]), p_floor);
#endif
            atomicAdd(smax + 1, 1.f);
        }
        // Temperature ceiling p <= TMAX rho (guess): only far outliers lose heat. The hot nebula has a smooth p / rho
        // tail (99.99th percentile ~370 at 8x, measured), while the artifacts sat at the density floor at ~1e9.
        const bool hot_ = wr[4] > TMAX * wr[0];
        if (hot_) { wr[4] = TMAX * wr[0]; atomicAdd(smax + 2, 1.f); }
        if (!ok || hot_ || !(v2 <= vm2)) {
            const float sc = v2 > vm2 ? sqrtf(vm2 / v2) : 1.f;
            wr[1] *= sc; wr[2] *= sc; wr[3] *= sc;
            float Fd[NV], Ud[NV];
            flux(wr, 0, Fd, Ud);
            #pragma unroll
            for (int v = 0; v < NV; v++) u[v] = Ud[v];
        }
    }
    if (last) rel_sources(u, wr, cool_idx, dt, dx);
    {   // Tracers to their physical range (HLL with reconstruction is not bounded for them at Lorentz factor ~5
        // shocks): wind fraction s_w and radiating share in [0, 1], ages and entropies >= 0.
        const float D = u[0];
        wr[NBASE] = fminf(fmaxf(wr[NBASE], 0.f), 1.f); u[NBASE] = D * wr[NBASE];
        #pragma unroll
        for (int v = NBASE + 1; v < NV; v++) { wr[v] = fminf(fmaxf(wr[v], 0.f), 1e20f); u[v] = D * wr[v]; }
        if (cool_idx >= 0) { wr[cool_idx] = fminf(wr[cool_idx], 1e6f); u[cool_idx] = D * wr[cool_idx]; }  // age: 1e6 is long dead
#if DISS_MODE == 2
        wr[DISS_IDX - 1] = fminf(wr[DISS_IDX - 1], 1.f); u[DISS_IDX - 1] = D * wr[DISS_IDX - 1];
#endif
    }
    #pragma unroll
    for (int v = 0; v < NV; v++) { if (CSTORE(v)) Un[CI(v) * S + c] = u[v]; Wo[v * S + c] = wr[v]; }
    // Signal speed only in the last stage: step() discards stage 1's (2026-12-09).
    if (last) atomicMax((int*)smax, __float_as_int(rel_smax(wr)));
    return;
#endif
    if (last) {
        u[8] *= damp;
        if (cool_idx >= 0) u[cool_idx] += u[0] * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]) * dt; diss_age(u, cool_idx, rho_floor, p_floor, dt, dx);
        if (r_inj > 0.f) {
            // Wind template: a small cube of wn^3 cells starting at cell wo on each axis (2026-12-09; was the
            // whole grid). Outside the cube the source weight is ~0, so those cells skip the source.
            const int wa = i - wo, wb = j - wo, wc_ = k - wo;
            const bool win_ = wa >= 0 && wb >= 0 && wc_ >= 0 && wa < wn && wb < wn && wc_ < wn;
            const long WS = (long)wn * wn * wn, cw = win_ ? ((long)wc_ * wn + wb) * wn + wa : 0;
            float x = (i + 0.5f) * dx + x0, y = (j + 0.5f) * dx + x0, z = (k + 0.5f) * dx + x0;
#if WSM_ON
            float f = 0.5f * (1.f - tanhf((sqrtf(x * x + y * y + z * z) - r_inj) / (WSM * dx)));
            if (win_ && f > 1e-4f) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] += f * (Uw[v * WS + cw] - u[v]);
            }
#else
            if (win_ && x * x + y * y + z * z < r_inj * r_inj) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] = Uw[v * WS + cw];
            }
#endif
        }
    }
    float w[NV];
    float r = fmaxf(u[0], rho_floor);
    float ir = 1.f / r;
    w[0] = r; w[1] = u[1] * ir; w[2] = u[2] * ir; w[3] = u[3] * ir;
    float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
    w[4] = fmaxf((GAM - 1.f) * (u[4] - 0.5f * (u[1] * w[1] + u[2] * w[2] + u[3] * w[3]) - 0.5f * B2), p_floor);
    w[5] = u[5]; w[6] = u[6]; w[7] = u[7]; w[8] = u[8];
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] * ir;
    #pragma unroll
    for (int v = 0; v < NV; v++) { Un[v * S + c] = u[v]; if (Wo) Wo[v * S + c] = w[v]; }
    float sm = fmaxf(fmaxf(fabsf(w[1]) + cfast(w, 0), fabsf(w[2]) + cfast(w, 1)), fabsf(w[3]) + cfast(w, 2));
    atomicMax((int*)smax, __float_as_int(sm));
}

// ---------------- MUSCL-Hancock one-pass step (2026-12-10; Toro 2009 sec. 14.4, conservative form as in PLUTO's
// "ChTr-free" Hancock variant). Predictor: each cell builds its own face states W -/+ slope/2 along every axis from
// the time-n stencil (same MC slopes as the corrector), and advances its conserved state half a step with the flux
// difference of its own face states (no Riemann solver): U* = U(W) - dt/2 sum_d (F_d(W+) - F_d(W-)) / dx; W* =
// c2p(U*). Corrector (march with MH = 1): face states W*_i +/- slope_i/2, one Riemann solve per face, U += dt L.
// Cost: one PLM stage plus a cheap per-cell predictor, against two PLM stages for RK2.
// MH_BF (2026-12-10): the predictor stores the half-step change W* - W^n as bfloat16 (top 16 bits of the float,
// rounded to nearest even): half the memory traffic of the W* array; the change is a small part of W, so the 0.4%
// rounding of it is ~1e-4 of the state. MH_BF 0: W* itself in float32.
#if MH_BF
typedef unsigned short wstar_t;
__device__ __forceinline__ float ws_ld(const wstar_t* __restrict__ p, long i) { return __uint_as_float(((unsigned)p[i]) << 16); }
__device__ __forceinline__ wstar_t ws_st(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (wstar_t)(u >> 16);
}
#define WS_BASE(x) (x)
#else
typedef float wstar_t;
__device__ __forceinline__ float ws_ld(const wstar_t* __restrict__ p, long i) { return p[i]; }
__device__ __forceinline__ wstar_t ws_st(float x) { return x; }
#define WS_BASE(x) 0.f
#endif
#if REL
template <int d>
__device__ __forceinline__ void mh_dir(const float* __restrict__ W, const float* w0, float* du, long cm, long cp, long S,
                                       float ch, float rho_floor, float p_floor) {
    float WL[NV], WR[NV];  // this cell's lower and upper face states along d
    #pragma unroll
    for (int v = 0; v < NV; v++) {
        const float a = __ldg(W + v * S + cm), b = __ldg(W + v * S + cp);
        const float sl = 0.5f * mc(w0[v] - a, b - w0[v]);
        WL[v] = w0[v] - sl; WR[v] = w0[v] + sl;
    }
    WL[0] = fmaxf(WL[0], rho_floor); WR[0] = fmaxf(WR[0], rho_floor);
    WL[4] = fmaxf(WL[4], p_floor); WR[4] = fmaxf(WR[4], p_floor);
    if (WL[1] * WL[1] + WL[2] * WL[2] + WL[3] * WL[3] > 0.9999f) { WL[1] = w0[1]; WL[2] = w0[2]; WL[3] = w0[3]; }
    if (WR[1] * WR[1] + WR[2] * WR[2] + WR[3] * WR[3] > 0.9999f) { WR[1] = w0[1]; WR[2] = w0[2]; WR[3] = w0[3]; }
    float F[NV], U[NV];
    flux(WL, d, F, U);  // F[5 + d] = F[8] = 0 here: GLM fluxes added below
    #pragma unroll
    for (int v = 0; v < NV; v++) du[v] += F[v];
    du[5 + d] += WL[8]; du[8] += ch * ch * WL[5 + d];
    flux(WR, d, F, U);
    #pragma unroll
    for (int v = 0; v < NV; v++) du[v] -= F[v];
    du[5 + d] -= WR[8]; du[8] -= ch * ch * WR[5 + d];
}
#endif
extern "C" __global__ void mh_pred(const float* __restrict__ W, wstar_t* __restrict__ Wp, float hdt, float dx, float ch,
                                   int nz, int ny, int nx, int per, float rho_floor, float p_floor) {
#if REL
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y,
              k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    const long plane = (long)ny * nx, S = (long)nz * plane, c = k * plane + (long)j * nx + i;
    float w0[NV], du[NV];
    #pragma unroll
    for (int v = 0; v < NV; v++) { w0[v] = __ldg(W + v * S + c); du[v] = 0.f; }
    const long cx = c - i, cy = c - (long)j * nx, cz = c - k * plane;
    mh_dir<0>(W, w0, du, cx + wrapi(i - 1, nx, per), cx + wrapi(i + 1, nx, per), S, ch, rho_floor, p_floor);
    mh_dir<1>(W, w0, du, cy + (long)wrapi(j - 1, ny, per) * nx, cy + (long)wrapi(j + 1, ny, per) * nx, S, ch, rho_floor, p_floor);
    mh_dir<2>(W, w0, du, cz + wrapi(k - 1, nz, per) * plane, cz + wrapi(k + 1, nz, per) * plane, S, ch, rho_floor, p_floor);
    float U[NV], ws[NV];
    flux(w0, 0, ws, U);  // U(W^n); ws is scratch here
    const float s = hdt / dx;
    #pragma unroll
    for (int v = 0; v < NV; v++) U[v] += s * du[v];
    const bool ok = rel_c2p(U, w0, ws, rho_floor, p_floor);
    const float v2 = ws[1] * ws[1] + ws[2] * ws[2] + ws[3] * ws[3];
    // A bad prediction (failed inversion, ceiling, speed cap) falls back to the time-n state: first order in time there.
    if (!ok || !(ws[4] <= TMAX * ws[0]) || !(v2 <= 1.f - 1.f / (GMAX * GMAX))) {
        #pragma unroll
        for (int v = 0; v < NV; v++) ws[v] = w0[v];
    }
    ws[NBASE] = fminf(fmaxf(ws[NBASE], 0.f), 1.f);
    #pragma unroll
    for (int v = NBASE + 1; v < NV; v++) ws[v] = fmaxf(ws[v], 0.f);
    #pragma unroll
    for (int v = 0; v < NV; v++) Wp[v * S + c] = ws_st(ws[v] - WS_BASE(w0[v]));
#endif
}

// Whole RK stage in one kernel. A block owns a TX x TY column of cells and marches along z over tz planes.
// The current plane (with a 2-cell halo) sits in shared memory for the x and y faces; each thread keeps its own
// column's z stencil (4 cells) in registers and carries the lower z-face flux from the previous plane. Every face is
// computed once and no flux ever goes to global memory.
#define TX 32
#ifndef TY
#define TY 8
#endif
// MARCH_ALIAS (2026-12-09): x and y face fluxes share one shared buffer (the x-flux difference is taken into
// registers first), 51 -> 37 KB per block at NV 13, so 2 blocks fit an SM. MARCH_MINB: blocks per SM asked of
// the register allocator (2 caps registers at 128).
extern "C" __global__ void __launch_bounds__(TX * TY, MARCH_MINB) march(
        const float* __restrict__ W, const float* __restrict__ U0, const float* __restrict__ Us, float* __restrict__ Un,
        float* __restrict__ Wo, float dt, float a, float b, float cL, int last, float dx, float damp,
        const float* __restrict__ Uw, float r_inj, float x0, int wo, int wn, float* smax, int nz, int ny, int nx, int per, float ch,
        float rho_floor, float p_floor, int cool_idx, int tz, int from_cons, int sk0, int sk1,
        const wstar_t* __restrict__ Ws) {  // Ws: MUSCL-Hancock half-step states W* or changes (MH = 1 only)
    // Covered block (2026-12-09): a two-way child level overwrites cells [sk0, sk1)^3 after every parent step, so
    // whole blocks inside are not computed. Stage 1 carries the state over (U1 = U, W1 = W) so the stage-2 stencils
    // of computed neighbours read time-n values; sk0, sk1 sit 2 cells inside the restricted region, so no cell
    // that survives the restriction ever sees them.
    if (sk1 > sk0 && blockIdx.x * TX >= sk0 && blockIdx.x * TX + TX <= sk1 && blockIdx.y * TY >= sk0 &&
        blockIdx.y * TY + TY <= sk1 && blockIdx.z * tz >= sk0 && blockIdx.z * tz + tz <= sk1) {
        // The signal speed of skipped cells still counts, so the time step and the cleaning speed do not change.
        const long S_ = (long)nz * ny * nx;
        float sm = 0.f;
        for (int kk = blockIdx.z * tz; kk < blockIdx.z * tz + tz; kk++) {
            const long cc = ((long)kk * ny + blockIdx.y * TY + threadIdx.y) * nx + blockIdx.x * TX + threadIdx.x;
            float w[NV];
            if (from_cons) load_prim(W, cc, S_, rho_floor, p_floor, w);
            else {
                #pragma unroll
                for (int v = 0; v < NV; v++) w[v] = W[v * S_ + cc];
            }
#if REL
            if (last) sm = fmaxf(sm, rel_smax(w));
#else
            sm = fmaxf(sm, fmaxf(fmaxf(fabsf(w[1]) + cfast(w, 0), fabsf(w[2]) + cfast(w, 1)), fabsf(w[3]) + cfast(w, 2)));
#endif
            if (!last) {
                #pragma unroll
                for (int v = 0; v < NV; v++) {
                    if (CSTORE(v)) Un[CI(v) * S_ + cc] = Us[CI(v) * S_ + cc];
                    if (Wo) Wo[v * S_ + cc] = W[v * S_ + cc];
                }
            }
        }
        atomicMax((int*)smax, __float_as_int(sm));
        return;
    }
#if MARCH_ALIAS
    extern __shared__ float smem[];
    float (*P)[TY + 4][TX + 4] = reinterpret_cast<float (*)[TY + 4][TX + 4]>(smem);
    float (*FX)[TY][TX + 1] = reinterpret_cast<float (*)[TY][TX + 1]>(smem + NV * (TY + 4) * (TX + 4));
    float (*FY)[TY + 1][TX] = reinterpret_cast<float (*)[TY + 1][TX]>(smem + NV * (TY + 4) * (TX + 4));
#if MH
    float (*PS)[TY + 4][TX + 4] = reinterpret_cast<float (*)[TY + 4][TX + 4]>(smem + NV * ((TY + 4) * (TX + 4) + (TY + 1) * TX));
#endif
#elif NV > 12  // more than 48 KB: dynamic shared memory (opted in from Python), same layout
    extern __shared__ float smem[];
    float (*P)[TY + 4][TX + 4] = reinterpret_cast<float (*)[TY + 4][TX + 4]>(smem);
    float (*FX)[TY][TX + 1] = reinterpret_cast<float (*)[TY][TX + 1]>(smem + NV * (TY + 4) * (TX + 4));
    float (*FY)[TY + 1][TX] = reinterpret_cast<float (*)[TY + 1][TX]>(smem + NV * ((TY + 4) * (TX + 4) + TY * (TX + 1)));
#if MH
    float (*PS)[TY + 4][TX + 4] = reinterpret_cast<float (*)[TY + 4][TX + 4]>(smem + NV * ((TY + 4) * (TX + 4) + TY * (TX + 1) + (TY + 1) * TX));
#endif
#else
    __shared__ float P[NV][TY + 4][TX + 4];
    __shared__ float FX[NV][TY][TX + 1];
    __shared__ float FY[NV][TY + 1][TX];
#endif
    const int tx = threadIdx.x, ty = threadIdx.y, t = ty * TX + tx;
    const int i0 = blockIdx.x * TX, j0 = blockIdx.y * TY, k0 = blockIdx.z * tz;
    const int i = i0 + tx, j = j0 + ty;
    const long S = (long)nz * ny * nx, plane = (long)ny * nx, col = (long)j * nx + i;
    const float idx_ = 1.f / dx;
    float win[4][NV];
    float Fzo[NV], Fzn[NV];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        long g = wrapi(k0 - 2 + m, nz, per) * plane + col;
        if (from_cons) load_prim(W, g, S, rho_floor, p_floor, win[m]);
        else {
            #pragma unroll
            for (int v = 0; v < NV; v++) win[m][v] = W[v * S + g];
        }
    }
#if MH
#if MH_CARRY
    float zs[NV];  // W* of this thread's cell at the current plane, carried along z
#endif
    {
        float sa[NV], sb[NV];
        const long ga = wrapi(k0 - 1, nz, per) * plane + col, gb = (long)k0 * plane + col;
        #pragma unroll
        for (int v = 0; v < NV; v++) { sa[v] = ws_ld(Ws, v * S + ga) + WS_BASE(win[1][v]); sb[v] = ws_ld(Ws, v * S + gb) + WS_BASE(win[2][v]); }
        face_q<2>(win, ch, rho_floor, p_floor, Fzo, sa, sb);  // face k0 - 1/2
#if MH_CARRY
        #pragma unroll
        for (int v = 0; v < NV; v++) zs[v] = sb[v];
#endif
    }
#else
    face_q<2>(win, ch, rho_floor, p_floor, Fzo, win[1], win[2]);  // face k0 - 1/2
#endif
    #pragma unroll
    for (int v = 0; v < NV; v++) { win[0][v] = win[1][v]; win[1][v] = win[2][v]; win[2][v] = win[3][v]; }
    // Halo cell assigned to this thread (176 halo cells per plane, 256 threads).
    int hr = -1, hc = 0;
    if (t < 2 * (TX + 4) * 2) { int rr = t / (TX + 4); hc = t % (TX + 4); hr = rr < 2 ? rr : TY + rr; }
    else if (t < 4 * (TX + 4) + 4 * TY) { int h = t - 4 * (TX + 4); hr = 2 + h / 4; int cc = h % 4; hc = cc < 2 ? cc : TX + cc; }
    long hcol = 0;
    if (hr >= 0) hcol = (long)wrapi(j0 + hr - 2, ny, per) * nx + wrapi(i0 + hc - 2, nx, per);
#if TY != 8
    // Smaller blocks (2026-12-09, TY 4: 128 threads, 160 halo cells): a second halo cell for the first threads.
    int hr2 = -1, hc2 = 0;
    {
        const int h2 = t + TX * TY;
        if (h2 < 4 * (TX + 4)) { int rr = h2 / (TX + 4); hc2 = h2 % (TX + 4); hr2 = rr < 2 ? rr : TY + rr; }
        else if (h2 < 4 * (TX + 4) + 4 * TY) { int h = h2 - 4 * (TX + 4); hr2 = 2 + h / 4; int cc = h % 4; hc2 = cc < 2 ? cc : TX + cc; }
    }
    long hcol2 = 0;
    if (hr2 >= 0) hcol2 = (long)wrapi(j0 + hr2 - 2, ny, per) * nx + wrapi(i0 + hc2 - 2, nx, per);
#endif
    for (int k = k0; k < k0 + tz; k++) {
        {
            long g = wrapi(k + 2, nz, per) * plane + col;
            if (from_cons) load_prim(W, g, S, rho_floor, p_floor, win[3]);
            else {
                #pragma unroll
                for (int v = 0; v < NV; v++) win[3][v] = W[v * S + g];
            }
        }
        #pragma unroll
        for (int v = 0; v < NV; v++) P[v][ty + 2][tx + 2] = win[1][v];
#if MH
        #pragma unroll
#if MH_CARRY
        for (int v = 0; v < NV; v++) PS[v][ty + 2][tx + 2] = zs[v];
#else
        for (int v = 0; v < NV; v++) PS[v][ty + 2][tx + 2] = ws_ld(Ws, v * S + (long)k * plane + col) + WS_BASE(win[1][v]);
#endif
#endif
        if (hr >= 0) {
            long g = (long)k * plane + hcol;
            float hw[NV];
            if (from_cons) load_prim(W, g, S, rho_floor, p_floor, hw);
            else {
                #pragma unroll
                for (int v = 0; v < NV; v++) hw[v] = W[v * S + g];
            }
            #pragma unroll
            for (int v = 0; v < NV; v++) P[v][hr][hc] = hw[v];
#if MH
            #pragma unroll
            for (int v = 0; v < NV; v++) PS[v][hr][hc] = ws_ld(Ws, v * S + g) + WS_BASE(hw[v]);
#endif
        }
#if TY != 8
        if (hr2 >= 0) {
            long g = (long)k * plane + hcol2;
            float hw[NV];
            if (from_cons) load_prim(W, g, S, rho_floor, p_floor, hw);
            else {
                #pragma unroll
                for (int v = 0; v < NV; v++) hw[v] = W[v * S + g];
            }
            #pragma unroll
            for (int v = 0; v < NV; v++) P[v][hr2][hc2] = hw[v];
#if MH
            #pragma unroll
            for (int v = 0; v < NV; v++) PS[v][hr2][hc2] = ws_ld(Ws, v * S + g) + WS_BASE(hw[v]);
#endif
        }
#endif
        __syncthreads();
        // x faces: (TX+1)*TY = 264 for 256 threads. The 8 extra go to the last warp and the 32 extra y faces to the
        // one before it, so no warp does more than 4 face rounds per plane (all on warp 0 made it 5).
#if TY == 8
        for (int f = t; f >= 0; f = (f < TX * TY && t >= TX * TY - 32 && t - (TX * TY - 32) < TY) ? TX * TY + t - (TX * TY - 32) : -1) {
#else   // extra x faces to the last threads
        for (int e = 0, f = t; e < 2; e++, f = TX * TY + (TX * TY - 1 - t)) { if (f >= (TX + 1) * TY) continue;
#endif
            int r = f / (TX + 1), c = f % (TX + 1);
            float q[4][NV], Fo[NV];
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                #pragma unroll
                for (int v = 0; v < NV; v++) q[m][v] = P[v][r + 2][c + m];
            }
#if MH
            float sa[NV], sb[NV];
            #pragma unroll
            for (int v = 0; v < NV; v++) { sa[v] = PS[v][r + 2][c + 1]; sb[v] = PS[v][r + 2][c + 2]; }
            face_q<0>(q, ch, rho_floor, p_floor, Fo, sa, sb);
#else
            face_q<0>(q, ch, rho_floor, p_floor, Fo, q[1], q[2]);
#endif
            #pragma unroll
            for (int v = 0; v < NV; v++) FX[v][r][c] = Fo[v];
        }
#if MARCH_ALIAS
        float accx[NV];
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < NV; v++) accx[v] = FX[v][ty][tx + 1] - FX[v][ty][tx];
        __syncthreads();  // the y fluxes overwrite the x fluxes
#endif
#if TY == 8
        for (int f = t; f >= 0; f = (f < TX * TY && t >= TX * TY - 64 && t < TX * TY - 32) ? TX * TY + t - (TX * TY - 64) : -1) {
#else   // extra y faces to the threads half a block on
        for (int e = 0, f = t; e < 2; e++, f = TX * TY + ((t + TX * TY / 2) % (TX * TY))) { if (f >= TX * (TY + 1)) continue;
#endif
            int r = f / TX, c = f % TX;
            float q[4][NV], Fo[NV];
            #pragma unroll
            for (int m = 0; m < 4; m++) {
                #pragma unroll
                for (int v = 0; v < NV; v++) q[m][v] = P[v][r + m][c + 2];
            }
#if MH
            float sa[NV], sb[NV];
            #pragma unroll
            for (int v = 0; v < NV; v++) { sa[v] = PS[v][r + 1][c + 2]; sb[v] = PS[v][r + 2][c + 2]; }
            face_q<1>(q, ch, rho_floor, p_floor, Fo, sa, sb);
#else
            face_q<1>(q, ch, rho_floor, p_floor, Fo, q[1], q[2]);
#endif
            #pragma unroll
            for (int v = 0; v < NV; v++) FY[v][r][c] = Fo[v];
        }
#if MH
        {
            float sa[NV], sb[NV];
            const long gb = wrapi(k + 1, nz, per) * plane + col;
            #pragma unroll
            for (int v = 0; v < NV; v++) { sa[v] = PS[v][ty + 2][tx + 2]; sb[v] = ws_ld(Ws, v * S + gb) + WS_BASE(win[2][v]); }
            face_q<2>(win, ch, rho_floor, p_floor, Fzn, sa, sb);  // face k + 1/2
#if MH_CARRY
            #pragma unroll
            for (int v = 0; v < NV; v++) zs[v] = sb[v];
#endif
        }
#else
        face_q<2>(win, ch, rho_floor, p_floor, Fzn, win[1], win[2]);  // face k + 1/2
#endif
        __syncthreads();
        const long c = (long)k * plane + col;
        float u[NV];
        #pragma unroll
        for (int v = 0; v < NV; v++) {
#if MARCH_ALIAS
            float L = -(accx[v] + (FY[v][ty + 1][tx] - FY[v][ty][tx]) + (Fzn[v] - Fzo[v])) * idx_;
#else
            float L = -((FX[v][ty][tx + 1] - FX[v][ty][tx]) + (FY[v][ty + 1][tx] - FY[v][ty][tx]) + (Fzn[v] - Fzo[v])) * idx_;
#endif
#if MH && CPACK
            // MUSCL-Hancock corrector: U^{n+1} = U^n + dt L(W*). B, psi at time n: the cell's own primitives.
            u[v] = (CSTORE(v) ? U0[CI(v) * S + c] : win[1][v]) + dt * L;
#elif CPACK
            // B, psi: the stage's own value is the cell's primitive (win[1]); the time-n value U0 is the old
            // primitive array, which this stage overwrites (Wo) only at this cell and only after this read.
            const float u0v = CSTORE(v) ? U0[CI(v) * S + c] : Wo[v * S + c];
            const float usv = CSTORE(v) ? Us[CI(v) * S + c] : win[1][v];
            float base = a != 0.f ? a * u0v : 0.f;
            u[v] = base + b * usv + cL * dt * L;
#else
            float base = a != 0.f ? a * U0[v * S + c] : 0.f;
            u[v] = base + b * Us[v * S + c] + cL * dt * L;
#endif
        }
        finish_cell(u, c, S, i, j, k, last, dt, dx, damp, Uw, r_inj, x0, wo, wn, Un, Wo, smax, rho_floor, p_floor, cool_idx,
                    win[1]);
        #pragma unroll
        for (int v = 0; v < NV; v++) {
            Fzo[v] = Fzn[v];
            win[0][v] = win[1][v]; win[1][v] = win[2][v]; win[2][v] = win[3][v];
        }
        __syncthreads();
    }
}

extern "C" __global__ void update(const float* __restrict__ U0, const float* __restrict__ Us, float* __restrict__ Un,
                                  float* __restrict__ Wo, const float* __restrict__ Fx, const float* __restrict__ Fy,
                                  const float* __restrict__ Fz, float dt, float a, float b, int last, float dx,
                                  float damp, const float* __restrict__ Uw, float r_inj, float x0, int wo, int wn, float* smax,
                                  int nz, int ny, int nx, float rho_floor, float p_floor, int cool_idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y,
        k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    long S = (long)nz * ny * nx, c = ((long)k * ny + j) * nx + i;
    long FS = (long)(nz + 1) * (ny + 1) * (nx + 1);
    long f = ((long)k * (ny + 1) + j) * (nx + 1) + i;
    long sx = 1, sy = nx + 1, sz = (long)(ny + 1) * (nx + 1);
    float u[NV];
    float idx_ = 1.f / dx;
    #pragma unroll
    for (int v = 0; v < NV; v++) {
        float L = -((Fx[v * FS + f + sx] - Fx[v * FS + f]) + (Fy[v * FS + f + sy] - Fy[v * FS + f])
                    + (Fz[v * FS + f + sz] - Fz[v * FS + f])) * idx_;
        u[v] = a * U0[v * S + c] + b * (Us[v * S + c] + dt * L);
    }
    if (last) {
        u[8] *= damp;
        if (cool_idx >= 0) u[cool_idx] += u[0] * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]) * dt; diss_age(u, cool_idx, rho_floor, p_floor, dt, dx);
        if (r_inj > 0.f) {
            // Wind template: a small cube of wn^3 cells starting at cell wo on each axis (2026-12-09; was the
            // whole grid). Outside the cube the source weight is ~0, so those cells skip the source.
            const int wa = i - wo, wb = j - wo, wc_ = k - wo;
            const bool win_ = wa >= 0 && wb >= 0 && wc_ >= 0 && wa < wn && wb < wn && wc_ < wn;
            const long WS = (long)wn * wn * wn, cw = win_ ? ((long)wc_ * wn + wb) * wn + wa : 0;
            float x = (i + 0.5f) * dx + x0, y = (j + 0.5f) * dx + x0, z = (k + 0.5f) * dx + x0;
#if WSM_ON
            // Smooth wind source: blend toward the wind state with a weight that depends only on r (no staircase).
            float f = 0.5f * (1.f - tanhf((sqrtf(x * x + y * y + z * z) - r_inj) / (WSM * dx)));
            if (win_ && f > 1e-4f) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] += f * (Uw[v * WS + cw] - u[v]);
            }
#else
            if (win_ && x * x + y * y + z * z < r_inj * r_inj) {
                #pragma unroll
                for (int v = 0; v < NV; v++) u[v] = Uw[v * WS + cw];
            }
#endif
        }
    }
    float w[NV];
    float r = fmaxf(u[0], rho_floor);
    w[0] = r; w[1] = u[1] / r; w[2] = u[2] / r; w[3] = u[3] / r;
    float B2 = u[5] * u[5] + u[6] * u[6] + u[7] * u[7];
    w[4] = fmaxf((GAM - 1.f) * (u[4] - 0.5f * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / r - 0.5f * B2), p_floor);
    w[5] = u[5]; w[6] = u[6]; w[7] = u[7]; w[8] = u[8];
    #pragma unroll
    for (int v = NBASE; v < NV; v++) w[v] = u[v] / r;
    #pragma unroll
    for (int v = 0; v < NV; v++) { Un[v * S + c] = u[v]; Wo[v * S + c] = w[v]; }
    float sm = fmaxf(fmaxf(fabsf(w[1]) + cfast(w, 0), fabsf(w[2]) + cfast(w, 1)), fabsf(w[3]) + cfast(w, 2));
    atomicMax((int*)smax, __float_as_int(sm));
}
"""

_CACHE = {}


# Particle-efficiency rule constants (diss=2): sigma scale, subluminal efficiency, age of the unaccelerated
# heat (backbone.TAU_OLD). Guesses, 2026-12-09.
DISS_PAR = (0.01, 0.5, 1000.0, 1.0, 0.0)  # 4th: strong-jump threshold J0 (1 = off); 5th: re-acceleration share
# Relativistic Lorentz-factor cap (rel=1). Guess: 3x the default wind Lorentz factor.
GMAX = 15.0
# Relativistic temperature ceiling p / rho (guess, 2026-12-09); 0 = off.
C2P_FB = 0  # failed inversion fallback: 0 rel_c2p's own (v from the previous state), 1 whole previous state, 2 mass-conserving
TMAX = 1000.0  # past the 99.99th percentile of the hot nebula (p / rho 372 at 8x); catches floor cells at ~1e9
# March kernel occupancy (2026-12-09): shared flux buffer and blocks per SM for the register allocator.
C2P_IT = 60  # relativistic primitive recovery: Newton iteration cap
C2P_NEW = 1  # Newton stop order from the math review (0 = old order)
CPACK = 1  # relativistic march: conserved arrays hold NV - 4 fields (B, psi only in W); 0 = full
MARCH_TY = 8  # march block rows: 8 (256 threads) or 4 (128 threads, more blocks per SM; 2026-12-09)
INTEG = "rk2"  # time integrator for new solvers: "rk2", "vl2" or "mh" (MHDFast.step)
C2P_STAT = 0  # 1: count Newton iterations into smax[4:144] (slow, diagnostics)
MH_BF = 0  # MH: predictor stores W* - W^n as bfloat16 (1) or W* as float32 (0)
MH_CARRY = 1  # MH corrector: carry W* along z in registers (1) or reload it (0)
# MH kernels always use the shared flux buffer (frees L1 for the W* loads: 8.9 vs 9.3 ms/step, 2026-12-10)
MARCH_ALIAS, MARCH_MINB = 0, 1  # measured: 2 blocks/SM is slower (spills), 1.59 vs 1.71 Gcell/s


def _kernels(nv, gam, vlim=0, wsm=0.0, ptot=0, hlld=0, diss=0, rel=0, ord1=0, mh=0):
    key = (nv, round(gam, 6), vlim, wsm, ptot, hlld, diss, DISS_PAR, rel, GMAX, MARCH_ALIAS, MARCH_MINB, C2P_IT, TMAX, C2P_FB, C2P_NEW, C2P_STAT, CPACK, ord1, MARCH_TY, mh, MH_CARRY, MH_BF)
    if key not in _CACHE:
        cu = _Cuda()
        src = f"#define MH_BF {int(MH_BF)}\n#define MH_CARRY {int(MH_CARRY)}\n#define MH {int(mh)}\n#define ORD1 {int(ord1)}\n#define TY {int(MARCH_TY)}\n#define NV {nv}\n#define GAM {gam:.9f}f\n#define VLIM {int(vlim)}\n#define PTOT {int(ptot)}\n#define HLLD {int(hlld)}\n#define WSM {float(wsm):.4f}f\n#define WSM_ON {int(wsm > 0)}\n#define DISS_IDX {nv - 1 if diss else -1}\n#define REL {int(rel)}\n#define GMAX {GMAX:.3f}f\n#define C2P_FB {int(C2P_FB)}\n#define TMAX {(TMAX if TMAX > 0 else 1e30):.6e}f\n#define C2P_IT {int(C2P_IT)}\n#define C2P_NEW {int(C2P_NEW)}\n#define C2P_STAT {int(C2P_STAT)}\n#define CPACK {int(CPACK and rel)}\n#define MARCH_ALIAS {int(MARCH_ALIAS or mh)}\n#define MARCH_MINB {int(MARCH_MINB)}\n#define DISS_MODE {int(diss)}\n#define DISS_SIGC {DISS_PAR[0]:.6f}f\n#define DISS_ETA_SUB {DISS_PAR[1]:.6f}f\n#define DISS_TCOLD {DISS_PAR[2]:.3f}f\n#define DISS_J0 {(DISS_PAR[3] if len(DISS_PAR) > 3 else 1.0):.4f}f\n#define DISS_J0_ON {int(len(DISS_PAR) > 3 and DISS_PAR[3] > 1)}\n#define DISS_ETA_T {(DISS_PAR[4] if len(DISS_PAR) > 4 else 0.0):.6f}f\n" + SRC
        cu.fns = cu.compile(src, ["faces0", "faces1", "faces2", "update", "stage", "march", "mh_pred"])
        _CACHE[key] = cu
    return _CACHE[key]


def wind_cube(n, r_inj, dx, x0, wsm=0.0):
    """Index range [lo, hi) on each axis of the cube that holds the wind sphere and its smooth edge (centred box)."""
    ctr = -x0 / dx
    hw = int(np.ceil(r_inj / dx + 5 * max(wsm, 0.0) + 3))
    return max(0, int(np.floor(ctr)) - hw), min(n, int(np.ceil(ctr)) + hw)


class MHDFast:
    """Drop-in for mhd.MHD (U, W(), step, advance, t, steps), with wind reset and cooling built in.
    wind: (Uw conserved array, r_inj, x0) or None; cool_idx: index of rho*tau in U or -1."""

    def __init__(self, W0, dx, gam=4 / 3, cfl=0.3, bc="outflow", rho_floor=1e-6, p_floor=1e-8, glm_damp=0.8,
                 wind=None, cool_idx=-1, block=(32, 4, 2), fused=False, vlim=0, wsm=0.0, ptot=0, hlld=0, march=True, tz=16, diss=0, rel=0, own_w0=False):
        self.gam, self.dx, self.cfl, self.per = gam, float(dx), cfl, int(bc == "periodic")
        self.rho_floor, self.p_floor, self.glm_damp = rho_floor, p_floor, glm_damp
        nv, self.nz, self.ny, self.nx = W0.shape
        self.nv = nv
        self.rel = int(rel)
        if self.rel:  # relativistic: HLL only, no total-pressure reconstruction (Newtonian derivation)
            ptot, hlld = 0, 0
        self.cu = _kernels(nv, gam, vlim, wsm, ptot, hlld, diss, self.rel)  # diss: the last variable is rho s_a
        # Time integrator (2026-12-09): "rk2" (Heun, 2 PLM stages, CFL <= ~0.3 in 3D) or "vl2" (van Leer: a first-order
        # half-step predictor, then one PLM corrector; Stone & Gardiner 2009 give CFL < 0.5 in 3D). Module default INTEG.
        self.integ = INTEG
        self.cu1 = _kernels(nv, gam, vlim, wsm, ptot, hlld, diss, self.rel, ord1=1) if self.integ == "vl2" else None
        # "mh" (2026-12-10): MUSCL-Hancock, one cheap per-cell predictor and one PLM corrector (relativistic only)
        if self.integ == "mh" and not (self.rel and CPACK and nv > 12):
            self.integ = "rk2"
        self.cum = _kernels(nv, gam, vlim, wsm, ptot, hlld, diss, self.rel, mh=1) if self.integ == "mh" else None
        # Conserved state in z-slabs of 32 planes: the whole-grid conversion made ~4 full-size temporaries (9 GB at
        # 352^3) and pushed the build over the card (Windows then moves arrays to system RAM; 2026-12-09).
        _mk0 = bool(march) and W0.shape[3] % 32 == 0 and W0.shape[2] % 8 == 0 and W0.shape[1] % tz == 0
        self.cpack = bool(CPACK and self.rel and _mk0)  # packed conserved storage: rows KEEP of the full U
        self.keep = [0, 1, 2, 3, 4] + list(range(9, nv)) if self.cpack else list(range(nv))
        self.U = torch.empty((len(self.keep),) + tuple(W0.shape[1:]), device=W0.device)
        p2c = rel_prim2cons if self.rel else prim2cons
        for z0 in range(0, W0.shape[1], 32):
            self.U[:, z0:z0 + 32] = p2c(W0[:, z0:z0 + 32], gam)[self.keep]
        # own_w0: the caller hands W0 over (a fresh tensor), so no copy (saves a full array at build time)
        self.Wb = W0.contiguous() if own_w0 else W0.contiguous().clone()
        self.U1 = torch.empty_like(self.U)
        self.W1 = torch.empty_like(W0)
        # Face-flux arrays only for the split kernels: allocating them first and dropping them for the march kernel
        # put a 7 GB spike into every 352^3 build (2026-12-09).
        _mk = bool(march) and self.nx % 32 == 0 and self.ny % 8 == 0 and self.nz % tz == 0
        self.F = None if _mk else [torch.zeros((nv, self.nz + 1, self.ny + 1, self.nx + 1), device=W0.device)
                                   for _ in range(3)]
        self.smax = torch.zeros(160, device=W0.device)  # [signal speed, failed inversions, ceiling hits, -, C2P_STAT counters 4:144]
        self.async_smax, self._ev = bool(self.rel), None  # see step()
        self._pin = torch.zeros(1, pin_memory=True)
        self.smax_host = 1.0 if self.rel else max(float((W0[1 + d].abs() + fast_speed(W0, d, gam)).max()) for d in range(3))
        if wind is None:
            self.Uw, self.r_inj, self.x0 = self.U, 0.0, 0.0
        else:
            self.Uw, self.r_inj, self.x0 = wind[0].contiguous(), float(wind[1]), float(wind[2])
        # Keep only a cube around the wind sphere (the source weight is < 1e-4 beyond r_inj + 4.6 WSM dx):
        # saves one full-grid array per solver (2.3 GB at 352^3). wind may come pre-cropped: (Uw, r_inj, x0, wo, wn).
        self.wo, self.wn = 0, self.nx
        if wind is not None and len(wind) == 5:
            self.wo, self.wn = int(wind[3]), int(wind[4])
        elif self.r_inj > 0 and self.nx == self.ny == self.nz and self.Uw.shape[1:] == (self.nz, self.ny, self.nx):
            lo, hi = wind_cube(self.nx, self.r_inj, self.dx, self.x0, wsm)
            if (hi - lo) < self.nx:
                self.wo, self.wn = lo, hi - lo
                self.Uw = self.Uw[:, lo:hi, lo:hi, lo:hi].contiguous()
        self.cool_idx = int(cool_idx)
        self.block, self.fused = block, fused
        self.march = bool(march) and self.nx % 32 == 0 and self.ny % 8 == 0 and self.nz % tz == 0
        self.tz = tz
        self.skip = (0, 0)  # [sk0, sk1)^3: cells a two-way child overwrites (nest.py); not computed
        if self.integ in ("vl2", "mh") and not self.march:  # the split and fused kernels have no third coefficient
            self.integ, self.cu1, self.cum = "rk2", None, None
        self.W2 = torch.empty_like(W0) if self.integ == "mh" else None  # MH: W^n stencil, W*, W^{n+1} all live
        self.mh_bf = MH_BF
        # bfloat16 buffer of its own; float32 W* goes to the current W1, looked up each step (refresh() swaps Wb and
        # W1: a fixed reference made the predictor write into the array it reads, a race, fixed 2026-12-10)
        self.Wh = torch.empty(W0.shape, dtype=torch.int16, device=W0.device) if (MH_BF and self.integ == "mh") else None
        if self.rel:
            assert self.march, 'relativistic MHD runs in the march kernel only (nx % 32, ny % 8, nz % tz)'
        if self.march:  # the fused path keeps fluxes on chip: drop the face-flux and primitive work arrays
            self.F = None
            if not self.rel:  # relativistic: primitives are stored (inversion once per cell)
                self.W1 = None
        # March kernel: stage 2 reads the old state U only at the cell it writes, so it updates U in place
        # (2026-12-09: saves one full-grid array, 2.3 GB at 352^3). Other kernels keep a ping-pong buffer.
        self._Un = None if self.march else torch.empty_like(self.U)
        self.block_z = (32, 1, 8)  # z faces: taller blocks reuse the z stencil in cache
        self.t, self.steps = 0.0, 0

    def U_full(self):
        """All NV conserved fields (packed storage keeps B and psi only in the primitives)."""
        if not self.cpack:
            return self.U
        Wb = self.W()
        out = torch.empty((self.nv,) + tuple(self.U.shape[1:]), device=self.U.device)
        out[self.keep] = self.U
        out[5:9] = Wb[5:9]
        return out

    def set_U_full(self, U):
        """Set the state from all NV conserved fields (host or device), then mark the primitives stale."""
        if self.cpack:
            self.U.copy_(U[self.keep])
            self.Wb[5:9].copy_(U[5:9])  # B and psi: the primitives are their only copy
        else:
            self.U[:U.shape[0]].copy_(U)
        self._w_stale = True

    def W(self):
        if getattr(self, "_w_stale", False):  # primitives out of date (march path, or U edited from outside)
            if self.rel:
                self.refresh()
            else:
                self.Wb = cons2prim(self.U, self.gam, self.rho_floor, self.p_floor).contiguous()
            self._w_stale = False
        return self.Wb

    def refresh(self):
        """Relativistic: recover the primitives from U (a zero-length stage), e.g. after U was edited from outside."""
        self._stage(self.Wb, self.U, self.U, self.U1, self.W1, 0.0, 0.0, 1.0, 0, 1.0)
        self.Wb, self.W1 = self.W1, self.Wb
        self._w_stale = False

    def _grid(self, fx, fy, fz, block=None):
        bx, by, bz = block or self.block
        return ((fx + bx - 1) // bx, (fy + by - 1) // by, (fz + bz - 1) // bz)

    def _stage(self, W, U0, Us, Un, Wo, dt, a, b, last, ch, cL=None, ord1=False, Ws=None):
        """u = a U0 + b Us + cL dt L(Us); cL defaults to b (RK2). ord1: first-order fluxes (VL2 predictor)."""
        cu, nz, ny, nx = (self.cum if Ws is not None else self.cu1 if ord1 else self.cu), self.nz, self.ny, self.nx
        cL = b if cL is None else cL
        if self.march:
            # The source state is the conserved array of this stage (Us); primitives are rebuilt on load.
            damp = float(np.exp(-self.glm_damp * ch * dt / self.dx))
            ty = MARCH_TY
            shm = (4 * self.nv * ((ty + 4) * 36 * (2 if Ws is not None else 1) + max(ty * 33, (ty + 1) * 32)) if (MARCH_ALIAS or Ws is not None) else
                   4 * self.nv * ((ty + 4) * 36 * (2 if Ws is not None else 1) + ty * 33 + (ty + 1) * 32) if self.nv > 12 else 0)
            if shm and not getattr(cu, "_shm_set", False):
                cu.set_shared(cu.fns["march"], shm)
                cu._shm_set = True
            rel = self.rel
            cu.launch(cu.fns["march"], (nx // 32, ny // ty, nz // self.tz), (32, ty, 1), shared=shm, args=
                      [W if rel else Us, U0, Us, Un, Wo if rel else None, float(dt), float(a), float(b), float(cL), int(last),
                       self.dx, damp, self.Uw, self.r_inj, self.x0, self.wo, self.wn, self.smax, nz, ny, nx, self.per, float(ch),
                       float(self.rho_floor), float(self.p_floor), self.cool_idx, int(self.tz), 0 if rel else 1,
                       *(self.skip if dt > 0 else (0, 0)), Ws])
            self._w_stale = not rel
            return
        if self.fused:
            damp = float(np.exp(-self.glm_damp * ch * dt / self.dx))
            cu.launch(cu.fns["stage"], self._grid(nx, ny, nz), self.block,
                      [W, U0, Us, Un, Wo, float(dt), float(a), float(b), int(last), self.dx, damp, self.Uw, self.r_inj,
                       self.x0, self.wo, self.wn, self.smax, nz, ny, nx, self.per, float(ch), float(self.rho_floor), float(self.p_floor),
                       self.cool_idx])
            return
        for d in range(3):
            g = self._grid(nx + (d == 0), ny + (d == 1), nz + (d == 2), self.block if d < 2 else self.block_z)
            cu.launch(cu.fns[f"faces{d}"], g, self.block if d < 2 else self.block_z, [W, self.F[d], nz, ny, nx, self.per, float(ch),
                                                       float(self.rho_floor), float(self.p_floor)])
        damp = float(np.exp(-self.glm_damp * ch * dt / self.dx))
        cu.launch(cu.fns["update"], self._grid(nx, ny, nz), self.block,
                  [U0, Us, Un, Wo, self.F[0], self.F[1], self.F[2], float(dt), float(a), float(b), int(last),
                   self.dx, damp, self.Uw, self.r_inj, self.x0, self.wo, self.wn, self.smax, nz, ny, nx, float(self.rho_floor),
                   float(self.p_floor), self.cool_idx])

    def step(self, dt_max=None, dt_force=False):
        """dt_force: take dt_max even if a little above the CFL limit (nest.py sub-steps, at most 3% over)."""
        ch = self.smax_host
        dt = self.cfl * self.dx / ch
        if dt_max is not None:
            dt = dt_max if dt_force else min(dt, dt_max)
        Un = self.U if self._Un is None else self._Un  # in place (march) or ping-pong
        # MH with covered blocks (nest.py two-way): the corrector computes only the signal speed there and leaves
        # W2 stale; nest._restrict rewrites U and Wb over the whole covered region after every parent step.
        if self.integ == "mh":
            # Predictor W1 = W*(W^n, dt/2) per cell; corrector U += dt L(W*) with slopes from W^n, into W2.
            nz, ny, nx = self.nz, self.ny, self.nx
            Wh = self.Wh if self.Wh is not None else self.W1
            assert Wh.data_ptr() not in (self.Wb.data_ptr(), self.W2.data_ptr())
            self.cum.launch(self.cum.fns["mh_pred"], self._grid(nx, ny, nz, (32, 4, 4)), (32, 4, 4),
                            [self.Wb, Wh, float(0.5 * dt), self.dx, float(ch), nz, ny, nx, self.per,
                             float(self.rho_floor), float(self.p_floor)])
            self.smax[:1].zero_()
            self._stage(self.Wb, self.U, self.U, Un, self.W2, dt, 1.0, 0.0, 1, ch, cL=1.0, Ws=Wh)
            self.Wb, self.W2 = self.W2, self.Wb
        elif self.integ == "vl2":
            # Predictor: U1 = U + dt/2 L1(U), first order. Corrector: U = U + dt L(U1), PLM, with sources.
            self._stage(self.Wb, self.U, self.U, self.U1, self.W1, 0.5 * dt, 0.0, 1.0, 0, ch, ord1=True)
            self.smax[:1].zero_()
            self._stage(self.W1, self.U, self.U1, Un, self.Wb, dt, 1.0, 0.0, 1, ch, cL=1.0)
        else:
            # Stage 1: U1 = U + dt L(U). Stage 2: U = U/2 + (U1 + dt L(U1))/2, with sources.
            self._stage(self.Wb, self.U, self.U, self.U1, self.W1, dt, 0.0, 1.0, 0, ch)
            self.smax[:1].zero_()  # counters in smax[1:] keep running
            self._stage(self.W1, self.U, self.U1, Un, self.Wb, dt, 0.5, 0.5, 1, ch)
        if self._Un is not None:
            self._Un, self.U = self.U, Un
        if self.async_smax:
            # Read the signal speed one step late (2026-12-09): a blocking read after every step left the GPU idle
            # while Python queued the next one (~10% of a nested step). Relativistic speeds are bounded by 1, so a
            # one-step lag in the time step and the cleaning speed is safe.
            if self._ev is not None:
                self._ev.synchronize()
                self.smax_host = float(self._pin[0])
            self._pin.copy_(self.smax[:1], non_blocking=True)
            self._ev = torch.cuda.Event()
            self._ev.record()
        else:
            self.smax_host = float(self.smax[0])
        self.t += dt
        self.steps += 1
        return dt

    def advance(self, t_end, max_steps=10 ** 7):
        while self.t < t_end - 1e-12 and self.steps < max_steps:
            self.step(dt_max=t_end - self.t)



def rel_prim2cons(W, gam):
    """Relativistic conserved state (same layout and formulas as the kernel's flux())."""
    r, p = W[0], W[4]
    v, B = W[1:4], W[5:8]
    v2 = (v ** 2).sum(0).clamp(max=1 - 1e-7)
    B2, vb = (B ** 2).sum(0), (v * B).sum(0)
    g2 = 1 / (1 - v2)
    g = g2.sqrt()
    hm1 = gam / (gam - 1) * p / r
    D = r * g
    U = torch.empty_like(W)
    U[0] = D
    U[1:4] = (r * (1 + hm1) * g2 + B2) * v - vb * B
    U[4] = D * (g2 * v2 / (g + 1) + g * hm1) - p + 0.5 * B2 * (1 + v2) - 0.5 * vb * vb
    U[5:9] = W[5:9]
    U[NB:] = D * W[NB:]
    return U

# ---------------------------------------------------------------- checks
def check(n=48, steps=40, fused=True, hlld=0, diss=0, **kw):
    """Same PWN setup through both solvers: fields must agree to float32 rounding."""
    from pipeline.sim.hybrid import backbone as bb
    from pipeline.sim.hybrid.mhd import MHD
    with torch.no_grad():
        W, Ww, wind, info = bb.setup(n=n, diss=diss, **kw)
        ref, _ = bb.make_sim(n=n, fast=False, diss=diss, **kw)
        ref.riemann = "hlld" if hlld else "hll"
        Uw = prim2cons(Ww, info["gam"])
        fast = MHDFast(W, info["dx"], gam=info["gam"], cfl=0.3, rho_floor=1e-4 * info["rho_n"],
                       p_floor=1e-5 * info["p_n"], wind=(Uw, info["r_inj"], -1.0), cool_idx=NB + 1, fused=fused, hlld=hlld, diss=diss)
        # The reference applies the wind before the first step via inject only after steps; match its start.
        fast.U = ref.U.clone().contiguous()
        fast.Wb = ref.W().contiguous()
        fast.smax_host = ref.max_speed(ref.W())
        for s in range(steps):
            dt = ref.step()
            fast.step(dt_max=dt)
        a, b = ref.W(), fast.W()
        names = ["rho", "vx", "vy", "vz", "p", "Bx", "By", "Bz", "psi", "s_w", "tau"] + {11: [], 12: ["s_a"], 13: ["f", "s_a"]}[a.shape[0]]
        worst = 0.0
        for v, nm in enumerate(names):
            scale = float(a[v].abs().max()) + 1e-12
            e = float((a[v] - b[v]).abs().max()) / scale
            worst = max(worst, e)
            print(f"  {nm:4s} max |diff| / max |value| {e:.2e}")
        print("check", "PASS" if worst < 1e-3 else "FAIL", f"worst {worst:.2e} after {steps} steps, t ref {ref.t:.4f} fast {fast.t:.4f}")


def bench(n=128, steps=50, fused=True, block=(32, 4, 2)):
    from pipeline.sim.hybrid import backbone as bb
    with torch.no_grad():
        W, Ww, wind, info = bb.setup(n=n)
        Uw = prim2cons(Ww, info["gam"])
        sim = MHDFast(W, info["dx"], gam=info["gam"], wind=(Uw, info["r_inj"], -1.0), cool_idx=NB + 1,
                      fused=fused, block=block)
        sim.step()
        torch.cuda.synchronize()
        import time
        t0 = time.time()
        for _ in range(steps):
            sim.step()
        torch.cuda.synchronize()
        s = (time.time() - t0) / steps
        tag = "fused" if fused else "faces+update"
        print(f"{tag} block {block} {n}^3: {s * 1000:.2f} ms/step, {n ** 3 / s:.2e} cell-steps/s")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    check(fused=True)
    bench(n, fused=False)
    for blk in ((32, 4, 2), (32, 2, 2), (16, 4, 4), (64, 2, 1), (32, 8, 1), (128, 1, 1)):
        bench(n, fused=True, block=blk)
