"""Hybrid system 2: the renderer. Turns backbone cubes into a sky (8 Chandra bands) for observe.py. Prototype.

Per cell (Del Zanna et al. 2006, synthetic synchrotron maps from MHD):
    j(E) ~ s_w p |B_perp|^(Gamma0) D^(Gamma0 + 1) E^-Gamma0 exp(-E / E_cut)      (photons per keV)
    s_w      wind material share;  p  pressure (stands in for the particle energy density)
    B_perp   field across the line of sight;  D  Doppler factor from the flow velocity (beta = v / c)
    E_cut    synchrotron cut-off from cooling: electrons left the shock with an energy that drops as
             1 / eps = k tau, tau = integral of B^2 dt (backbone tracer). Photon cut-off ~ B eps^2, so
             E_cut = E_ts (B_perp / B_ref) / (1 + k tau)^2. k is the render-time cooling strength.
Each cell's spectrum goes through the same response and absorption as the rest of the simulator
(pipeline/sim/spectra.py), so soft and hard bands, and the RGB, come out of the cooling, not from tuning.
Also: the pulsar as a point source. Not yet: light-travel delays, sub-cell texture.

The sky object has the contract make.build and observe expect: rate(year) -> (8, n, n), nh, params().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pipeline.sim import spectra
from pipeline.sim.hybrid.backbone import OUT

C_KMS = 299792.458

# Fused sight-line kernel (2026-12-10): HybridSky.emit in one launch per pass (the whole box, then each nested
# level's depth range). One thread per sky pixel marches its depth samples, takes each sample from the finest level
# holding it, samples trilinearly exactly like grid_sample (align_corners=False, zero padding; the composition field
# with border padding) and sums the 8 synchrotron and 8 thermal bands in registers. Same formulas as the torch path
# (FUSED_EMIT = False: the reference). Measured: 37.5 -> 1.3 ms per 256^2 x 96 view; 7-level Crab 400-560 -> 11-24
# ms; equal to 2e-7 on float32 states. On bfloat16 states the torch path rounds its sample coordinates to bfloat16
# (up to half a cell off, ~1% per pixel); this kernel keeps them in float32.
EMIT_SRC = r"""
__device__ __forceinline__ void tri(float x, float y, float z, int D, int H, int W, int border,
                                    int* o, float* w) {
    // grid_sample, align_corners=False: (x, y, z) in [-1, 1] -> 8 corner offsets and weights (zero padding:
    // weight 0 outside; border: clamped coordinates)
    float ix = ((x + 1.f) * W - 1.f) * 0.5f, iy = ((y + 1.f) * H - 1.f) * 0.5f, iz = ((z + 1.f) * D - 1.f) * 0.5f;
    if (border) {
        ix = fminf(fmaxf(ix, 0.f), W - 1.f); iy = fminf(fmaxf(iy, 0.f), H - 1.f); iz = fminf(fmaxf(iz, 0.f), D - 1.f);
    }
    const float fx = floorf(ix), fy = floorf(iy), fz = floorf(iz);
    const int x0 = (int)fx, y0 = (int)fy, z0 = (int)fz;
    const float ax = ix - fx, ay = iy - fy, az = iz - fz;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        const int xx = x0 + (c & 1), yy = y0 + ((c >> 1) & 1), zz = z0 + (c >> 2);
        const bool in = xx >= 0 && xx < W && yy >= 0 && yy < H && zz >= 0 && zz < D;
        w[c] = in ? ((c & 1) ? ax : 1.f - ax) * (((c >> 1) & 1) ? ay : 1.f - ay) * ((c >> 2) ? az : 1.f - az) : 0.f;
        o[c] = in ? (zz * H + yy) * W + xx : 0;
    }
}
__device__ __forceinline__ void samp(const float* __restrict__ Ci, int D, int H, int W, float x, float y, float z,
                                     float* F) {
    // C interleaved: 12 floats per cell (11 fields + pad), three 16-byte loads per corner
    int o[8]; float w[8];
    tri(x, y, z, D, H, W, 0, o, w);
    #pragma unroll
    for (int ch = 0; ch < 12; ch++) F[ch] = 0.f;
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        const float4* q = reinterpret_cast<const float4*>(Ci) + (long)o[c] * 3;
        const float4 a = __ldg(q), b = __ldg(q + 1), e = __ldg(q + 2);
        const float wc = w[c];
        F[0] += wc * a.x; F[1] += wc * a.y; F[2] += wc * a.z; F[3] += wc * a.w;
        F[4] += wc * b.x; F[5] += wc * b.y; F[6] += wc * b.z; F[7] += wc * b.w;
        F[8] += wc * e.x; F[9] += wc * e.y; F[10] += wc * e.z;
    }
}
__device__ __forceinline__ float nan0(float a, float nanv, float posv) {
    return isnan(a) ? nanv : (isinf(a) ? (a > 0.f ? posv : -3.4028235e38f) : a);
}
extern "C" __global__ void emit_box(const float* __restrict__ C, int D, int H, int W, int nch,
        const float* __restrict__ g, int L, int m, float ds, float nx, float ny, float nz,
        const float* __restrict__ R, float g0, float vmax, float bref, float e_ts, float kc, float reacc,
        float fsyn, float ginj, float cool, float bG, float lec0, float dlec,
        const float* __restrict__ comp, int cn, const float* __restrict__ TH0, const float* __restrict__ TH1,
        const float* __restrict__ A0, const float* __restrict__ A1, float kt0, float T_ref, float lkt0, float dlkt,
        float nH, float Tk, float* __restrict__ out, float* __restrict__ outt,
        int li, int nlev, const long long* __restrict__ lptr, const int* __restrict__ ln, const float* __restrict__ lpar) {
    // Nested levels (coarse to fine): level l is lptr[l] (interleaved, ln[l]^3 cells) covering [-h, h]^3, h = lpar[2l],
    // used inside |x| < lpar[2l + 1] = h (1 - 2 / n). A sample counts in pass li (-1: the whole-box pass) only when
    // the finest level holding it is li, and takes its fields from that level (as the torch path).
    const int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= m || py >= m) return;
    const long S = (long)D * H * W;
    float acc[8], acct[8];
    #pragma unroll
    for (int b = 0; b < 8; b++) { acc[b] = 0.f; acct[b] = 0.f; }
    const float k0 = __expf(lkt0);
    for (int s = 0; s < L; s++) {
        const float* gp = g + (((long)s * m + py) * m + px) * 3;
        const float gx = gp[0], gy = gp[1], gz = gp[2];
        int fin = -1;
        const float ax_ = fabsf(gx), ay_ = fabsf(gy), az_ = fabsf(gz);
        for (int l = 0; l < nlev; l++) {
            const float bx = lpar[2 * l + 1];
            if (ax_ < bx && ay_ < bx && az_ < bx) fin = l; else break;
        }
        if (fin != li) continue;
        int o[8]; float w[8];
        float F[12];
        if (fin < 0) samp(C, D, H, W, gx, gy, gz, F);
        else {
            const float ih = 1.f / lpar[2 * fin];
            const int nl = ln[fin];
            samp(reinterpret_cast<const float*>(lptr[fin]), nl, nl, nl, gx * ih, gy * ih, gz * ih, F);
        }
        const float p = F[0], sw = fminf(fmaxf(F[7], 0.f), 1.f), tau = fmaxf(F[8], 0.f);
        float vx = F[1], vy = F[2], vz = F[3];
        const float Bx = F[4], By = F[5], Bz = F[6];
        const float Bn = Bx * nx + By * ny + Bz * nz;
        float Bp, Dp;
        float tau_e = tau;
#if REACC_ON
        { const float tc = reacc * (Bx * Bx + By * By + Bz * Bz); tau_e = tau * tc / (tau + tc + 1e-30f); }
#endif
#if REL
        {
            const float vv = fmaxf(sqrtf(vx * vx + vy * vy + vz * vz), 1e-9f);
            const float sc = fminf(vv, vmax) / vv;
            vx *= sc; vy *= sc; vz *= sc;
            const float b2 = vx * vx + vy * vy + vz * vz;
            const float G = 1.f / sqrtf(1.f - b2);
            const float bn = vx * nx + vy * ny + vz * nz;
            Dp = 1.f / (G * (1.f - bn));
            const float Bv = Bx * vx + By * vy + Bz * vz;
            Bp = sqrtf(fmaxf(((Bx * Bx + By * By + Bz * Bz) - Dp * Dp * Bn * Bn + 2.f * G * Dp * Bn * Bv) / (G * G), 1e-12f));
        }
#else
        {
            const float ex = Bx - Bn * nx, ey = By - Bn * ny, ez = Bz - Bn * nz;
            Bp = sqrtf(fmaxf(ex * ex + ey * ey + ez * ez, 1e-12f));
            const float beta = fminf(sqrtf(vx * vx + vy * vy + vz * vz), 0.9f);
            const float bn = fminf(fmaxf(vx * nx + vy * ny + vz * nz, -0.9f), 0.9f);
            Dp = sqrtf(1.f - beta * beta) / (1.f - bn);
        }
#endif
        const float fr = NCH > 10 ? fminf(fmaxf(F[10], 0.f), 1.f) : sw;
        float amp = fr * fmaxf(p, 0.f) * __powf(Bp, g0) * __powf(Dp, g0 + 1.f);
        float ec;
#if PHYS
        amp *= fsyn;
        {
            const float gm = 1.f / (1.f / ginj + cool * tau_e);
            ec = 1.74e-11f * gm * gm * Bp * bG * Dp;
            amp *= __expf(-0.5f * fminf(fmaxf(1.f / fmaxf(ec, 1e-30f) - 1.f / exp10f(lec0), 0.f), 80.f));
        }
#else
        { const float q = 1.f + kc * tau_e; ec = e_ts * Dp * (Bp / bref) / (q * q); }
#endif
        ec = nan0(ec, 1e-6f, 1e6f);
        amp = nan0(amp, 0.f, 0.f) * ds;
        {
            const float x = fminf(fmaxf((log10f(fmaxf(ec, 1e-6f)) - lec0) / dlec, 0.f), NE - 1.001f);
            const int j0 = (int)floorf(x);
            const float f = x - j0;
            #pragma unroll
            for (int b = 0; b < 8; b++) acc[b] += amp * (__ldg(R + b * NE + j0) * (1.f - f) + __ldg(R + b * NE + j0 + 1) * f);
        }
#if THERMAL
        {
            const float rho = fmaxf(F[9], 0.f);
            const float rb = sqrtf(gx * gx + gy * gy + gz * gz);
            const float win = fminf(fmaxf((0.97f - rb) / 0.15f, 0.f), 1.f);
            float em = (1.f - sw) * rho * rho * win * ds;
            const float kt = kt0 * (fmaxf(p, 1e-12f) / fmaxf(rho, 1e-12f)) / T_ref;
            const float x = fminf(fmaxf((__logf(fmaxf(kt, 1e-6f)) - lkt0) / dlkt, 0.f), NKT - 1.001f);
            const int j0 = (int)floorf(x);
            const float f = x - j0;
            tri(gx, gy, gz, cn, cn, cn, 1, o, w);
            float cm = 0.f;
            #pragma unroll
            for (int c = 0; c < 8; c++) cm += w[c] * __ldg(comp + o[c]);
#if PHYS
            {
                const float T = (fmaxf(p, 1e-30f) / fmaxf(rho, 1e-30f)) * Tk;
                const float below = __expf(-0.5f * fmaxf(1.f / fmaxf(kt, 1e-6f) - 1.f / k0, 0.f));
                const float Sth = cm * (A0[j0] * (1.f - f) + A0[j0 + 1] * f) + (1.f - cm) * (A1[j0] * (1.f - f) + A1[j0 + 1] * f);
                em = em * nH * nH * rsqrtf(T) * Sth * below;
            }
#endif
            #pragma unroll
            for (int b = 0; b < 8; b++)
                acct[b] += em * (cm * (TH0[j0 * 8 + b] * (1.f - f) + TH0[(j0 + 1) * 8 + b] * f)
                                 + (1.f - cm) * (TH1[j0 * 8 + b] * (1.f - f) + TH1[(j0 + 1) * 8 + b] * f));
        }
#endif
    }
    const long pix = (long)py * m + px, mm = (long)m * m;
    #pragma unroll
    for (int b = 0; b < 8; b++) { out[b * mm + pix] += acc[b]; outt[b * mm + pix] += acct[b]; }
}
"""
_EMIT_K = {}
FUSED_EMIT = True  # False: the torch reference path everywhere
# Sub-grid electron ages (2026-12-10): a cell holds one cooling tracer, so its X-ray cut-off E_cut is one number,
# and a cut-off near the Chandra band switches the cell on or off. Real cells mix electrons of many ages (turbulent
# mixing, different streamlines). AGE_SPREAD is the spread of log10 E_cut (dex) the band response is averaged over.
import os as _os
AGE_SPREAD = float(_os.environ.get("AGE_SPREAD", 0.0))
# In-place re-acceleration (2026-12-10): turbulence and reconnection (kinking jets, the torus) keep re-energising the
# pairs, so their energy-weighted age cannot grow much past the cooling of one re-acceleration time: tau_eff =
# tau tc / (tau + tc), tc = (REACC in code time) * B^2. REACC is in years. Measured on the saved Crab (crab1k8x): the
# polar outflow has 4x the equator's pressure but particle ages ~1e5x older, so without it the jets are dark; with
# 0.6-20 yr a jet appears where the real one is (scan: data/hybrid/crab_reacc.png). Default 20 yr (the weakest
# tested; about an X-ray cooling time in a Crab-like field). REACC=0 in the environment: off.
REACC = float(_os.environ.get("REACC", 20.0))
# The same ceiling for unitless renders (fastgen: cooling strength k, field scale B_ref), in cooling times: k tau_eff
# <= REACC_COOL (B / B_ref)^2, i.e. re-acceleration within REACC_COOL cooling times at the reference field. 0 = off.
REACC_COOL = float(_os.environ.get("REACC_COOL", 0.0))


def px_per_yr(v_kms, d_pc, pix=0.492):
    return v_kms / (4.74 * d_pc) / pix


class HybridSky:
    def __init__(self, name, n=512, d_pc=2000.0, nh=0.35, rate_total=1200.0, ts_px=28.0, inc_deg=63.0, pa_deg=126.0,
                 gamma0=1.6, e_ts=100.0, k_cool=1.0, psr_share=0.08, year0=1999.0, los=160, th_share=0.0, kt0=0.8,
                 mixes=("si", "fe"), comp_seed=0, cubes=None, meta=None, zoom=1.0, dev="cuda"):
        self.name, self.n, self.d, self.nh, self.rate_total = name, n, d_pc, nh, rate_total
        self.dir = OUT / name
        self.meta = meta or json.loads((self.dir / "meta.json").read_text())
        self.rel = bool(self.meta.get("rel") or 0)
        # Doppler speed cap: the wind Lorentz factor. Shocked flow cannot physically outrun the wind; faster cells
        # are light hot bubbles at the solver cap (numerical) and showed as white speckle at Doppler factors ~30.
        self.vmax = float(np.sqrt(1 - 1 / float(self.meta.get("gamma_w") or 5.0) ** 2))
        # Without cubes in RAM, only every keep_every-th cube is on disk.
        self.keep = 1 if cubes is not None else int(self.meta.get("keep_every", 1))
        self.times = np.array(self.meta.get("times", [0.0]))[::self.keep]
        self.ppc = ts_px / self.meta["R_ts"]  # sky px per code length
        self.yr_code = px_per_yr(C_KMS, d_pc) / self.ppc  # code time per year
        self.ppc *= zoom  # magnify the image only (quick tests): the time scale above is unchanged
        u_ = self.meta.get("units") or {}
        # years -> code time. Physical units only (snr runs): with fastgen's free cooling scale k (no units) a ceiling in
        # years switched cooling off entirely (seed 3000 mid: r50 3.0 -> 5.2 R_ts, hardness gradient sign flipped).
        self.reacc = REACC / u_["T_yr"] if u_.get("T_yr") else 0.0
        self.reacc_cool = 0.0 if u_.get("T_yr") else REACC_COOL  # unitless: set once B_ref is known (_set_reacc)
        self.year0, self.inc, self.pa = year0, np.radians(inc_deg), np.radians(pa_deg)
        self.g0, self.e_ts, self.k, self.psr_share, self.los, self.dev = gamma0, e_ts, k_cool, psr_share, los, dev
        self.kind = "hybrid-" + name
        # Band response for a cut-off power law, on a grid of log10 E_cut (keV).
        self.lec = np.linspace(-1.0, 3.0, 81)
        E = spectra.E
        f = spectra.AREA * spectra.absorb(nh) * spectra.DE
        b = spectra._band
        ok = (b >= 0) & (b < 8)
        def resp(le):
            return np.bincount(b[ok], (E ** -gamma0 * np.exp(-E / 10 ** le) * f)[ok], minlength=8)
        if AGE_SPREAD > 0:  # electrons of mixed ages in one cell: average over a lognormal spread of E_cut
            xs = np.linspace(-2.5, 2.5, 11) * AGE_SPREAD
            w = np.exp(-0.5 * (xs / AGE_SPREAD) ** 2)
            w /= w.sum()
            R = np.stack([sum(wk * resp(le + xk) for wk, xk in zip(w, xs)) for le in self.lec], 1)
        else:
            R = np.stack([resp(le) for le in self.lec], 1)
        self.R = torch.tensor(R / R[:, -1].sum(), dtype=torch.float32, device=dev)  # (8, nE)
        self.Rsum = float(R[:, -1].sum())  # detected photons (area-weighted) of E^-gamma0 per keV at 1 keV
        self.psr = torch.tensor(spectra.to_bands(E ** -1.6, nh), dtype=torch.float32, device=dev)
        # Thermal X-rays from the gas that is not wind (ejecta, clouds): weight rho^2, temperature from p / rho,
        # kT = kt0 where the gas has the starting ejecta temperature. Band shapes from spectra.Tables (same
        # absorption and response). Composition: 2 element mixes blended by a fixed random field
        # (approximation: composition is not carried by the flow yet). th_share = thermal / all light.
        self.th_share, self.kt0, self.mixes = th_share, kt0, tuple(mixes)
        if th_share > 0:
            tab = spectra.Tables(nh)
            self.TH = [torch.tensor(tab.th[m] / tab.th[m].sum(1, keepdims=True), dtype=torch.float32, device=dev)
                       for m in self.mixes]  # (nkT, 8), each row sums to 1
            self.lkt = (float(np.log(tab.KTS[0])), float(np.log(tab.KTS[1] / tab.KTS[0])), len(tab.KTS))
            from pipeline.sim.hybrid.backbone import _grf
            self.comp = torch.sigmoid(2.0 * _grf(64, 3.0, 1.5, comp_seed, dev))[None, None]
            m = self.meta
            self.T_ref = m["p_n"] / (m["rho_n"] * m["chi"])
        self.cubes = cubes  # optional {k: array} in RAM (generate.py); else cubes are read from disk
        self._cache = {}
        self._norm = None
        self._bref = None
        self._grid = None
        self._phys_setup()

    def _phys_setup(self):
        """Physical brightness (meta["phys"], with meta["units"] from snr.py; 2026-12-09). Absolute emissivities
        instead of a fixed thermal share and a tuned cooling knob. Assumptions (inputs): X-ray electrons hold a share
        EPS_E of the local plasma energy density 3 p in a power law N(gamma) ~ gamma^-s, s = 2 gamma0 - 1, from
        GMIN (the Crab's spectral break, Atoyan & Aharonian 1996) up, injected at the termination shock up to GINJ.
          synchrotron: Rybicki & Lightman eq. 6.36, photons / s / cm^3 / keV at 1 keV
          cooling:     1 / gamma = 1 / GINJ + sigma_T / (6 pi m_e c) int B^2 dt   (int B^2 dt = the tau tracer)
          cut-off:     E_c = 1.74e-11 gamma^2 B_perp keV (gauss), Doppler shifted
          thermal:     bremsstrahlung 2.07e-11 n_H^2 T^-1/2 E^-1 exp(-E / kT) photons / s / cm^3 / keV (gaunt 1.2,
                       n_e = 1.2 n_H, sum Z^2 n_i = 1.4 n_H), lines from spectra.thermal on top
        Both kinds then share one brightness scale; their ratio is physical."""
        u = self.meta.get("units")
        self.phys = bool(self.meta.get("phys")) and u is not None
        if not self.phys:
            return
        from math import gamma as G_
        q, me, c, h, mp, kB = 4.803e-10, 9.109e-28, 2.998e10, 6.626e-27, 1.6726e-24, 1.3807e-16
        s = 2 * self.g0 - 1
        EPS_E, GMIN, self.GINJ = 0.5, 1e6, 1e9
        nu1 = 2.418e17  # Hz at 1 keV
        ks = (np.sqrt(3) * q ** 3 * G_(s / 4 + 19 / 12) * G_(s / 4 - 1 / 12) / (me * c ** 2 * (s + 1) * h)
              * (2 * np.pi * me * c * nu1 / (3 * q)) ** (-(s - 1) / 2))
        kC = EPS_E * 3 * (s - 2) * GMIN ** (s - 2) / (me * c ** 2)  # C per erg/cm^3 of pressure
        self.fsyn = ks * kC * u["P_cgs"] * u["B_gauss"] ** self.g0 * self.Rsum  # code amp -> detected photons
        # Calibration (measured 2026-12-09, snr crab1k at 1010 yr): first-principles synchrotron L_X was 1.7e35 erg/s,
        # 118x below the Crab's ~4% of spin-down: the particle law lets ~3.5% of the shocked wind radiate and the
        # field is ~2x weaker than the Crab's. syn_cal rescales to the Crab's efficiency (1 = first principles).
        self.fsyn *= u.get("syn_cal", 1.0)
        self.bG = u["B_gauss"]
        self.cool = 1.29e-9 * u["B_gauss"] ** 2 * u["T_yr"] * 3.156e7  # per unit of the tau tracer
        self.nH = u["rho_cgs"] / (1.4 * mp)
        self.Tk = 0.6 * mp * c ** 2 / kB  # K per unit p / rho
        if self.th_share > 0:
            from pipeline.sim import spectra
            E = spectra.E
            f = spectra.AREA * spectra.absorb(self.nh) * spectra.DE
            b = spectra._band
            ok = (b >= 0) & (b < 8)
            tab = spectra.Tables(self.nh)
            self.THabs = [torch.tensor([float((spectra.thermal(k, m) * f)[ok].sum()) * 2.07e-11 for k in tab.KTS],
                                       dtype=torch.float32, device=self.dev) for m in self.mixes]

    def _set_reacc(self):
        if self.reacc_cool > 0 and not self.phys and self._bref:
            self.reacc = self.reacc_cool / (max(self.k, 1e-12) * self._bref ** 2)

    def params(self):
        return dict(kind=self.kind, arch="hybrid", d_pc=self.d, nh=self.nh, rate=self.rate_total,
                    inc_deg=float(np.degrees(self.inc)), pa_deg=float(np.degrees(self.pa)), k_cool=self.k,
                    gamma0=self.g0, ts_px=self.ppc * self.meta["R_ts"], backbone=self.meta)

    def _sample_grid(self, smax=1.42):
        """Sky pixel (x right, y up) and depth s -> backbone coordinates. Spin axis z in the box; the observer looks
        along -n; sky axes: e_up is the spin axis projected (rotated by PA), e_r completes the frame.
        smax: depth range [-smax, smax] of the self.los samples (1.42 covers the box; smaller for a nested level)."""
        if not hasattr(self, "_grids"):
            self._grids = {}
        if smax in self._grids:
            return self._grids[smax]
        i = self.inc
        nvec = np.array([np.sin(i), 0.0, np.cos(i)])  # toward the observer, box frame
        e_up = np.array([-np.cos(i), 0.0, np.sin(i)])  # spin axis projected on the sky
        e_r = np.cross(e_up, nvec)
        # Tilted spin axis: rotate the whole viewing frame with it (Rz(az) Ry(t) maps z onto the axis).
        t, az = np.radians(self.meta.get("tilt_deg", 0.0)), np.radians(self.meta.get("tilt_az_deg", 0.0))
        Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        R = Rz @ Ry
        nvec, e_up, e_r = R @ nvec, R @ e_up, R @ e_r
        m = int(np.ceil(2 * 1.0 * self.ppc * 1.42 / 2)) * 2  # sky px spanned by the box diagonal
        m = min(m, self.n)
        half = m / 2
        u = (torch.arange(m, device=self.dev, dtype=torch.float32) + 0.5 - half) / self.ppc  # code units
        s = torch.linspace(-smax, smax, self.los, device=self.dev)
        S, Y, X = torch.meshgrid(s, u, u, indexing="ij")
        # Depth jitter per pixel, fixed (seeded): samples are ~2 cells apart along the line of sight, and thin
        # emitting sheets aliased into wood-grain stripes. A fixed offset turns that into fine static noise.
        gj = torch.Generator(device="cpu").manual_seed(12345)
        jit = (torch.rand((m, m), generator=gj) - 0.5).to(self.dev) * float(s[1] - s[0])
        S = S + jit[None]
        ca, sa = np.cos(self.pa), np.sin(self.pa)
        # Sky rotation by PA: the projected spin axis points at PA (east of north = left of up in images).
        Xr, Yr = ca * X + sa * Y, -sa * X + ca * Y
        P = [Xr * float(e_r[k]) + Yr * float(e_up[k]) + S * float(nvec[k]) for k in range(3)]
        g = torch.stack(P, -1)  # (s, y, x, 3) box coords in [-1, 1]: grid_sample wants (x, y, z)
        self._grids[smax] = (g[None], torch.tensor(nvec, dtype=torch.float32, device=self.dev), m, float(s[1] - s[0]))
        return self._grids[smax]

    def _image(self, k):
        if k in self._cache:
            return self._cache[k]
        if self.cubes is not None:
            C = torch.from_numpy(self.cubes[k]).to(self.dev).float()
        else:
            f = self.dir / f"cube_{k * self.keep:03d}"
            C = load_q(f.with_suffix(".npz"), self.dev) if f.with_suffix(".npz").exists() else                 torch.from_numpy(np.load(f.with_suffix(".npy"))).to(self.dev).float()
        out = self.emit(C)
        self._cache[k] = out
        return out

    def emit(self, C, Cf=None, half=0.5):
        """Synchrotron and thermal images (8, m, m) of one backbone state C (fields as in snapshot, on device).
        Cf: optional nested fine-grid state covering [-half, half]^3 (nest.py); used wherever it exists."""
        if FUSED_EMIT and C.shape[0] <= 11 and C.is_cuda:
            return self._emit_fused(C, Cf, half)
        g, nvec, m, ds = self._sample_grid()
        # Nested levels: Cf is one fine state covering [-half, half]^3, or a list [(state, half), ...];
        # each is used wherever it exists, finer ones last.
        lv = [] if Cf is None else (sorted(Cf, key=lambda e: -e[1]) if isinstance(Cf, list) else [(Cf, half)])
        boxes = [hl * (1 - 2.0 / Cl.shape[-1]) for Cl, hl in lv]  # where each level's data is used
        # Multi-resolution ray marching (2026-12-09): one depth pass over the whole box, then one pass per nested
        # level over that level's box with the same sample count (so the spacing shrinks with the level). Each
        # sample is weighted by its path length and counts only inside its own level and outside finer ones.
        passes = [(g, ds, None)] + [self._sample_grid(round(1.74 * hl, 6))[0::3] + (i,)
                                     for i, (Cl, hl) in enumerate(lv)]
        out = torch.zeros((8, m, m), device=self.dev)
        outt = torch.zeros((8, m, m), device=self.dev)
        thermal = self.th_share > 0 and C.shape[0] >= 10
        Bref = None
        for gp, dsp, li in passes:
          L = gp.shape[1]
          for a in range(0, L, 32):
            gs = gp[:, a:a + 32]
            inside = [(gs[0].abs() < bx).all(-1) for bx in boxes]
            if li is None:  # the whole-box pass counts only outside every nested box
                wgt = torch.full(gs.shape[1:4], dsp, device=self.dev)
                for ins_ in inside:
                    wgt = wgt * (~ins_)
            else:  # a level's pass counts inside its own box and outside the next finer box
                wgt = inside[li].float() * dsp
                if li + 1 < len(boxes):
                    wgt = wgt * (~inside[li + 1])
            if not bool((wgt > 0).any()):
                continue
            F = torch.nn.functional.grid_sample(C[None], gs.to(C.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)[0].float()
            for Cl, hl in lv:
                Ff = torch.nn.functional.grid_sample(Cl[None], (gs / hl).to(Cl.dtype), mode="bilinear", padding_mode="zeros",
                                                     align_corners=False)[0].float()
                ins = (gs[0].abs() < hl * (1 - 2.0 / Cl.shape[-1])).all(-1)
                F = torch.where(ins[None], Ff, F)
            p, v, B, sw, tau = F[0], F[1:4], F[4:7], F[7].clamp(0, 1), F[8].clamp(min=0)
            if self.reacc > 0:  # re-acceleration ceiling on the particle age (REACC above)
                tc = self.reacc * (B ** 2).sum(0)
                tau = tau * tc / (tau + tc + 1e-30)
            Bn = (B * nvec[:, None, None, None]).sum(0)
            Bp = torch.sqrt(((B - Bn * nvec[:, None, None, None]) ** 2).sum(0).clamp(min=1e-12))
            if Bref is None:  # field scale of the cut-off: fixed by the first state rendered, so frames compare
                if self._bref is None:
                    self._bref = float(torch.sqrt((C[4:7].float() ** 2).sum(0))[C[7] > 0.5].median()) if (C[7] > 0.5).any() else 1.0
                Bref = self._bref
                self._set_reacc()
            if self.rel:
                # Relativistic flow (rel=1): true Doppler factor and the field in the plasma frame, the one the
                # electrons radiate in (Del Zanna et al. 2006 eq. 5, Lyutikov et al. 2016, paper):
                # |B'_perp| = sqrt(B^2 - D^2 (B.n)^2 + 2 G D (B.n)(B.v)) / G.  Speed capped at the solver cap.
                vv = v.norm(dim=0).clamp(min=1e-9)
                sc = (vv.clamp(max=self.vmax) / vv)
                v = v * sc
                b2 = (v ** 2).sum(0)
                G = 1 / torch.sqrt(1 - b2)
                bn = (v * nvec[:, None, None, None]).sum(0)
                D = 1 / (G * (1 - bn))
                Bv = (B * v).sum(0)
                Bp = torch.sqrt((((B ** 2).sum(0) - D ** 2 * Bn ** 2 + 2 * G * D * Bn * Bv) / G ** 2).clamp(min=1e-12))
            else:
                beta = v.norm(dim=0).clamp(max=0.9)
                bn = (v * nvec[:, None, None, None]).sum(0).clamp(-0.9, 0.9)
                D = torch.sqrt(1 - beta ** 2) / (1 - bn)
            fr = F[10].clamp(0, 1) if F.shape[0] > 10 else sw  # radiating share (diss=2) or all wind matter
            amp = fr * p.clamp(min=0) * Bp ** self.g0 * D ** (self.g0 + 1)
            if self.phys:
                amp = amp * self.fsyn
                gm = 1 / (1 / self.GINJ + self.cool * tau)
                ec = 1.74e-11 * gm ** 2 * Bp * self.bG * D
                # under the response table (E_c < 0.1 keV) the clamped column would leak ~1%: add the Wien factor
                amp = amp * torch.exp(-0.5 * (1 / ec.clamp(min=1e-30) - 1 / 10 ** self.lec[0]).clamp(min=0, max=80))
            else:
                ec = self.e_ts * D * (Bp / Bref) / (1 + self.k * tau) ** 2
            ec = torch.nan_to_num(ec, nan=1e-6, posinf=1e6)
            amp = torch.nan_to_num(amp, nan=0.0, posinf=0.0) * wgt
            x = ((torch.log10(ec.clamp(min=1e-6)) - self.lec[0]) / (self.lec[1] - self.lec[0])).clamp(0, len(self.lec) - 1.001)
            j0 = x.floor().long()
            f = x - j0
            for b in range(8):
                Rb = self.R[b]
                out[b] += (amp * (Rb[j0] * (1 - f) + Rb[j0 + 1] * f)).sum(0)
            if thermal:
                rho = F[9].clamp(min=0)
                rb = gs[0].norm(dim=-1)
                win = ((0.97 - rb) / 0.15).clamp(0, 1)  # fade before the box edge (the box is not the remnant)
                em = (1 - sw) * rho ** 2 * win * wgt
                kt = self.kt0 * (p.clamp(min=1e-12) / rho.clamp(min=1e-12)) / self.T_ref
                x = ((torch.log(kt.clamp(min=1e-6)) - self.lkt[0]) / self.lkt[1]).clamp(0, self.lkt[2] - 1.001)
                j0 = x.floor().long()
                f = x - j0
                cm = torch.nn.functional.grid_sample(self.comp, gs, mode="bilinear", padding_mode="border",
                                                     align_corners=False)[0, 0]
                if self.phys:  # absolute: n_H^2 T^-1/2 times the detected photons of the spectrum at this kT
                    T = (p.clamp(min=1e-30) / rho.clamp(min=1e-30)) * self.Tk
                    k0 = float(np.exp(self.lkt[0]))
                    below = torch.exp(-0.5 * (1 / kt.clamp(min=1e-6) - 1 / k0).clamp(min=0))  # under the table: Wien tail
                    Sth = sum(w * (A[j0] * (1 - f) + A[j0 + 1] * f) for w, A in ((cm, self.THabs[0]), (1 - cm, self.THabs[-1])))
                    em = em * self.nH ** 2 * T.rsqrt() * Sth * below
                for b in range(8):
                    sh = sum(w * (T[:, b][j0] * (1 - f) + T[:, b][j0 + 1] * f)
                             for w, T in ((cm, self.TH[0]), (1 - cm, self.TH[-1])))
                    outt[b] += (em * sh).sum(0)
        return (out, outt) if thermal else (out, None)

    def _emit_fused(self, C, Cf=None, half=0.5):
        """emit() in one kernel launch per pass (EMIT_SRC): the whole box, then each nested level's own depth range."""
        from pipeline.sim.hydro_cuda import _Cuda
        g, nvec, m, ds = self._sample_grid()
        nch = C.shape[0]

        def inter(X):  # interleaved, 12 floats per cell
            Xi = torch.zeros(tuple(X.shape[1:]) + (12,), device=X.device)
            Xi[..., :nch] = X.permute(1, 2, 3, 0)
            return Xi
        Ci = inter(C)
        lv = [] if Cf is None else (sorted(Cf, key=lambda e: -e[1]) if isinstance(Cf, list) else [(Cf, half)])
        Li = [inter(Cl.float()) for Cl, hl in lv]
        assert all(Cl.shape[0] == nch and Cl.shape[1] == Cl.shape[2] == Cl.shape[3] for Cl, _ in lv)
        lptr = torch.tensor([x.data_ptr() for x in Li] or [0], dtype=torch.int64, device=self.dev)
        ln = torch.tensor([Cl.shape[-1] for Cl, _ in lv] or [1], dtype=torch.int32, device=self.dev)
        lpar = torch.tensor(sum(([float(hl), float(hl * (1 - 2.0 / Cl.shape[-1]))] for Cl, hl in lv), []) or [1.0, 0.0],
                            dtype=torch.float32, device=self.dev)
        passes = [(g, ds, -1)] + [self._sample_grid(round(1.74 * hl, 6))[0::3] + (i,) for i, (Cl, hl) in enumerate(lv)]
        thermal = self.th_share > 0 and C.shape[0] >= 10
        nkt = int(self.lkt[2]) if thermal else 2
        if self._bref is None:  # field scale of the cut-off: fixed by the first state rendered (as the torch path)
            self._bref = float(torch.sqrt((C[4:7].float() ** 2).sum(0))[C[7] > 0.5].median()) if (C[7] > 0.5).any() else 1.0
        self._set_reacc()
        key = (nch, int(self.rel), int(self.phys), int(thermal), len(self.lec), nkt, self.reacc > 0)
        if key not in _EMIT_K:
            cu = _Cuda()
            src = (f"#define REACC_ON {int(self.reacc > 0)}\n"
                   f"#define NCH {nch}\n#define REL {int(self.rel)}\n#define PHYS {int(self.phys)}\n"
                   f"#define THERMAL {int(thermal)}\n#define NE {len(self.lec)}\n#define NKT {nkt}\n" + EMIT_SRC)
            cu.fns = cu.compile(src, ["emit_box"])
            _EMIT_K[key] = cu
        cu = _EMIT_K[key]
        if not hasattr(self, "_fz"):
            self._fz = torch.zeros(16, device=self.dev)
        out = torch.zeros((8, m, m), device=self.dev)
        outt = torch.zeros((8, m, m), device=self.dev)
        n3 = nvec.tolist()
        z = self._fz
        TH0 = self.TH[0].contiguous() if thermal else z
        TH1 = self.TH[-1].contiguous() if thermal else z
        A0 = self.THabs[0] if (thermal and self.phys) else z
        A1 = self.THabs[-1] if (thermal and self.phys) else z
        comp = self.comp.contiguous() if thermal else z
        f = lambda name, d=0.0: float(getattr(self, name, d))
        for gp, dsp, li in passes:
          cu.launch(cu.fns["emit_box"], ((m + 31) // 32, (m + 3) // 4, 1), (32, 4, 1), [
            Ci, int(C.shape[1]), int(C.shape[2]), int(C.shape[3]), int(nch),
            gp[0].contiguous(), int(gp.shape[1]), int(m), float(dsp), *map(float, n3),
            self.R.contiguous(), float(self.g0), float(self.vmax), float(self._bref), float(self.e_ts), float(self.k), float(self.reacc),
            f("fsyn"), f("GINJ", 1.0), f("cool"), f("bG"), float(self.lec[0]), float(self.lec[1] - self.lec[0]),
            comp, int(comp.shape[-1]) if thermal else 1, TH0, TH1, A0, A1,
            float(self.kt0), f("T_ref", 1.0), float(self.lkt[0]) if thermal else 0.0, float(self.lkt[1]) if thermal else 1.0,
            f("nH"), f("Tk"), out, outt, int(li), len(lv), lptr, ln, lpar])
        del Li
        return (out, outt) if thermal else (out, None)

    def rate_state(self, C, Cf=None, half=0.5):
        """Sky (8, n, n) straight from a backbone state on the device: for rendering frames during the run."""
        return self._finish(self.emit(C, Cf, half), (None, None), 0.0)

    def rate(self, year):
        tc = self.times[0] + (year - self.year0) * self.yr_code
        k = float(np.interp(tc, self.times, np.arange(len(self.times))))
        k0 = int(np.floor(k))
        k1 = min(k0 + 1, len(self.times) - 1)
        f = k - k0
        return self._finish(self._image(k0), self._image(k1), f, first=lambda: self._image(0))

    def _finish(self, im0, im1, f, first=None):
        (a0, t0), (a1, t1) = im0, (im1 if im1[0] is not None else im0)
        if self._norm is None:  # brightness scale fixed by the first state
            s0, th0 = first() if first else im0
            if self.phys:  # one scale for both: their ratio is the physical one
                self._norm = (1 - self.psr_share) * self.rate_total / (float(s0.sum()) + (float(th0.sum()) if th0 is not None else 0.0))
                self._tnorm = self._norm
                self.ratio = float(th0.sum()) / max(float(s0.sum()), 1e-300) if th0 is not None else 0.0
            else:
                self._norm = (1 - self.psr_share - (self.th_share if th0 is not None else 0)) * self.rate_total / float(s0.sum())
                self._tnorm = self.th_share * self.rate_total / float(th0.sum()) if th0 is not None else 0.0
        img = ((1 - f) * a0 + f * a1) * self._norm
        if t0 is not None:
            img = img + ((1 - f) * t0 + f * t1) * self._tnorm
        m = img.shape[-1]
        full = torch.zeros((8, self.n, self.n), device=self.dev)
        o = (self.n - m) // 2
        full[:, o:o + m, o:o + m] = img
        c = self.n // 2
        full[:, c, c] += self.psr * self.psr_share * self.rate_total
        return full.flip(1).cpu().numpy()  # row 0 at the top of the sky


# Compact cube storage (decision 2026-12-09): computed in float32, stored in 8 bits per value with a per-field scale,
# then deflate. Log scale for p, rho; signed asinh for v and B; linear for s_w; 16 bits (log) for the cooling tracer
# tau, whose cut-off goes as (1 + k tau)^-2. Steps: 8-bit log over the field's own range (~4% for 5 decades).
_Q = {0: "log", 1: "asinh", 2: "asinh", 3: "asinh", 4: "asinh", 5: "asinh", 6: "asinh", 7: "lin", 8: "log16", 9: "log", 10: "lin"}


def save_q(path, C):
    """C: (10, n, n, n) float tensor on any device -> path (.npz)."""
    write_q(path, *quantise(C))


def write_q(path, out, meta):
    """Same .npz layout as np.savez_compressed (np.load reads it), but deflate level 1: 2.2x faster, 4% bigger.
    The old level-6 deflate ran at 47 MB/s on one core and was the "slow disk" (measured 2026-12-09: D: itself
    sustains ~390 MB/s writes and 460 MB/s reads)."""
    import io
    import zipfile
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, a in dict(meta=np.array(json.dumps(meta)), **out).items():
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asanyarray(a), allow_pickle=False)
            z.writestr(k + ".npy", b.getvalue())


def quantise(C):
    """GPU part of save_q (fast); write_q (deflate, slow) can then run on a background thread."""
    out, meta = {}, []
    for i in range(C.shape[0]):
        x = C[i].float()
        kind = _Q[i]
        s0 = 1.0
        if kind.startswith("log"):
            x = torch.log(x.clamp(min=1e-30))
        elif kind == "asinh":
            s0 = float(x.abs().max().clamp(min=1e-30)) * 1e-3
            x = torch.asinh(x / s0)
        lo, hi = float(x.min()), float(x.max())
        top = 65535 if kind == "log16" else 255
        q = ((x - lo) / max(hi - lo, 1e-30) * top).round()
        out[f"f{i}"] = q.to(torch.int32).cpu().numpy().astype(np.uint16 if top > 255 else np.uint8)
        meta.append((kind, lo, hi, s0, top))
    return out, meta


def load_q(path, dev="cuda"):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    fs = []
    for i, (kind, lo, hi, s0, top) in enumerate(meta):
        x = torch.from_numpy(z[f"f{i}"].astype(np.float32)).to(dev) / top * (hi - lo) + lo
        if kind.startswith("log"):
            x = torch.exp(x)
        elif kind == "asinh":
            x = torch.sinh(x) * s0
        fs.append(x)
    return torch.stack(fs)
