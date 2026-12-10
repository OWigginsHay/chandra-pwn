"""Nested fine grid for the backbone (GOALS.md section 10): a second solver at higher resolution around the pulsar.

One-way nesting: the coarse grid covers the whole box [-1, 1]^3; the fine grid covers [-half, half]^3 with the same
cell count, so half = 0.5 gives 2x finer cells (about 34 cells per termination-shock radius at 224^3). Each coarse
step, the fine grid sub-cycles with its own time step to the same time. Its outer 3 cells are set from the coarse
state, interpolated in space (trilinear) and in time (linear between the coarse states before and after the step).
The fine solution is not fed back to the coarse grid (approximation: one-way; two-way is a later step).
The fine grid has its own wind sphere, the same physical size as the coarse one.
"""
from __future__ import annotations

import torch
import torch.nn.functional as Fn

from pipeline.sim.hybrid import backbone as bb
from pipeline.sim.hybrid.mhd import prim2cons
from pipeline.sim.hybrid.mhd_cuda import MHDFast

SHELL = 3  # boundary depth in fine cells
NEST_CFL = 0.3  # CFL number of nested levels (0.4 blows up within 0.1 code units: measured 2026-12-09)

# Boundary shell update in one kernel (2026-12-09): time-linear values of the shell cells written straight into
# U (and the primitives W, relativistic). PyTorch's lerp + index_put took ~3 ms per array per sub-step at 352^3.
_SHELL_SRC = r"""
extern "C" __global__ void shell_set(float* U, float* W, const float* a0, const float* a1, const float* u0,
                                     const float* u1, const int* idx, int ns, int nv, int nu, int S, float w) {
    // nv rows of a0/a1 (W, or U when W is null); nu rows of u0/u1 into U (packed storage: nu < nv)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ns) return;
    const long c = idx[i];
    for (int v = 0; v < nv; v++) {
        const long q = (long)v * ns + i, g = (long)v * S + c;
        const float x = a0[q] + w * (a1[q] - a0[q]);
        if (W) W[g] = x; else U[g] = x;
    }
    if (W) for (int v = 0; v < nu; v++) {
        const long q = (long)v * ns + i;
        U[(long)v * S + c] = u0[q] + w * (u1[q] - u0[q]);
    }
}
"""
_SHELL_CU = None


def _shell_set(U, W, a0, a1, u0, u1, idx, w):
    global _SHELL_CU
    if _SHELL_CU is None:
        from pipeline.sim.hydro_cuda import _Cuda
        _SHELL_CU = _Cuda()
        _SHELL_CU.fns = _SHELL_CU.compile(_SHELL_SRC, ["shell_set"])
    ns, nu = idx.numel(), U.shape[0]
    nv = W.shape[0] if W is not None else nu
    S = U[0].numel()
    _SHELL_CU.launch(_SHELL_CU.fns["shell_set"], ((ns + 255) // 256, 1, 1), (256, 1, 1),
                     [U, W, a0.contiguous(), a1.contiguous(), u0, u1, idx, ns, nv, nu, S, float(w)])


class Nest:
    def __init__(self, coarse, info, flow: dict, half=0.5, n=None, r_inj=None, two_way=False, **fast_kw):
        """coarse: the parent solver (MHDFast) or a parent Nest (multi-level: each level is half the size of its
        parent and gets its boundary from it). half is measured in the whole-box coordinates. r_inj: wind sphere
        radius on this level (default: the parent's; smaller gives the free wind more room before the shock)."""
        self.parent = coarse
        self.two_way = two_way
        if isinstance(coarse, Nest):
            self.c, self.c_half = coarse.f, coarse.half
        else:
            self.c, self.c_half = coarse, float(info.get("half", 1.0))  # top grid [-H, H]^3 (wide.py: H > 1)
        coarse = self.c
        self.half = half
        n = n or coarse.nx
        self.n = n
        dev = coarse.U.device
        kw = dict(flow)
        self.r_inj = r_inj or info["r_inj"]
        kw["r_inj_cells"] = self.r_inj / (2 * half / n)
        # Build-time memory (2026-12-09): a peak over the 24 GB card makes the Windows driver move arrays to system
        # RAM for good (sysmem fallback), and the levels then run 10-200x slower. The level's own initial state is
        # never used (it is sampled from the parent), and the wind template is needed only in a cube around the
        # pulsar: so setup runs on that cube alone, same cell size and centre (identical values, checked).
        from pipeline.sim.hybrid.mhd_cuda import wind_cube
        dx = 2 * half / n
        lo, hi = wind_cube(n, self.r_inj, dx, -half, fast_kw.get("wsm", 0.0))
        m = hi - lo
        kw["r_inj_cells"] = self.r_inj / dx
        _, Ww, wind, fi = bb.setup(n=m, half=m * dx / 2, diss=info.get("diss", 0), breg=info.get("breg", 0),
                                   rel=info.get("rel") or 0, gamma_w=info.get("gamma_w") or 5.0,
                                   **{k: v for k, v in kw.items() if k not in ("diss", "breg", "rel", "gamma_w")})
        fi = dict(fi, n=n, half=half, dx=dx)
        self.info = fi
        torch.cuda.empty_cache()
        # Fine cell centres in coarse grid_sample coordinates ([-1, 1] = coarse box, x fastest).
        c = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) * (2 * half / n) - half
        c = c / self.c_half  # in the parent's grid_sample coordinates
        self.c1 = c
        self.rel = int(info.get("rel") or 0)
        g = fi["gam"]
        if self.rel:  # sample the primitives (the relativistic inversion lives in the kernel)
            W0 = self._sample(coarse.W(), c, c, c).contiguous()
            from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons as p2c
        else:
            W0 = bb_cons2prim(self._sample(coarse.U, c, c, c), coarse)
            p2c = prim2cons
        self.f = MHDFast(W0, fi["dx"], gam=g, cfl=NEST_CFL, rho_floor=coarse.rho_floor, p_floor=coarse.p_floor,
                         wind=(p2c(Ww, g), fi["r_inj"], -half, lo, hi - lo), cool_idx=coarse.cool_idx,
                         diss=info.get("diss", 0), rel=self.rel, own_w0=True, **fast_kw)
        del W0, Ww
        self.f.t, self.f.steps = coarse.t, 0
        if two_way and coarse.march and not isinstance(self.parent, Nest):
            # Parent cells this level overwrites after every parent step are not computed there. The boundary shell
            # of this level samples parent cells q+1, q+2; exact values there need stage-2 stencils to q+4 and
            # stage-1 values to q+4 (which read the restricted q+6): so skip from q+5. Measured: bit-identical.
            # Top grid only (2026-12-10): a nested parent takes 2^k sub-steps per restriction, and its frozen
            # covered cells then fed wrong values ~2 cells further in per sub-step, past the margin (7-level Crab:
            # every level differed after one top step, skip on vs off). Costs ~2% there.
            h = n // 2
            q = (coarse.nx - h) // 2
            coarse.skip = (q + 5, q + h - 5)
        self.info["r_inj"] = self.r_inj
        s = SHELL
        # The 6 boundary slabs (z-, z+, y-, y+, x-, x+) as index slices and their coordinates.
        full, mid = slice(None), slice(s, n - s)
        self.slabs = []
        for (zs, ys, xs) in ((slice(0, s), full, full), (slice(n - s, n), full, full),
                             (mid, slice(0, s), full), (mid, slice(n - s, n), full),
                             (mid, mid, slice(0, s)), (mid, mid, slice(n - s, n))):
            self.slabs.append(((zs, ys, xs), (c[zs], c[ys], c[xs])))

    @staticmethod
    def _sample(U, z, y, x):
        """Trilinear sample of a coarse (nv, n, n, n) array at the outer product of coordinates z, y, x."""
        Z, Y, X = torch.meshgrid(z, y, x, indexing="ij")
        grid = torch.stack([X, Y, Z], -1)[None]
        return Fn.grid_sample(U[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]

    def _shell(self, U):
        """The boundary shell sampled from the parent array U: (nv, cells), in the order of self.sidx.
        One grid_sample over precomputed coordinates (2026-12-09; was 6 samples with a meshgrid each)."""
        if not hasattr(self, "_sgrid"):
            pts, idx = [], []
            n = self.n
            flat = torch.arange(n ** 3, device=U.device).view(n, n, n)
            for sl, (z, y, x) in self.slabs:
                Z, Y, X = torch.meshgrid(z, y, x, indexing="ij")
                pts.append(torch.stack([X, Y, Z], -1).reshape(-1, 3))
                idx.append(flat[sl].reshape(-1))
            self._sgrid = torch.cat(pts)[None, :, None, None, :]  # (1, cells, 1, 1, 3)
            self.sidx = torch.cat(idx)
            self.sidx32 = self.sidx.int()
        return Fn.grid_sample(U[None], self._sgrid, mode="bilinear", padding_mode="border",
                              align_corners=False)[0, :, :, 0, 0]

    def step(self, dt_max=None, _defer=None):
        """One coarse step, then fine sub-steps to the same time with time-interpolated boundaries.
        Two-way restrictions run finest first once every level has stepped (2026-12-10): coarse-first order put a
        level's interior into its parent before the next finer level had been restricted into it, so the parent got
        a stale (or, without skipping, an unrestricted) copy there, and skip on/off disagreed."""
        c, f = self.c, self.f
        t0 = c.t
        src = c.W if self.rel else (lambda: c.U)  # relativistic: interpolate primitives, set both U and W
        b0 = self._shell(src())
        top = _defer is None
        defer = [] if top else _defer
        if isinstance(self.parent, Nest):
            self.parent.step(dt_max=dt_max, _defer=defer)
        else:
            self.parent.step(dt_max=dt_max)
        b1 = self._shell(src())
        t1 = c.t
        if self.rel:  # conserved form of both ends once per parent step (was per sub-step: 1/3 of the cost)
            from pipeline.sim.hybrid.mhd_cuda import rel_prim2cons
            u0 = rel_prim2cons(b0[:, :, None, None], f.gam)[f.keep, :, 0, 0].contiguous()
            u1 = rel_prim2cons(b1[:, :, None, None], f.gam)[f.keep, :, 0, 0].contiguous()
        # Equal sub-steps: the fine level's signal speed is a hair above the parent's, so plain CFL stepping took
        # 3 + 5 sub-steps instead of 2 + 4 (a tiny extra step each time, ~30% of the cost). Allow 3% over the CFL
        # number (0.309 for 0.3) before adding a sub-step.
        import math
        nsub = max(1, math.ceil((t1 - f.t) / (f.cfl * f.dx / f.smax_host) / 1.03 - 1e-9))
        dts = (t1 - f.t) / nsub
        while f.t < t1 - 1e-12:
            f.step(dt_max=min(dts * 1.0000001, t1 - f.t), dt_force=True)
            w = (f.t - t0) / max(t1 - t0, 1e-30)
            if self.rel:  # time-linear in both W and U (approximation inside the 3-cell shell)
                _shell_set(f.U, f.Wb, b0, b1, u0, u1, self.sidx32, w)
            else:
                _shell_set(f.U, None, b0, b1, None, None, self.sidx32, w)
            f._w_stale = not self.rel
        if self.two_way:
            defer.append(self)
        if top:
            for lv in reversed(defer):  # finest first
                lv._restrict()

    def _restrict(self):
        """Two-way nesting: replace the parent cells covered by this level (minus a 2-cell margin next to the
        boundary shell) by the 2x2x2 average of the fine cells. Conserved variables are averaged (mass, momentum,
        energy, field, tracers kept); relativistic primitives are averaged too, as the parent's next start guess."""
        c, f = self.c, self.f
        # Any level whose cells are exactly half the parent's and whose box is centred on parent cell edges
        # (2026-12-09: was "half the box, same cell count" only; a 336^3 level at half 0.1875 inside 224^3 at 0.25).
        nf, nc = f.nx, c.nx
        if abs(c.dx / f.dx - 2) > 1e-4 or nf % 2 or (nc - nf // 2) % 2:
            raise ValueError("two-way nesting needs cells half the parent's and an even, centred fine box")
        h = nf // 2  # parent cells covered by the fine box
        q = (nc - h) // 2  # first parent cell covered by the fine box
        m = 2  # margin in parent cells (the fine boundary shell is 3 fine = 1.5 parent cells)
        sl = (slice(None),) + (slice(q + m, q + h - m),) * 3
        Uc = torch.nn.functional.avg_pool3d(f.U[None], 2)[0][(slice(None),) + (slice(m, h - m),) * 3]
        c.U[sl] = Uc
        if self.rel:
            Wc = torch.nn.functional.avg_pool3d(f.W()[None], 2)[0][(slice(None),) + (slice(m, h - m),) * 3]
            c.Wb[sl] = Wc
        else:
            c._w_stale = True

    def advance(self, t_end):
        while self.c.t < t_end - 1e-12:
            self.step()

    def levels(self):
        """[(fine state solver, half), ...] from this level up to the first nest, finest first."""
        out, lv = [], self
        while isinstance(lv, Nest):
            out.append((lv.f, lv.half))
            lv = lv.parent
        return out


def bb_cons2prim(U, sim):
    from pipeline.sim.hybrid.mhd import cons2prim
    return cons2prim(U, sim.gam, sim.rho_floor, sim.p_floor).contiguous()
