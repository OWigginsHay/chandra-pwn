"""Training crops for the in-between model.

Each exported field is unpacked once into uncompressed arrays that are memory-mapped, so training
reads only the crops it needs (the larger fields hold several GB of counts):

  data/ml/<set>/mm/counts.npy    uint16  [F, 8, N, N]
  data/ml/<set>/mm/exposure.npy  float32 [F, N, N]
  data/ml/<set>/mm/offaxis.npy   float16 [F, N, N]
  data/ml/<set>/mm/piled.npy     bool    [F, N, N]
  data/ml/<set>/mm/deep.npy      float32 [N, N]   photons over all epochs (where to look)

A sample is a triplet (i, k, j) and a crop. Endpoint separations are drawn evenly on a log scale,
so the many short gaps of a big monitoring set don't drown out the long ones. Crop centres are
drawn where the target epoch is covered, mostly where there are photons.
"""
from __future__ import annotations

import json

import numpy as np

from pipeline.ml.epochs import OUT, load
from pipeline.ml.score import COVER, PILEUP


def unpack(set_id: str) -> None:
    mm = OUT / set_id / "mm"
    if (mm / "done").exists():
        return
    mm.mkdir(exist_ok=True)
    meta, eps = load(set_id)
    F, n = len(eps), meta["size"]
    C = np.lib.format.open_memmap(mm / "counts.npy", mode="w+", dtype=np.uint16, shape=(F, 8, n, n))
    X = np.lib.format.open_memmap(mm / "exposure.npy", mode="w+", dtype=np.float32, shape=(F, n, n))
    O = np.lib.format.open_memmap(mm / "offaxis.npy", mode="w+", dtype=np.float16, shape=(F, n, n))
    P = np.lib.format.open_memmap(mm / "piled.npy", mode="w+", dtype=np.bool_, shape=(F, n, n))
    deep = np.zeros((n, n), np.float32)
    for f, (e, ep) in enumerate(zip(meta["epochs"], eps)):
        C[f] = ep["counts"]
        cov = ep["exposure"] > COVER * e["livetime"]
        X[f] = ep["exposure"] * cov  # uncovered pixels: exposure 0, which is also the mask
        O[f] = ep["offaxis"]
        P[f] = ep["per_frame"].astype(np.float32) > PILEUP
        deep += ep["counts"].sum(0)
    for a in (C, X, O, P):
        a.flush()
    np.save(mm / "deep.npy", deep)
    (mm / "done").write_text("ok")


def block_maps(set_id: str, C, X, blk: int):
    """Counts summed over bands and blk x blk blocks, and block-mean exposure, per epoch. Cached."""
    mm = OUT / set_id / "mm"
    p = mm / f"blocks{blk}.npz"
    if p.exists():
        z = np.load(p)
        return z["c"], z["x"]
    F, n = C.shape[0], C.shape[-1]
    m = n // blk
    c = np.zeros((F, m, m), np.float64)
    x = np.zeros((F, m, m), np.float64)
    for f in range(F):
        c[f] = np.asarray(C[f, :, :m * blk, :m * blk]).sum(0).reshape(m, blk, m, blk).sum((1, 3))
        x[f] = np.asarray(X[f, :m * blk, :m * blk]).reshape(m, blk, m, blk).mean((1, 3))
    np.savez(p, c=c, x=x)
    return c, x


class FieldData:
    def __init__(self, set_id: str):
        unpack(set_id)
        mm = OUT / set_id / "mm"
        self.set_id = set_id
        self.meta = json.loads((OUT / set_id / "index.json").read_text())
        self.C = np.load(mm / "counts.npy", mmap_mode="r")
        self.X = np.load(mm / "exposure.npy", mmap_mode="r")
        self.O = np.load(mm / "offaxis.npy", mmap_mode="r")
        self.P = np.load(mm / "piled.npy", mmap_mode="r")
        self.deep = np.load(mm / "deep.npy")
        self.F, self.n = self.C.shape[0], self.C.shape[-1]
        self.years = np.array([e["year"] for e in self.meta["epochs"]])
        self.live = np.array([e["livetime"] for e in self.meta["epochs"]])
        # Readout frame time per epoch (livetime-weighted over its observations), seconds. Bright
        # sources look different in short and long frames (photons arriving together), so v4 takes it as input.
        self.frametime = np.array([
            sum(o.get("frametime", 3.2) * o["livetime"] for o in e["observations"]) /
            max(sum(o["livetime"] for o in e["observations"]), 1e-9) for e in self.meta["epochs"]])
        # Endpoint pairs (i, j) with at least one epoch between, grouped by log separation.
        pairs = [(i, j) for i in range(self.F) for j in range(i + 2, self.F)]
        self.pairs = np.array(pairs) if pairs else np.zeros((0, 2), int)
        if len(pairs):
            yrs = self.years[self.pairs[:, 1]] - self.years[self.pairs[:, 0]]
            span = np.log10(yrs + 1e-3)
            edges = np.linspace(span.min(), span.max() + 1e-9, 9)
            b = np.digitize(span, edges)
            self.bins = [np.flatnonzero(b == v) for v in np.unique(b)]
        else:
            yrs = np.zeros(0)
            self.bins = []
        # The same bins split at 1 year, for sampling that favours long gaps (triplet(rng, long_frac)).
        self.long_bins = [x[yrs[x] > 1] for x in self.bins if (yrs[x] > 1).any()]
        self.short_bins = [x[yrs[x] <= 1] for x in self.bins if (yrs[x] <= 1).any()]
        # Coarse per-epoch maps (all bands, 8x8 px blocks) for finding where two epochs differ.
        self.blk = 8
        self.bc, self.bx = block_maps(set_id, self.C, self.X, self.blk)
        # Where to put crops: photons (square root, so the brightest knot doesn't take every crop) plus a uniform part.
        w = np.sqrt(self.deep)
        self.pick = (0.7 * w / max(w.sum(), 1e-9) + 0.3 / w.size).ravel()
        self.pick /= self.pick.sum()

    def triplet(self, rng, long_frac=None):
        """Endpoints i < k < j. Default: even over log-gap bins. With long_frac, that share of draws
        comes from gaps over 1 year (still even over their bins), the rest from shorter gaps."""
        bins = self.bins
        if long_frac is not None and self.long_bins and self.short_bins:
            bins = self.long_bins if rng.random() < long_frac else self.short_bins
        b = bins[rng.integers(len(bins))]
        i, j = self.pairs[b[rng.integers(len(b))]]
        k = int(rng.integers(i + 1, j))
        return int(i), k, int(j)

    def change_pick(self, i, j):
        """Crop-centre weights over 8x8 blocks: how far epochs i and j differ beyond photon noise.

        Epoch j is rescaled so the two have the same total rate where both are covered, which removes
        field-wide changes such as the detector's fading soft response. Weight = max(z^2 - 1, 0),
        z = rate difference / its Poisson error. None if nothing differs."""
        ci, xi, cj, xj = self.bc[i], self.bx[i], self.bc[j], self.bx[j]
        both = (xi > 0) & (xj > 0)
        if not both.any():
            return None
        ri = np.where(both, ci / np.maximum(xi, 1e-9), 0)
        rj = np.where(both, cj / np.maximum(xj, 1e-9), 0)
        g = ri.sum() / max(rj.sum(), 1e-12)
        var = ri / np.maximum(xi, 1e-9) + g * g * rj / np.maximum(xj, 1e-9) + 1e-30
        z2 = np.where(both, (ri - g * rj) ** 2 / var, 0)
        w = np.clip(z2 - 1, 0, 100).ravel()
        s = w.sum()
        return w / s if s > 0 else None

    def crop(self, i, k, j, cy, cx, size):
        """Arrays for one crop (size x size), zero-padded where it runs off the field."""
        n, h = self.n, size // 2
        y0, x0 = cy - h, cx - h
        ys, xs = slice(max(0, y0), min(n, y0 + size)), slice(max(0, x0), min(n, x0 + size))
        py, px = ys.start - y0, xs.start - x0
        hy, hx = ys.stop - ys.start, xs.stop - xs.start
        out = {}
        for name, e in (("i", i), ("k", k), ("j", j)):
            c = np.zeros((8, size, size), np.float32)
            c[:, py:py + hy, px:px + hx] = self.C[e, :, ys, xs]
            x = np.zeros((size, size), np.float32)
            x[py:py + hy, px:px + hx] = self.X[e, ys, xs]
            o = np.zeros((size, size), np.float32)
            o[py:py + hy, px:px + hx] = self.O[e, ys, xs]
            p = np.ones((size, size), np.bool_)
            p[py:py + hy, px:px + hx] = self.P[e, ys, xs]
            out[name] = (c, x, o, p)
        return out

    def sample(self, rng, size):
        i, k, j = self.triplet(rng)
        for _ in range(20):
            q = int(rng.choice(self.pick.size, p=self.pick))
            cy, cx = divmod(q, self.n)
            if self.X[k, cy, cx] > 0:
                break
        d = self.crop(i, k, j, cy, cx, size)
        t = (self.years[k] - self.years[i]) / (self.years[j] - self.years[i])
        span = self.years[j] - self.years[i]
        return d, float(t), float(span)


def augment(d: dict, rng) -> dict:
    """One of the 8 rotations and flips, the same for all three epochs."""
    r, f = int(rng.integers(4)), bool(rng.integers(2))
    out = {}
    for name, arrs in d.items():
        new = []
        for a in arrs:
            a = np.rot90(a, r, axes=(-2, -1))
            if f:
                a = a[..., ::-1]
            new.append(np.ascontiguousarray(a))
        out[name] = tuple(new)
    return out
