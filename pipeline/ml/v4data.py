"""Training samples for v4: one target epoch and up to 4 + 4 context epochs around it.

A sample is a target epoch k (time T) and a crop. Context is the nearest epochs before and after T
that cover at least 20% of the crop, after optionally removing epochs closer than a random gap to T
(so the model also learns long interpolation and extrapolation). Every epoch carries its own
conditions: exposure, off-axis distance, readout frame time and per-band sensitivity ("gain").

Gain: Chandra's soft response fades over the mission (contamination on the ACIS filter). Per field
and band, each epoch's gain is the median, over 16 px blocks with enough photons, of its rate divided
by the deepest epoch's rate. The median ignores a few variable sources. For the target the gain is
interpolated in time from the other epochs, because at inference there is no target epoch to measure.

Registration: epochs with an observation whose alignment failed (shifted by pointing only, about
1 px error, which equals years of real motion in some remnants) are left out of training and evaluation.

Motion augmentation: with probability p, a random smooth velocity field moves every epoch's photons
by round(v * (t_e - T)) pixels (integer gather, so counts stay integer). This gives the motion head
examples with known motion on top of the sky's own.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import zoom

from pipeline.ml.data import FieldData
from pipeline.ml.epochs import OUT, SETS

NCTX = 4  # per side
COVER_FRAC = 0.2
DEFAULT_FRAMETIME = 3.2
AUG_VMAX = 3.0  # px / yr


def aligned_epochs(set_id: str, meta: dict) -> np.ndarray:
    """True for epochs whose every observation was registered (box fit or a reliable image shift)."""
    p = SETS / set_id / "frames.json"
    if not p.exists():
        return np.ones(len(meta["epochs"]), bool)
    fr = json.loads(p.read_text())["frames"]
    rp = SETS / set_id / "regions.json"
    fits = (json.loads(rp.read_text()).get("box_align") or {}).get("fits", []) if rp.exists() else []
    boxok = {x["obsid"]: bool(ft.get("m")) for x, ft in zip(fr, fits)} if len(fits) == len(fr) else {}
    rel = {x["obsid"]: x.get("align_reliable", True) is not False and bool(x.get("align_shift_px")) for x in fr}
    return np.array([all(boxok.get(o["obsid"]) or rel.get(o["obsid"], False) for o in e["observations"])
                     for e in meta["epochs"]])


def band_gains(f: FieldData, blk: int = 16) -> np.ndarray:
    """[F, 8] sensitivity of each epoch relative to the deepest epoch, per band. Cached."""
    p = OUT / f.set_id / "mm" / "gain16.npy"
    if p.exists():
        return np.load(p)
    F, n = f.F, f.n
    m = n // blk
    c = np.zeros((F, 8, m, m))
    x = np.zeros((F, m, m))
    for e in range(F):
        c[e] = np.asarray(f.C[e, :, :m * blk, :m * blk], np.float64).reshape(8, m, blk, m, blk).sum((2, 4))
        x[e] = np.asarray(f.X[e, :m * blk, :m * blk], np.float64).reshape(m, blk, m, blk).mean((1, 3))
    ref = int(np.argmax(f.live))
    g = np.ones((F, 8))
    for e in range(F):
        both = (x[e] > 0.5 * x[e].max()) & (x[ref] > 0.5 * x[ref].max())
        for b in range(8):
            ok = both & (c[e, b] >= 10) & (c[ref, b] >= 10)
            if ok.sum() >= 5:
                r = (c[e, b][ok] / x[e][ok]) / (c[ref, b][ok] / x[ref][ok])
                g[e, b] = float(np.median(r))
    g = np.clip(g, 0.1, 10.0)
    np.save(p, g)
    return g


def smooth_field(rng, size: int, grid: int = 4) -> np.ndarray:
    """[2, size, size] smooth random vector field with max |v| = 1."""
    v = rng.normal(size=(2, grid, grid))
    v = np.stack([zoom(a, size / grid, order=3) for a in v])[:, :size, :size]
    return v / max(np.abs(v).max(), 1e-9)


class V4Field:
    def __init__(self, set_id: str):
        self.f = f = FieldData(set_id)
        self.set_id = set_id
        self.ok = aligned_epochs(set_id, f.meta)
        self.gain = band_gains(f)
        ft = f.frametime.copy()
        ft[~(ft > 0)] = DEFAULT_FRAMETIME  # some sets record 0 for the default 3.2 s frame
        self.frametime = ft
        self.idx = np.flatnonzero(self.ok)  # usable epochs
        self.years = f.years

    def target_gain(self, k: int, ctx) -> np.ndarray:
        """Gain at epoch k's time, interpolated in log from the context epochs (not measured on k)."""
        ctx = np.asarray(ctx)
        if not len(ctx):
            return np.ones(8)
        lg = np.log(self.gain[ctx])
        yrs = self.years[ctx]
        o = np.argsort(yrs)
        return np.exp(np.array([np.interp(self.years[k], yrs[o], lg[o, b]) for b in range(8)]))

    def window(self, a, cy, cx, size, e, fill=0):
        n, h = self.f.n, size // 2
        y0, x0 = cy - h, cx - h
        ys, xs = slice(max(0, y0), min(n, y0 + size)), slice(max(0, x0), min(n, x0 + size))
        py, px = ys.start - y0, xs.start - x0
        hy, hx = ys.stop - ys.start, xs.stop - xs.start
        shape = a.shape[1:-2] + (size, size)
        out = np.full(shape, fill, a.dtype)
        out[..., py:py + hy, px:px + hx] = a[e, ..., ys, xs]
        return out

    def coverage(self, e, cy, cx, size):
        n, h = self.f.n, size // 2
        y0, x0 = max(0, cy - h), max(0, cx - h)
        x = self.f.X[e, y0:min(n, cy - h + size), x0:min(n, cx - h + size)]
        return float((x > 0).sum()) / (size * size)

    def context(self, k, cy, cx, size, rng, gap_before=0.0, gap_after=0.0):
        T = self.years[k]
        before = [e for e in self.idx[::-1] if e < k and T - self.years[e] >= gap_before]
        after = [e for e in self.idx if e > k and self.years[e] - T >= gap_after]
        pick = []
        for side in (before, after):
            got = 0
            for e in side:
                if got >= NCTX:
                    break
                if self.coverage(e, cy, cx, size) >= COVER_FRAC:
                    pick.append(int(e))
                    got += 1
        return sorted(pick, key=lambda e: self.years[e])

    def epoch_arrays(self, e, cy, cx, size):
        f = self.f
        c = self.window(f.C, cy, cx, size, e).astype(np.float32)
        x = self.window(f.X, cy, cx, size, e).astype(np.float32)
        o = self.window(f.O, cy, cx, size, e).astype(np.float32)
        p = self.window(f.P, cy, cx, size, e)
        return c, x, o, p


def gather(a: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """a[..., y + dy, x + dx] with integer offsets, clamped at the crop edge."""
    S = a.shape[-1]
    yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    return a[..., np.clip(yy + dy, 0, S - 1), np.clip(xx + dx, 0, S - 1)]


def make_sample(fld: V4Field, k: int, cy: int, cx: int, size: int, rng, train: bool,
                motion_aug: float = 0.5, aug_px: float = 6.0):
    """One sample as a dict of numpy arrays, or None if there is no context."""
    T = fld.years[k]
    gb = ga = 0.0
    if train and rng.random() < 0.6:
        # Random minimum gap on each side, log-uniform 0.03 to 10 years.
        gb = 10 ** rng.uniform(-1.5, 1.0) if rng.random() < 0.7 else 0.0
        ga = 10 ** rng.uniform(-1.5, 1.0) if rng.random() < 0.7 else 0.0
    ctx = fld.context(k, cy, cx, size, rng, gb, ga)
    if not ctx:
        ctx = fld.context(k, cy, cx, size, rng)
    if not ctx:
        return None
    N = 2 * NCTX
    S = size
    s = {
        "c": np.zeros((N, 8, S, S), np.float32), "x": np.zeros((N, S, S), np.float32),
        "o": np.zeros((N, S, S), np.float32), "p": np.zeros((N, S, S), bool),
        "live": np.ones(N, np.float32), "ft": np.full(N, DEFAULT_FRAMETIME, np.float32),
        "g": np.ones((N, 8), np.float32), "dt": np.zeros(N, np.float32), "valid": np.zeros(N, bool),
    }
    for n, e in enumerate(ctx):
        c, x, o, p = fld.epoch_arrays(e, cy, cx, S)
        s["c"][n], s["x"][n], s["o"][n], s["p"][n] = c, x, o, p
        s["live"][n], s["ft"][n] = fld.f.live[e], fld.frametime[e]
        s["g"][n], s["dt"][n], s["valid"][n] = fld.gain[e], fld.years[e] - T, True
    c, x, o, p = fld.epoch_arrays(k, cy, cx, S)
    s.update(ct=c, xt=x, ot=o, pt=p, livet=np.float32(fld.f.live[k]), ftt=np.float32(fld.frametime[k]),
             gt=fld.target_gain(k, ctx).astype(np.float32))
    if train:
        # Context dropout: each epoch p 0.15, keeping at least one; occasionally only one kept.
        nv = len(ctx)
        drop = rng.random(nv) < 0.15
        if rng.random() < 0.05:
            drop = np.ones(nv, bool)
        if drop.all():
            drop[rng.integers(nv)] = False
        for n in np.flatnonzero(drop):
            s["valid"][n] = False
            s["c"][n] = 0
            s["x"][n] = 0
        # Patch blanking: a random rectangle removed from one context epoch's coverage.
        if rng.random() < 0.3:
            n = int(rng.choice(np.flatnonzero(s["valid"])))
            h, w = rng.integers(S // 8, S // 2, size=2)
            y0, x0 = rng.integers(0, S - h), rng.integers(0, S - w)
            s["x"][n, y0:y0 + h, x0:x0 + w] = 0
            s["c"][n, :, y0:y0 + h, x0:x0 + w] = 0
        # Motion augmentation: displacement v * (t_e - T) applied to every epoch (target has dt = 0).
        if rng.random() < motion_aug:
            span = max(np.abs(s["dt"][s["valid"]]).max(), 0.1)
            # aug_px over the context span, but at most AUG_VMAX px/yr (short spans gave 60 px/yr in run 1).
            v = smooth_field(rng, S) * rng.uniform(0, min(aug_px / span, AUG_VMAX))  # px / yr
            for n in np.flatnonzero(s["valid"]):
                dy = np.round(v[0] * s["dt"][n]).astype(int)
                dx = np.round(v[1] * s["dt"][n]).astype(int)
                if dy.any() or dx.any():
                    for key in ("c", "x", "o", "p"):
                        s[key][n] = gather(s[key][n], dy, dx)
        # Dihedral transform, the same for every epoch.
        r, fl = int(rng.integers(4)), bool(rng.integers(2))
        for key in ("c", "x", "o", "p", "ct", "xt", "ot", "pt"):
            a = np.rot90(s[key], r, axes=(-2, -1))
            if fl:
                a = a[..., ::-1]
            s[key] = np.ascontiguousarray(a)
    return s


def pick_centre(fld: V4Field, k: int, rng):
    f = fld.f
    for _ in range(30):
        q = int(rng.choice(f.pick.size, p=f.pick))
        cy, cx = divmod(q, f.n)
        if f.X[k, cy, cx] > 0:
            return cy, cx
    return None


def draw(fld: V4Field, rng, size: int, train: bool = True, **kw):
    for _ in range(10):
        k = int(rng.choice(fld.idx))
        c = pick_centre(fld, k, rng)
        if c is None:
            continue
        s = make_sample(fld, k, c[0], c[1], size, rng, train, **kw)
        if s is not None:
            return s
    return None
