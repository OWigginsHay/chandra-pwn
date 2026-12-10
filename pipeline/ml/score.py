"""Triplets, simple baselines, and photon-level scoring for in-between epoch prediction.

A triplet is (i, k, j) with i < k < j: epochs i and j are the endpoints (t = 0 and 1), k is the
target at t = (year_k - year_i) / (year_j - year_i). A method predicts the sky rate at k
(photons / s / pixel, per band), from the endpoints only. The prediction is scored on k's real
photons with the Poisson likelihood, after multiplying by k's own exposure.

Coverage is natural masking. Each epoch covers its own footprint (chips, roll angle, small windows,
gaps), so per pixel:
  target   k must be covered, otherwise the pixel is not scored;
  both     both endpoints covered: interpolation;
  one      only one endpoint covered: the method must extrapolate from one side;
  none     no endpoint covered: nothing to go on (scored only for the deep reference).
Pixels where any of the three epochs is piled up are not scored.

Baselines:
  nearest   the endpoint nearer in time
  static    both endpoints' photons over both exposures (nothing changes)
  linear    (1 - t) r_i + t r_j
  loglinear r_i^(1 - t) r_j^t (constant fractional brightening)
  deep      every epoch except k (not endpoints-only: shows what lots of photons buy if nothing changes)

Scores: gain over 'static' in bits per target photon (positive is better), and the excess scatter:
how far the photons are from the best baseline's prediction beyond photon noise, in 4x4 pixel blocks
(0 = as good as any prediction can be, given the noise).

Usage:  python -m pipeline.ml.score <set id> [--max-triplets 400]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import gammaln

from pipeline.ml.epochs import OUT, load

PILEUP = 0.05  # photons per frame in a 3x3 patch above which counts are distorted
COVER = 0.3  # a pixel is covered if it was on a working detector this fraction of the live time
METHODS = ["nearest", "static", "linear", "loglinear", "deep"]
SIGMAS = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]  # smoothing tried for each method, pixels (chosen on half the triplets)
GAP_BINS = [(0, 0.1), (0.1, 1), (1, 5), (5, 100)]  # endpoint separation, years


def triplets(years: list[float], max_n: int, rng) -> list[tuple[int, int, int]]:
    """All (i, k, j), or a sample spread evenly over log endpoint separation."""
    F = len(years)
    allt = [(i, k, j) for i in range(F) for j in range(i + 2, F) for k in range(i + 1, j)]
    if len(allt) <= max_n:
        return allt
    span = np.log10(np.array([years[j] - years[i] for i, _, j in allt]) + 1e-3)
    bins = np.digitize(span, np.linspace(span.min(), span.max() + 1e-9, 9))
    out = []
    groups = [np.flatnonzero(bins == b) for b in np.unique(bins)]
    per = max(1, max_n // len(groups))
    for gidx in groups:
        out += [allt[x] for x in rng.choice(gidx, size=min(per, len(gidx)), replace=False)]
    return sorted(out)


class Field:
    """Epochs of one set, with cached smoothed counts and exposure."""

    def __init__(self, set_id: str):
        self.meta, self.eps = load(set_id)
        self.years = [e["year"] for e in self.meta["epochs"]]
        self.F, self.n = len(self.eps), self.meta["size"]
        self.nb = self.eps[0]["counts"].shape[0]
        self._sm: dict = {}
        self.cover = [ep["exposure"] > COVER * e["livetime"] for ep, e in zip(self.eps, self.meta["epochs"])]
        self.piled = [ep["per_frame"].astype(np.float32) > PILEUP for ep in self.eps]
        # Deep sums for the leave-one-out reference.
        self._deep: dict = {}

    def smooth(self, e: int, sigma: float):
        key = (e, sigma)
        if key not in self._sm:
            c = self.eps[e]["counts"].astype(np.float32)
            x = self.eps[e]["exposure"] * self.cover[e]
            if sigma > 0:
                c = np.stack([gaussian_filter(b, sigma) for b in c])
                x = gaussian_filter(x, sigma)
            self._sm[key] = (c, x)
            if len(self._sm) > 40:
                self._sm.pop(next(iter(self._sm)))
        return self._sm[key]

    def deep(self, sigma: float):
        if sigma not in self._deep:
            C = np.zeros((self.nb, self.n, self.n), np.float64)
            X = np.zeros((self.n, self.n), np.float64)
            for e in range(self.F):
                c, x = self.smooth(e, sigma)
                C += c
                X += x
            self._deep[sigma] = (C, X)
        return self._deep[sigma]


def rate(c, x, floor, xmin):
    """Rate per band with a floor, where the (smoothed) exposure is at least xmin seconds; NaN elsewhere.
    Near a footprint's edge smoothing leaves a sliver of exposure, and dividing by it gives nonsense."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(x >= xmin, c / np.maximum(x, 1e-9), np.nan)
    return r + floor[:, None, None]


def predict(fd: Field, i: int, k: int, j: int, method: str, sigma: float) -> np.ndarray:
    t = (fd.years[k] - fd.years[i]) / (fd.years[j] - fd.years[i])
    ci, xi = fd.smooth(i, sigma)
    cj, xj = fd.smooth(j, sigma)
    # Floor: 5% of each band's mean rate over both endpoints, so no pixel is predicted as exactly zero.
    tot_x = (xi.sum() + xj.sum()) / (fd.n * fd.n)
    floor = 0.05 * (ci.sum((1, 2)) + cj.sum((1, 2))) / max(tot_x * fd.n * fd.n, 1e-9)
    li, lj = fd.meta["epochs"][i]["livetime"], fd.meta["epochs"][j]["livetime"]
    if method == "deep":
        C, X = fd.deep(sigma)
        ck, xk = fd.smooth(k, sigma)
        return rate(C - ck, X - xk, floor, COVER * min(li, lj))
    ri, rj = rate(ci, xi, floor, COVER * li), rate(cj, xj, floor, COVER * lj)
    ok_i, ok_j = np.isfinite(ri[0]), np.isfinite(rj[0])
    if method == "nearest":
        p = ri if t <= 0.5 else rj
    elif method == "static":
        p = rate(ci + cj, xi + xj, floor, COVER * min(li, lj))
    elif method == "linear":
        p = (1 - t) * ri + t * rj
    elif method == "loglinear":
        with np.errstate(invalid="ignore"):
            p = np.exp((1 - t) * np.log(ri) + t * np.log(rj))
    else:
        raise ValueError(method)
    # One endpoint uncovered: fall back to the other one, as any method must.
    p = np.where(np.isfinite(p), p, np.where(ok_i[None], ri, rj))
    return p


def loglik(counts: np.ndarray, mu: np.ndarray, full: bool = False) -> np.ndarray:
    """Poisson log-likelihood per pixel (summed over bands). The log(counts!) term is the same for every
    method, so it is left out unless full is set."""
    mu = np.maximum(mu, 1e-12)
    ll = counts * np.log(mu) - mu
    if full:
        ll = ll - gammaln(counts + 1)
    return ll.sum(0)


def excess_scatter(counts, mu, mask, block: int = 4, min_mu: float = 5.0) -> float:
    """Scatter of the photons about the prediction beyond photon noise, in blocks of block x block pixels
    (all bands together) expecting at least min_mu photons: mean of (C - mu)^2 / mu, minus 1.
    0 means the prediction is as good as photon noise allows; 1 means the error is as large again as the noise."""
    n = counts.shape[-1] // block * block
    c = np.where(mask, counts.sum(0), 0)[:n, :n].reshape(n // block, block, n // block, block).sum((1, 3))
    m = np.where(mask, mu.sum(0), 0)[:n, :n].reshape(n // block, block, n // block, block).sum((1, 3))
    full = mask[:n, :n].reshape(n // block, block, n // block, block).all((1, 3))
    ok = full & (m >= min_mu)
    if ok.sum() < 10:
        return float("nan")
    return float(((c[ok] - m[ok]) ** 2 / m[ok]).mean() - 1)


def score_set(set_id: str, max_triplets: int = 400, seed: int = 0, log=print) -> dict:
    rng = np.random.default_rng(seed)
    fd = Field(set_id)
    trips = triplets(fd.years, max_triplets, rng)
    log(f"{set_id}: {fd.F} epochs, {len(trips)} triplets, {fd.nb} bands, {fd.n}x{fd.n} px")
    t0 = time.time()
    rows = []
    for (i, k, j) in trips:
        ck = fd.eps[k]["counts"].astype(np.float64)
        xk = fd.eps[k]["exposure"].astype(np.float64)
        scored = fd.cover[k] & ~fd.piled[k] & ~fd.piled[i] & ~fd.piled[j]
        both = scored & fd.cover[i] & fd.cover[j]
        one = scored & (fd.cover[i] ^ fd.cover[j])
        row = dict(i=i, k=k, j=j, t=(fd.years[k] - fd.years[i]) / (fd.years[j] - fd.years[i]),
                   span=fd.years[j] - fd.years[i], photons_both=float(ck[:, both].sum()), photons_one=float(ck[:, one].sum()))
        for m in METHODS:
            for sg in SIGMAS:
                mu = predict(fd, i, k, j, m, sg) * xk[None]
                ll = loglik(ck, np.nan_to_num(mu, nan=1e-12))
                row[f"{m}|{sg}|both"] = float(ll[both].sum())
                row[f"{m}|{sg}|one"] = float(ll[one].sum())
        rows.append(row)
    log(f"  scored in {time.time() - t0:.0f}s")

    # Choose each method's smoothing on even-numbered triplets, report on odd-numbered ones.
    fit, test = rows[0::2], rows[1::2] or rows
    best = {}
    for m in METHODS:
        best[m] = max(SIGMAS, key=lambda sg: sum(r[f"{m}|{sg}|both"] for r in fit))
    ref_s = best["static"]

    def gain(rs, m, part):
        ph = sum(r[f"photons_{part}"] for r in rs)
        if ph <= 0:
            return float("nan")
        return sum(r[f"{m}|{best[m]}|{part}"] - r[f"static|{ref_s}|{part}"] for r in rs) / ph / np.log(2)

    res = dict(set_id=set_id, epochs=fd.F, triplets=len(rows), sigma=best, overall={}, by_gap={}, one_side={})
    for m in METHODS:
        res["overall"][m] = gain(test, m, "both")
        res["one_side"][m] = gain(test, m, "one")
        for lo, hi in GAP_BINS:
            rs = [r for r in test if lo <= r["span"] < hi]
            res["by_gap"].setdefault(f"{lo}-{hi} yr", {})[m] = gain(rs, m, "both") if rs else None
    for lo, hi in GAP_BINS:
        res["by_gap"][f"{lo}-{hi} yr"]["triplets"] = len([r for r in test if lo <= r["span"] < hi])

    # How far from noise-limited is the best baseline? Excess deviance on a sample of test triplets.
    bm = max([m for m in METHODS if m != "deep"], key=lambda m: res["overall"][m])
    ex = []
    for r in test[: min(40, len(test))]:
        i, k, j = r["i"], r["k"], r["j"]
        ck = fd.eps[k]["counts"].astype(np.float64)
        xk = fd.eps[k]["exposure"].astype(np.float64)
        both = fd.cover[k] & fd.cover[i] & fd.cover[j] & ~fd.piled[k] & ~fd.piled[i] & ~fd.piled[j]
        mu = np.nan_to_num(predict(fd, i, k, j, bm, best[bm]) * xk[None])
        ex.append(excess_scatter(ck, mu, both))
    res["best_endpoint_method"] = bm
    ex = [e for e in ex if np.isfinite(e)]
    res["excess_scatter"] = float(np.median(ex)) if ex else None
    (OUT / set_id / "baseline_scores.json").write_text(json.dumps(dict(res, rows=rows), indent=1))
    return res


def report(res: dict, log=print):
    log(f"\nGain over 'static' in bits per target photon (held-out half of {res['triplets']} triplets; + is better)")
    log(f"  smoothing chosen (px): " + ", ".join(f"{m} {s}" for m, s in res["sigma"].items()))
    head = f"  {'':14s}" + "".join(f"{m:>11s}" for m in METHODS)
    log(head)
    log(f"  {'both covered':14s}" + "".join(f"{res['overall'][m]:11.4f}" for m in METHODS))
    log(f"  {'one covered':14s}" + "".join(f"{res['one_side'][m]:11.4f}" for m in METHODS))
    for g, d in res["by_gap"].items():
        if not d.get("triplets"):
            continue
        log(f"  {g + ' (' + str(d['triplets']) + ')':14s}" + "".join(f"{(d[m] if d[m] is not None else float('nan')):11.4f}" for m in METHODS))
    es = res["excess_scatter"]
    log(f"  best endpoint-only method: {res['best_endpoint_method']}; scatter beyond photon noise in 4x4 blocks: "
        f"{es:.2f} (0 = noise-limited, 1 = error as large as the noise)" if es is not None else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set_id")
    ap.add_argument("--max-triplets", type=int, default=400)
    a = ap.parse_args()
    report(score_set(a.set_id, a.max_triplets))
