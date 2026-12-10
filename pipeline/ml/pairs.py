"""X-Y training pairs from a simulated bucket (pipeline.sim.streams), with exposure masks.

Every chandra stream comes with its exposure fraction. A pixel with no exposure was not observed: its 0 counts say
nothing about the sky. So each chandra stream gives a mask (exposure fraction > COVER, the real-data rule in
pipeline.ml.score), and losses must only count masked-in pixels. Truth streams are everywhere valid.

    from pipeline.ml.pairs import PairDataset, masked_poisson_nll
    ds = PairDataset("short_vs_deep", x="x", y="y", crop=128)
    s = ds[0]   # dict of float32 tensors:
    #   x_counts [8,c,c], x_mask [1,c,c], x_expo [1,c,c] (seconds), x_live, x_frametime, x_offaxis, year
    #   y_counts / y_mask / y_expo ... (chandra y) or y_rate [8,c,c] (truth y, photons / s / px)
    loss = masked_poisson_nll(pred_rate, s["y_counts"], s["y_expo"], s["y_mask"])

Crops are drawn where X is observed (at least min_cover of the crop), mostly where Y has photons.
"""
from __future__ import annotations

import json
from collections import OrderedDict

import numpy as np
import torch

from pipeline.ml.score import COVER
from pipeline.sim.streams import BUCKETS


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, bucket: str, x: str, y: str, crop: int = 128, n_items: int = 10000, min_cover: float = 0.3,
                 seed: int = 0, cache_files: int = 4, keys: list[str] | None = None):
        self.dir = BUCKETS / bucket
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.index = [e for e in json.loads((self.dir / "index.json").read_text())
                      if keys is None or e["file"][:-4] in keys]
        for s in (x, y):
            if s not in self.cfg["streams"]:
                raise ValueError(f"{bucket} has no stream {s!r}: {list(self.cfg['streams'])}")
        self.x, self.y = x, y
        self.kind = {s: self.cfg["streams"][s].get("kind", "chandra") for s in (x, y)}
        if self.kind[x] != "chandra":
            raise ValueError("x must be a chandra stream")
        self.crop, self.n_items, self.min_cover, self.seed = crop, n_items, min_cover, seed
        self.frames = [(i, t) for i, e in enumerate(self.index) for t in range(e["frames"])]
        self._cache, self._cache_n = OrderedDict(), cache_files

    def __len__(self):
        return self.n_items

    def _file(self, i):
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        z = np.load(self.dir / self.index[i]["file"])
        d = {k: z[k] for k in z.files}
        self._cache[i] = d
        if len(self._cache) > self._cache_n:
            self._cache.popitem(last=False)
        return d

    def _stream(self, z, s, t, sl):
        if self.kind[s] == "truth":
            return {"rate": torch.from_numpy(z[f"{s}_rate"][t][sl].astype(np.float32))}
        frac = z[f"{s}_expo"][t][sl[1:]].astype(np.float32) / 65535
        live = float(z[f"{s}_livetime"][t])
        return {"counts": torch.from_numpy(z[f"{s}_counts"][t][sl].astype(np.float32)),
                "mask": torch.from_numpy((frac > COVER)[None].astype(np.float32)),
                "expo": torch.from_numpy((frac * live)[None]),
                "live": torch.tensor(live), "frametime": torch.tensor(float(z[f"{s}_frametime"][t])),
                "offaxis": torch.tensor(float(z[f"{s}_offaxis"][t]))}

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed, k))
        for _ in range(50):
            i, t = self.frames[int(rng.integers(len(self.frames)))]
            z = self._file(i)
            n = z[f"{self.x}_expo"].shape[-1]
            c = min(self.crop, n)
            cov = z[f"{self.x}_expo"][t] > COVER * 65535
            if cov.mean() * n * n < self.min_cover * c * c:
                continue
            # centre: covered in X, weighted towards photons in Y (or X)
            ref = z[f"{self.y}_rate"][t].sum(0) if self.kind[self.y] == "truth" else z[f"{self.x}_counts"][t].sum(0)
            w = (np.sqrt(np.asarray(ref, np.float64)) + 1e-3 * ref.mean() + 1e-12) * cov
            p = w.ravel() / w.sum()
            for _ in range(20):
                q = int(rng.choice(n * n, p=p))
                y0 = int(np.clip(q // n - c // 2, 0, n - c))
                x0 = int(np.clip(q % n - c // 2, 0, n - c))
                if cov[y0:y0 + c, x0:x0 + c].mean() >= self.min_cover:
                    break
            else:
                continue
            sl = (slice(None), slice(y0, y0 + c), slice(x0, x0 + c))
            out = {f"x_{a}": b for a, b in self._stream(z, self.x, t, sl).items()}
            out.update({f"y_{a}": b for a, b in self._stream(z, self.y, t, sl).items()})
            out["year"] = torch.tensor(float(self.index[i]["year0"] + z["year"][t]))
            if self.kind[self.y] == "truth":  # truth valid everywhere; a mask of ones keeps batches uniform
                out["y_mask"] = torch.ones(1, c, c)
            return out
        raise RuntimeError("no frame with enough X coverage: lower min_cover")


def masked_poisson_nll(rate, counts, expo, mask, eps=1e-8):
    """Poisson NLL per observed photon slot, counting only masked-in pixels.
    rate [B,8,H,W] photons/s/px; counts [B,8,H,W]; expo [B,1,H,W] seconds; mask [B,1,H,W] in {0, 1}."""
    mu = rate * expo + eps
    nll = (mu - counts * torch.log(mu)) * mask
    return nll.sum() / (mask.sum() * rate.shape[1]).clamp_min(1.0)


def masked_mse(pred, target, mask):
    """Mean squared error over masked-in pixels (for expected-count or truth targets)."""
    m = mask.expand_as(pred)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)
