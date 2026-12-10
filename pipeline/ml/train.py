"""Train the in-between model (v1): a U-Net correction on top of a linear in-between baseline.

  python -m pipeline.ml.train --steps 20000 --name v1

Training fields are every exported set except the held-out ones. Validation uses a fixed set of
crops from the held-out fields and reports the gain over the baseline in bits per target photon
(+ is better; 0 means the network adds nothing). Checkpoints and a log go to data/ml/runs/<name>/.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from pipeline.ml.data import FieldData, augment
from pipeline.ml.epochs import OUT
from pipeline.ml.net import UNet, features, poisson_nll

HELD_OUT = ("vela-pulsar", "eta-carinae")
SKIP = ("vela-wide", "vela-curated", "sgr-j1745")  # overlap the held-out fields or another set
MARGIN = 16
# Fields where structure moves or expands over the years (jets, wisps, remnant shells). The rest are
# mostly static (star clusters, flaring stars, the Galactic centre) and are drawn less often.
MOVING = ("crab-pulsar", "cas-a", "tycho-snr", "kepler-snr", "g1-9-0-3", "m87", "ra-13-25-27-6",  # Cen A
          "vela-pulsar", "eta-carinae", "sim-")


def all_sets(sim: str = "exclude"):
    """Exported sets. sim: 'exclude' real only, 'include' real and simulated, 'only' simulated only."""
    s = sorted(p.name for p in OUT.iterdir() if (p / "index.json").exists() and not p.name.startswith(SKIP))
    if sim == "exclude":
        return [x for x in s if not x.startswith("sim-")]
    if sim == "only":
        return [x for x in s if x.startswith("sim-")]
    return s


def to_batch(samples):
    b = {}
    for e in ("i", "k", "j"):
        b[f"c_{e}"] = torch.from_numpy(np.stack([s[0][e][0] for s in samples]))
        b[f"x_{e}"] = torch.from_numpy(np.stack([s[0][e][1] for s in samples]))
        b[f"o_{e}"] = torch.from_numpy(np.stack([s[0][e][2] for s in samples]))
        b[f"p_{e}"] = torch.from_numpy(np.stack([s[0][e][3] for s in samples]))
        b[f"live_{e}"] = torch.tensor([s[3][e] for s in samples], dtype=torch.float32)
    b["t"] = torch.tensor([s[1] for s in samples], dtype=torch.float32)
    b["span"] = torch.tensor([s[2] for s in samples], dtype=torch.float32)
    return b


class Crops(IterableDataset):
    def __init__(self, sets, size, seed, aug=True, long_frac=None, change_frac=0.0, static_weight=1.0):
        self.sets, self.size, self.seed, self.aug = sets, size, seed, aug
        self.static_weight = static_weight
        self.long_frac, self.change_frac = long_frac, change_frac

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        fields = [FieldData(s) for s in self.sets]
        fields = [f for f in fields if len(f.bins)]
        w = field_weights(fields, self.static_weight)
        while True:
            yield draw(fields[rng.choice(len(fields), p=w)], rng, self.size, self.aug,
                       self.long_frac, self.change_frac)


def field_weights(fields, static_weight):
    """Fields drawn in proportion to the square root of their epoch count, times static_weight for
    fields not listed in MOVING."""
    w = np.sqrt([f.F for f in fields]) * np.array([1.0 if f.set_id.startswith(MOVING) else static_weight
                                                   for f in fields])
    return w / w.sum()


def draw(f, rng, size, aug, long_frac=None, change_frac=0.0):
    """One training triplet and crop. Defaults reproduce v1's sampling (validation uses them).

    long_frac: share of endpoint pairs more than 1 year apart. change_frac: share of crops centred
    where epochs i and j differ beyond photon noise, instead of where the photons are."""
    i, k, j = f.triplet(rng, long_frac)
    cw = f.change_pick(i, j) if change_frac and rng.random() < change_frac else None
    for _ in range(20):
        if cw is not None:
            by, bx = divmod(int(rng.choice(cw.size, p=cw)), f.bc.shape[-1])
            cy, cx = by * f.blk + int(rng.integers(f.blk)), bx * f.blk + int(rng.integers(f.blk))
        else:
            q = int(rng.choice(f.pick.size, p=f.pick))
            cy, cx = divmod(q, f.n)
        if f.X[k, cy, cx] > 0:
            break
    d = f.crop(i, k, j, cy, cx, size)
    if aug:
        d = augment(d, rng)
    t = (f.years[k] - f.years[i]) / (f.years[j] - f.years[i])
    live = {"i": f.live[i], "k": f.live[k], "j": f.live[j]}
    return d, float(t), float(f.years[j] - f.years[i]), live


def loss_mask(b, usable, margin, keep_piled=False):
    """Pixels scored: target observed, an endpoint observed, away from the crop edge. Bright pixels
    where photons arrive together within a readout frame are what Chandra recorded, so with
    keep_piled they are scored too; without it (v1's convention, kept for comparable evaluation)
    they are left out."""
    m = (b["x_k"] > 0) & usable
    if not keep_piled:
        m &= ~b["p_k"] & ~b["p_i"] & ~b["p_j"]
    if margin:
        inner = torch.zeros_like(m)
        inner[:, margin:-margin, margin:-margin] = True
        m &= inner
    return m


EVAL_SIGMAS = (0.0, 1.0, 1.5, 2.0, 3.0, 5.0)


def evaluate(model, val, dev):
    """Gain in bits per target photon over the linear baseline, per held-out field.

    'vs_s3' compares with the baseline the network is built on (3 px smoothing). 'vs_best' compares
    with the linear baseline at whichever smoothing scores best on that field's crops, chosen after
    the fact, so it is the fair, slightly harsh number: a network that only sharpens gets ~0 there.
    """
    model.eval()
    out = {}
    with torch.no_grad():
        for field, batches in val.items():
            nb = {s: 0.0 for s in EVAL_SIGMAS}
            span_tot = {}
            span_nb = {}
            mod_tot, ph_tot = 0.0, 0.0
            for b in batches:
                b = {k: v.to(dev) for k, v in b.items()}
                x, lb, usable = features(b)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d = model(x)
                m = loss_mask(b, usable, MARGIN)
                keys = ["<1yr" if sp < 1 else "1-5yr" if sp < 5 else ">5yr" for sp in b["span"].tolist()]
                for s in EVAL_SIGMAS:
                    lbs = lb if s == 3.0 else features(b, s)[1]
                    nb[s] += poisson_nll(lbs, b["c_k"], b["x_k"], m).item()
                    for n, key in enumerate(keys):
                        v = span_nb.setdefault(key, {q: 0.0 for q in EVAL_SIGMAS})
                        v[s] += poisson_nll(lbs[n:n + 1], b["c_k"][n:n + 1], b["x_k"][n:n + 1], m[n:n + 1]).item()
                mod = poisson_nll(lb + d.float(), b["c_k"], b["x_k"], m).item()
                mod_tot += mod
                ph_tot += (b["c_k"] * m.unsqueeze(1)).sum().item()
                for n in range(len(b["t"])):
                    sl = lambda a: a[n:n + 1]
                    mn = poisson_nll(sl(lb) + sl(d).float(), sl(b["c_k"]), sl(b["x_k"]), sl(m)).item()
                    g = poisson_nll(sl(lb), sl(b["c_k"]), sl(b["x_k"]), sl(m)).item() - mn
                    v = span_tot.setdefault(keys[n], [0.0, 0.0, 0.0])
                    v[0] += g / math.log(2); v[1] += (b["c_k"][n] * m[n]).sum().item(); v[2] += mn
            best = min(nb, key=nb.get)
            ph = max(ph_tot, 1)
            out[field[:12]] = {
                "vs_s3": round((nb[3.0] - mod_tot) / math.log(2) / ph, 4),
                "vs_best": round((nb[best] - mod_tot) / math.log(2) / ph, 4),
                "best_sigma": best,
                "photons": int(ph_tot),
                "by_span_vs_s3": {k: round(v[0] / max(v[1], 1), 4) for k, v in span_tot.items()},
                # Same per-field best smoothing as vs_best, split by endpoint gap.
                "by_span_vs_best": {k: round((span_nb[k][best] - v[2]) / math.log(2) / max(v[1], 1), 4)
                                    for k, v in span_tot.items()},
            }
    model.train()
    out["all"] = float(np.mean([v["vs_best"] for v in out.values()]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-crops", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--init", help="start from this checkpoint's weights (optimizer state starts fresh)")
    ap.add_argument("--long-frac", type=float, help="share of training pairs > 1 yr apart (default: even over log gap)")
    ap.add_argument("--keep-piled", action=argparse.BooleanOptionalAction, default=True,
                    help="score bright pixels whose counts are affected by photons arriving together")
    ap.add_argument("--static-weight", type=float, default=0.2,
                    help="how often mostly static fields are drawn, relative to moving ones")
    ap.add_argument("--change-frac", type=float, default=0.0, help="share of crops centred where the endpoints differ")
    ap.add_argument("--cooldown", action="store_true",
                    help="1-sqrt decay from --lr to 0 over --steps, after a 50-step warm-up")
    a = ap.parse_args()

    dev = "cuda"
    sets = all_sets()
    train = [s for s in sets if not s.startswith(HELD_OUT)]
    held = [s for s in sets if s.startswith(HELD_OUT)]
    run = OUT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    print("train:", train, "\nheld out:", held, flush=True)
    fw = field_weights([FieldData(s) for s in train], a.static_weight)
    print("share of training draws:", ", ".join(f"{s.split('-2026')[0]} {100 * v:.0f}%" for s, v in zip(train, fw)),
          flush=True)
    for s in sets:
        FieldData(s)  # unpack once, before the workers start

    size = a.size + 2 * MARGIN
    rng = np.random.default_rng(12345)
    vf = [FieldData(s) for s in held]
    val = {}
    for f in vf:
        cs = [draw(f, rng, size, False) for _ in range(a.val_crops // len(vf))]
        val[f.set_id] = [to_batch(cs[n:n + a.batch]) for n in range(0, len(cs), a.batch)]

    dl = DataLoader(Crops(train, size, seed=1, long_frac=a.long_frac, change_frac=a.change_frac,
                                       static_weight=a.static_weight), batch_size=a.batch, num_workers=a.workers,
                    collate_fn=to_batch, persistent_workers=True, prefetch_factor=4)
    model = UNet().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
        print("weights from", a.init, flush=True)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if a.cooldown:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - math.sqrt(s / a.steps)))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    log = open(run / "log.jsonl", "a")
    best = -1e9
    t0, run_loss, run_ph = time.time(), 0.0, 0.0
    for step, b in enumerate(dl, 1):
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        x, lb, usable = features(b)
        m = loss_mask(b, usable, MARGIN, a.keep_piled)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = model(x)
        lr_ = lb + d.float()
        nll = poisson_nll(lr_, b["c_k"], b["x_k"], m)
        with torch.no_grad():
            base = poisson_nll(lb, b["c_k"], b["x_k"], m)
        ph = (b["c_k"] * m.unsqueeze(1)).sum().clamp_min(1)
        loss = nll / ph
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss += (base - nll).item() / math.log(2); run_ph += ph.item()
        if step % 100 == 0:
            print(f"step {step} train gain {run_loss / run_ph:+.4f} bits/photon  {time.time() - t0:.0f}s", flush=True)
            log.write(json.dumps({"step": step, "train_gain": run_loss / run_ph}) + "\n"); log.flush()
            run_loss, run_ph = 0.0, 0.0
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, val, dev)
            print("  held-out:", json.dumps(ev), flush=True)
            log.write(json.dumps({"step": step, "val": ev}) + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "step": step, "val": ev}, run / "last.pt")
            if ev["all"] > best:
                best = ev["all"]
                torch.save({"model": model.state_dict(), "step": step, "val": ev}, run / "best.pt")
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()
