"""Train v4c (Poisson rate head with a time-tied motion field and local space-time attention). See v4net.py and v4data.py.

  python -m pipeline.ml.v4train --name v4c --steps 40000

Held out: Vela pulsar, Eta Carinae, G1.9+0.3. Epochs whose registration failed are not used.
Evaluation on fixed held-out crops, per field:
  chat_vs_xf     bits per target photon gained by the warped context rate (c_hat) over a plain
                 two-nearest-epoch crossfade (+ is better). Comparable with v1's bits-per-photon gains.
  rate_vs_xf     the same for the rate head's expected counts (the model's full prediction).
  mean_vs_xf     the same for the mean of K Poisson samples (shrunk slightly toward c_hat, since K is small).
  cover          share of 8x8 px blocks whose real photon total lies within the range of K samples'
                 totals. Calibrated samples give (K-1)/(K+1) = 0.78 for K = 8. Split by target
                 exposure and by the gap to the nearest context epoch.
  v_med          photon-weighted median |v| in px/yr (G1.9+0.3's rim is expected near 0.6 px/yr).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from pipeline.ml.epochs import OUT
from pipeline.ml.net import blur
from pipeline.ml.train import MOVING, SKIP, all_sets
from pipeline.ml.v4data import V4Field, draw
from pipeline.ml.v4net import NB, V4, gen_loss, motion_loss, smooth_penalty

HELD_OUT = ("vela-pulsar", "eta-carinae", "g1-9-0-3")
SIZE, MARGIN = 160, 16


def weights(fields, static_weight):
    w = np.sqrt([len(f.idx) for f in fields]) * np.array(
        [1.0 if f.set_id.startswith(MOVING) else static_weight for f in fields])
    return w / w.sum()


class Samples(IterableDataset):
    def __init__(self, sets, seed, static_weight, motion_aug):
        self.sets, self.seed, self.sw, self.ma = sets, seed, static_weight, motion_aug

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0))
        fields = [f for f in (V4Field(s) for s in self.sets) if len(f.idx) >= 2]
        w = weights(fields, self.sw)
        while True:
            s = draw(fields[rng.choice(len(fields), p=w)], rng, SIZE, True, motion_aug=self.ma)
            if s is not None:
                yield s


def collate(samples):
    return {k: torch.from_numpy(np.stack([s[k] for s in samples])) for k in samples[0]}


def inner_mask(b):
    m = torch.zeros_like(b["xt"], dtype=torch.bool)
    m[:, MARGIN:-MARGIN, MARGIN:-MARGIN] = True
    return m


def to(b, dev):
    out = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    for k in ("c", "ct"):
        out[k] = out[k].float()
    return out


def nll(mu, c, m):
    mu = mu.clamp_min(1e-9)
    return ((mu - c * torch.log(mu)) * m).sum((1, 2, 3))


def crossfade(b, sigma):
    """Exposure-weighted rate from the nearest context epoch on each side (no motion), x target."""
    dt, valid = b["dt"], b["valid"]
    big = torch.full_like(dt, 1e9)
    bef = torch.where(valid & (dt < 0), -dt, big).argmin(1)
    aft = torch.where(valid & (dt > 0), dt, big).argmin(1)
    hb = (valid & (dt < 0)).any(1)
    ha = (valid & (dt > 0)).any(1)
    B = dt.shape[0]
    ar = torch.arange(B, device=dt.device)
    db, da = -dt[ar, bef], dt[ar, aft]
    wb = torch.where(ha, da / (da + db).clamp_min(1e-9), torch.ones_like(da)) * hb
    wa = torch.where(hb, db / (da + db).clamp_min(1e-9), torch.ones_like(db)) * ha
    out = 0
    num = 0
    den = 0
    for idx, w in ((bef, wb), (aft, wa)):
        c = blur(b["c"][ar, idx] / b["g"][ar, idx].view(B, NB, 1, 1), sigma)
        x = blur(b["x"][ar, idx].unsqueeze(1), sigma)
        num = num + w.view(B, 1, 1, 1) * c
        den = den + w.view(B, 1, 1, 1) * x
    rate = num / den.clamp_min(1e-6)
    mean = num.sum((2, 3), keepdim=True) / den.sum((2, 3), keepdim=True).clamp_min(1e-6)
    rate = torch.where(den > 0.05 * b["live"].mean(1).view(B, 1, 1, 1), rate, mean) + 1e-3 * mean + 1e-12
    return rate * b["xt"].unsqueeze(1) * b["gt"].view(B, NB, 1, 1)


def make_val(sets, n_per, seed=1234):
    val = {}
    for s in sets:
        fld = V4Field(s)
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_per * 3):
            if len(out) >= n_per:
                break
            x = draw(fld, rng, SIZE, False)
            if x is not None:
                out.append(x)
        val[s] = [collate(out[i:i + 8]) for i in range(0, len(out), 8)]
    return val


@torch.no_grad()
def evaluate(model, val, dev, K=8, steps=16):
    model.eval()
    res = {}
    for field, batches in val.items():
        acc = {"chat": 0.0, "rate": 0.0, "mean": 0.0, "xf": {s: 0.0 for s in (1.0, 2.0, 3.0)}, "ph": 0.0, "clamp": 0.0, "npx": 0.0}
        cov = {}
        vs, vw = [], []
        for b in batches:
            b = to(b, dev)
            m = (inner_mask(b) & (b["xt"] > 0)).unsqueeze(1).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx = model.context(b)
                lam = model.rate(ctx).float()
                draws = [model.sample(b, lam=lam).float() for _ in range(K)]
            ctx = {k: (v.float() if torch.is_tensor(v) else v) for k, v in ctx.items()}
            D = torch.stack(draws)  # [K,B,8,H,W]
            acc["npx"] += K * m.sum().item() * NB
            ct = b["ct"]
            acc["ph"] += (ct * m).sum().item()
            acc["chat"] += nll(ctx["chat"], ct, m).sum().item()
            acc["rate"] += nll(lam, ct, m).sum().item()
            mean = (D.sum(0) + 0.5 * ctx["chat"]) / (K + 0.5)
            acc["mean"] += nll(mean, ct, m).sum().item()
            for s in acc["xf"]:
                acc["xf"][s] += nll(crossfade(b, s), ct, m).sum().item()
            # Coverage of 8x8 block totals (all bands), blocks fully inside the scored area.
            P = 8
            mb = torch.nn.functional.avg_pool2d(m, P)[:, 0] > 0.999
            real = torch.nn.functional.avg_pool2d(ct.sum(1, keepdim=True), P)[:, 0] * P * P
            sim = torch.nn.functional.avg_pool2d(D.sum(2).flatten(0, 1).unsqueeze(1), P).view(K, *real.shape) * P * P
            inside = (real >= sim.min(0).values) & (real <= sim.max(0).values)
            expo = torch.nn.functional.avg_pool2d((b["xt"] / b["livet"].view(-1, 1, 1)).unsqueeze(1), P)[:, 0]
            gap = torch.where(b["valid"], b["dt"].abs(), torch.full_like(b["dt"], 1e9)).min(1).values
            for n in range(real.shape[0]):
                g = "<0.1yr" if gap[n] < 0.1 else "0.1-1yr" if gap[n] < 1 else ">1yr"
                for e_name, e_m in (("lowexp", expo[n] < 0.8), ("highexp", expo[n] >= 0.8)):
                    sel = mb[n] & e_m
                    for key in ("all", g, e_name):
                        v = cov.setdefault(key, [0, 0])
                        v[0] += int(inside[n][sel].sum())
                        v[1] += int(sel.sum())
            w = (ct.sum(1) * m[:, 0]).flatten()
            sp = ctx["v"].norm(dim=1).flatten()
            keep = w > 0
            vs.append(sp[keep].cpu())
            vw.append(w[keep].cpu())
        ph = max(acc["ph"], 1)
        best = min(acc["xf"], key=acc["xf"].get)
        xf = acc["xf"][best]
        vs, vw = torch.cat(vs), torch.cat(vw)
        o = torch.argsort(vs)
        cw = torch.cumsum(vw[o], 0)
        v_med = float(vs[o][torch.searchsorted(cw, cw[-1] / 2).clamp_max(len(o) - 1)]) if len(o) else 0.0
        res[field[:12]] = {
            "chat_vs_xf": round((xf - acc["chat"]) / math.log(2) / ph, 4),
            "rate_vs_xf": round((xf - acc["rate"]) / math.log(2) / ph, 4),
            "mean_vs_xf": round((xf - acc["mean"]) / math.log(2) / ph, 4),
            "xf_sigma": best, "photons": int(ph),
            "cover": {k: round(v[0] / max(v[1], 1), 3) for k, v in cov.items()},
            "cover_n": {k: v[1] for k, v in cov.items()},
            "v_med": round(v_med, 3),
        }
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v4c")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-crops", type=int, default=48)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--static-weight", type=float, default=0.2)
    ap.add_argument("--motion-aug", type=float, default=0.5)
    ap.add_argument("--motion-weight", type=float, default=0.5)
    ap.add_argument("--motion-lr", type=float, default=1.0, help="motion head learning rate, relative")
    ap.add_argument("--smooth-weight", type=float, default=1e-3)
    ap.add_argument("--init")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt (model, optimiser, step)")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--smoke", action="store_true", help="few steps, tiny eval")
    ap.add_argument("--sim", choices=("exclude", "include", "only"), default="exclude",
                    help="simulated sets (pipeline/sim): leave out, mix in, or pretrain on them alone; held-out fields stay real")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sets = all_sets(a.sim)
    train_sets = [s for s in sets if not s.startswith(HELD_OUT)]
    held = [s for s in all_sets("exclude") if s.startswith(HELD_OUT)]
    run = OUT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    flds = [V4Field(s) for s in train_sets]
    w = weights([f for f in flds if len(f.idx) >= 2], a.static_weight)
    print("training fields (usable epochs / all, share of draws):", flush=True)
    for f, p in zip([f for f in flds if len(f.idx) >= 2], w):
        print(f"  {f.set_id[:40]:40s} {len(f.idx):4d}/{f.f.F:<4d} {100 * p:5.1f}%", flush=True)
    for f in flds:
        if len(f.idx) < 2:
            print(f"  {f.set_id[:40]:40s} left out: {len(f.idx)} registered epochs of {f.f.F}", flush=True)
    print("held out:", held, flush=True)
    model = V4().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    # The motion head learns at a lower rate: in run 1 it jumped to its velocity limit at the end of warm-up.
    mp = list(model.motion.parameters())
    mid = {id(p) for p in mp}
    rest = [p for p in model.parameters() if id(p) not in mid]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": mp, "lr": a.lr * a.motion_lr}], weight_decay=1e-4)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    dl = DataLoader(Samples(train_sets, 0, a.static_weight, a.motion_aug), batch_size=a.batch,
                    num_workers=a.workers, collate_fn=collate, pin_memory=True, persistent_workers=a.workers > 0)
    val = make_val(held, 8 if a.smoke else a.val_crops)
    start = 0
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
        start = ck["step"]
        print(f"resumed at step {start}", flush=True)
    log = open(run / "log.jsonl", "a")
    t0 = time.time()
    run_avg = {}

    def save(step, name="last.pt"):
        tmp = run / (name + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "args": vars(a)}, tmp)
        tmp.replace(run / name)

    for step, b in enumerate(dl, start + 1):
        b = to(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = model.context(b)
            lg = gen_loss(model, ctx, b, inner_mask(b) & (b["xt"] > 0))
        ctxf = {k: (v.float() if torch.is_tensor(v) else v) for k, v in ctx.items()}
        lm = motion_loss(ctxf, b, inner_mask(b))
        ls = smooth_penalty(ctxf["v8"], ctxf["a8"])
        loss = lg + a.motion_weight * lm + a.smooth_weight * ls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        for k, v in (("gen", lg.item()), ("motion", lm.item()), ("smooth", ls.item()), ("gnorm", gnorm.item()),
                     ("v_abs", ctxf["v"].abs().mean().item()), ("v_max", ctxf["v"].abs().amax().item())):
            run_avg[k] = 0.98 * run_avg.get(k, v) + 0.02 * v
        if step % 100 == 0 or a.smoke:
            print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in run_avg.items()) +
                  f" lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / (step - start):.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps or (a.smoke and step == 5):
            ev = evaluate(model, val, dev, K=4 if a.smoke else 8, steps=4 if a.smoke else 16)
            print(f"eval step {step}: " + json.dumps(ev), flush=True)
            log.write(json.dumps({"step": step, **run_avg, "eval": ev}) + "\n")
            log.flush()
            if step % 10000 == 0:
                save(step, f"step{step}.pt")
        if step % a.ckpt_every == 0 or step == a.steps:
            save(step)
        if step >= (5 if a.smoke else a.steps):
            break
    print("done", flush=True)


if __name__ == "__main__":
    main()
