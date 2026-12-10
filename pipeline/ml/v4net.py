"""v4: a conditional count generator with a time-tied motion field.

Pieces, in the order they run:
  1. Encoder, shared by every context epoch, sees only that epoch (counts and its conditions), never
     the time gap. So for video it runs once per real epoch and is cached.
  2. Time gap dt = t_e - T enters after the encoder, as a per-epoch scale and shift of the features.
  3. Motion head: from coarse features of all context epochs it predicts one velocity v and one
     acceleration a per position (px/yr, px/yr^2). Epoch e is looked up at q + v dt_e + a dt_e^2 / 2,
     so every epoch's displacement comes from the same two fields.
  4. Fusion: features and validity masks are warped there, then masked attention across epochs at
     1/2, 1/4 and 1/8 resolution, queried by the target's own conditions.
  5. Rate baseline: the warped context photons over warped exposure (per band, divided by each
     epoch's gain), times the target's exposure and gain, gives expected counts c_hat.
  6. Generator: a U-Net that does flow matching on r = y - y_hat, where y = 2 sqrt(c + u + 3/8) is
     the target's counts with uniform dequantisation u and y_hat = 2 sqrt(c_hat + 7/8). Sampling
     integrates noise to r, then decodes c = floor(y^2/4 - 3/8) with y clamped at 2 sqrt(3/8).

Auxiliary motion loss (trains the motion head directly): each context epoch j is predicted from the
others. The rate is estimated from epochs i != j at q_i, then multiplied by epoch j's own exposure at
q_j and gain, and scored with the Poisson likelihood against j's integer counts at q_j.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.ml.net import blur

NB = 8
Y_MIN = 2 * math.sqrt(3 / 8)
V_MAX, A_MAX = 10.0, 2.0  # soft limits, px/yr and px/yr^2 (run 1 used 40 and saturated there)
DT_SCALE = 5.0  # years
LOCAL_K = 5  # space-time attention window at 1/8 resolution: +-16 px at full resolution


def gn(c):
    return nn.GroupNorm(min(8, c), c)


class Res(nn.Module):
    def __init__(self, cin, cout, emb=0):
        super().__init__()
        self.n1, self.c1 = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.emb = nn.Linear(emb, 2 * cout) if emb else None

    def forward(self, x, e=None):
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h)
        if self.emb is not None:
            s, b = self.emb(e).unsqueeze(-1).unsqueeze(-1).chunk(2, 1)
            h = h * (1 + s) + b
        return self.skip(x) + self.c2(F.silu(h))


def fourier(x, n=8):
    """[..., k] -> [..., 2 n k] sin/cos features at octave frequencies."""
    f = 2 ** torch.arange(n, device=x.device, dtype=x.dtype) * math.pi
    a = x.unsqueeze(-1) * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def dt_features(dt):
    """Time gap in years -> features that resolve both days and decades."""
    s = torch.sign(dt) * torch.log1p(dt.abs() / 0.01) / math.log1p(30 / 0.01)
    return fourier(torch.stack([dt / 30, s], -1), 6)


def warp(a, disp):
    """Sample a [B, C, H, W] at (y + dy, x + dx); disp [B, 2, H, W] in pixels of a. Zero outside."""
    B, _, H, W = a.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=a.device, dtype=disp.dtype),
                            torch.arange(W, device=a.device, dtype=disp.dtype), indexing="ij")
    gy = (yy + disp[:, 0] + 0.5) / H * 2 - 1
    gx = (xx + disp[:, 1] + 0.5) / W * 2 - 1
    return F.grid_sample(a, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False)


def warp_nearest(a, disp):
    B, _, H, W = a.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=a.device, dtype=disp.dtype),
                            torch.arange(W, device=a.device, dtype=disp.dtype), indexing="ij")
    gy = (yy + disp[:, 0] + 0.5) / H * 2 - 1
    gx = (xx + disp[:, 1] + 0.5) / W * 2 - 1
    return F.grid_sample(a, torch.stack([gx, gy], -1), mode="nearest", padding_mode="zeros", align_corners=False)


def epoch_inputs(c, x, o, p, live, ft, g):
    """Per-epoch encoder input [B, N, 22, H, W] from counts [B,N,8,H,W] and the epoch's own conditions:
    exposure [B,N,H,W], off-axis, piled flag, live time [B,N], frame time [B,N], gain [B,N,8]."""
    B, N, _, H, W = c.shape
    m = (x > 0).float().unsqueeze(2)
    sc = lambda v: v.view(B, N, -1, 1, 1).expand(B, N, v.view(B, N, -1).shape[-1], H, W)
    return torch.cat([
        c.sqrt(),
        (x / live.view(B, N, 1, 1)).clamp(0, 2).unsqueeze(2),
        m,
        (o / 5).unsqueeze(2) * m,
        p.float().unsqueeze(2),
        sc(torch.log(ft / 3.2)),
        sc(torch.log(live / 1e4)),
        sc(torch.log(g)),
    ], 2)


class Encoder(nn.Module):
    def __init__(self, cin=22, ch=(32, 64, 128, 192)):
        super().__init__()
        self.stem = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.r0 = Res(ch[0], ch[0])
        self.down = nn.ModuleList([nn.Conv2d(ch[i], ch[i], 3, stride=2, padding=1) for i in range(3)])
        self.res = nn.ModuleList([nn.Sequential(Res(ch[i], ch[i + 1]), Res(ch[i + 1], ch[i + 1])) for i in range(3)])

    def forward(self, x):
        h = self.r0(self.stem(x))
        out = []
        for d, r in zip(self.down, self.res):
            h = r(d(h))
            out.append(h)
        return out  # 1/2, 1/4, 1/8


class MotionHead(nn.Module):
    """v, a at 1/8 resolution from dt-weighted moments of the warped coarse features (2 passes)."""

    def __init__(self, c, hidden=128, iters=2):
        super().__init__()
        self.iters = iters
        self.net = nn.Sequential(nn.Conv2d(3 * c + 7, hidden, 3, padding=1), Res(hidden, hidden), Res(hidden, hidden),
                                 nn.Conv2d(hidden, 4, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f3, m3, dt, valid):
        """f3 [B,N,C,h,w], m3 [B,N,1,h,w] coverage, dt [B,N] years. Returns v, a [B,2,h,w] in full-res px."""
        B, N, C, h, w = f3.shape
        dtn = (dt / DT_SCALE).view(B, N, 1, 1, 1)
        raw = torch.zeros(B, 4, h, w, device=f3.device, dtype=f3.dtype)
        v = a = torch.zeros(B, 2, h, w, device=f3.device, dtype=f3.dtype)
        for _ in range(self.iters):
            disp = displacement(v, a, dt) / 8  # [B,N,2,h,w] in 1/8-res px
            fw = warp(f3.flatten(0, 1), disp.flatten(0, 1)).view(B, N, C, h, w)
            mw = warp(m3.flatten(0, 1), disp.flatten(0, 1)).view(B, N, 1, h, w) * valid.view(B, N, 1, 1, 1)
            s = mw.sum(1).clamp_min(1e-3)
            mom = [(mw * fw * dtn ** k).sum(1) / s for k in range(3)]
            stats = torch.cat([(mw * dtn ** k).sum(1) / s for k in range(1, 3)] +
                              [mw.sum(1) / N, v / V_MAX, a / A_MAX], 1)
            raw = raw + self.net(torch.cat(mom + [stats], 1))
            v = V_MAX * torch.tanh(raw[:, :2] / V_MAX)
            a = A_MAX * torch.tanh(raw[:, 2:] / A_MAX)
        return v, a


def displacement(v, a, dt):
    """v, a [B,2,h,w], dt [B,N] -> [B,N,2,h,w]: v dt + a dt^2 / 2."""
    d = dt.view(*dt.shape, 1, 1, 1)
    return v.unsqueeze(1) * d + 0.5 * a.unsqueeze(1) * d * d


class Fuse(nn.Module):
    """Masked multi-head attention across epochs at one scale, with a learned null token. With k > 1 it is
    local space-time attention: each target pixel sees a k x k window in every epoch (a learned offset
    embedding tells the positions apart), so it can correct small errors of the motion warp itself."""

    def __init__(self, c, qin, heads=4, emb=96, k=1):
        super().__init__()
        self.h = heads
        self.k = k  # window: each target pixel attends to k x k positions in every context epoch
        self.pos = nn.Parameter(torch.zeros(k * k, c + 1)) if k > 1 else None
        self.film = nn.Linear(emb, 2 * c)
        self.q = nn.Sequential(nn.Conv2d(qin, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 1))
        self.kv = nn.Linear(c + 1, 2 * c)
        self.null = nn.Parameter(torch.zeros(2, c))
        self.out = nn.Linear(c, c)

    def forward(self, f, m, demb, qcond):
        """f [B,N,C,h,w] warped features, m [B,N,1,h,w] validity, demb [B,N,E], qcond [B,Q,h,w]."""
        B, N, C, h, w = f.shape
        s, b = self.film(demb).view(B, N, 2 * C, 1, 1).chunk(2, 2)
        f = f * (1 + s) + b
        K2 = self.k * self.k
        fm = torch.cat([f, m], 2).flatten(0, 1)  # [B*N, C+1, h, w]
        if self.k > 1:
            # Unfold a k x k neighbourhood (zero outside the crop, so invalid there) per epoch.
            fm = F.unfold(fm, self.k, padding=self.k // 2).view(B, N, C + 1, K2, h, w)
        else:
            fm = fm.view(B, N, C + 1, 1, h, w)
        tok = fm.permute(0, 4, 5, 1, 3, 2)  # [B,h,w,N,K2,C+1]
        if self.pos is not None:
            tok = tok + self.pos.to(tok.dtype)
        T = N * K2
        tok = tok.reshape(B * h * w, T, C + 1)
        k, v = self.kv(tok).chunk(2, -1)
        k = torch.cat([self.null[0].expand(B * h * w, 1, C).to(k.dtype), k], 1)
        v = torch.cat([self.null[1].expand(B * h * w, 1, C).to(v.dtype), v], 1)
        ok = torch.cat([torch.ones(B * h * w, 1, dtype=torch.bool, device=f.device), tok[..., -1] > 0.5], 1)
        q = self.q(qcond).permute(0, 2, 3, 1).reshape(B * h * w, 1, C)
        sp = lambda t: t.view(t.shape[0], t.shape[1], self.h, C // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(sp(q), sp(k).to(q.dtype), sp(v).to(q.dtype), attn_mask=ok.view(-1, 1, 1, T + 1))
        o = self.out(o.transpose(1, 2).reshape(B * h * w, C))
        return o.view(B, h, w, C).permute(0, 3, 1, 2)


def target_cond(b):
    """Target conditions [B, 14, H, W]: exposure fraction, mask, off-axis, piled, frame time, live, gain."""
    xt, live = b["xt"], b["livet"].view(-1, 1, 1)
    B, H, W = xt.shape
    m = (xt > 0).float()
    bc = lambda v: v.view(B, -1, 1, 1).expand(B, v.view(B, -1).shape[1], H, W)
    return torch.cat([(xt / live).clamp(0, 2).unsqueeze(1), m.unsqueeze(1), (b["ot"] / 5 * m).unsqueeze(1),
                      b["pt"].float().unsqueeze(1), bc(torch.log(b["ftt"] / 3.2)), bc(torch.log(b["livet"] / 1e4)),
                      bc(torch.log(b["gt"]))], 1)


def rate_baseline(cw, xw, g, w, sigma=1.5):
    """Rate per band from warped counts cw [B,N,8,H,W] and exposure xw [B,N,H,W], weights w [B,N].
    Returns rate [B,8,H,W], weighted exposure [B,1,H,W]."""
    wv = w.view(*w.shape, 1, 1, 1)
    num = (wv * cw / g.view(*g.shape, 1, 1)).sum(1)
    den = (wv[:, :, 0] * xw).sum(1, keepdim=True)
    num, den = blur(num, sigma), blur(den, sigma)
    return num / den.clamp_min(1e-6), den


class V4(nn.Module):
    def __init__(self, ch=(32, 64, 128, 192), gch=(64, 128, 192, 256), emb=96):
        super().__init__()
        self.enc = Encoder(22, ch)
        self.demb = nn.Sequential(nn.Linear(24, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.motion = MotionHead(ch[3])
        self.film3 = nn.Linear(emb, 2 * ch[3])
        qin = 14
        self.fuse = nn.ModuleList([Fuse(ch[i + 1], qin, 4, emb, k=LOCAL_K if i == 2 else 1) for i in range(3)])
        # Generator U-Net on the full-res grid.
        temb = 128
        self.temb = nn.Sequential(nn.Linear(16, temb), nn.SiLU(), nn.Linear(temb, temb))
        gin = 8 + 8 + qin + 1  # log c_hat, log rate (normalised), target conditions, coverage
        self.gstem = nn.Conv2d(gin, gch[0], 3, padding=1)
        self.d0 = Res(gch[0], gch[0], temb)
        self.downs = nn.ModuleList([nn.Conv2d(gch[i], gch[i], 3, stride=2, padding=1) for i in range(3)])
        self.dres = nn.ModuleList([Res(gch[i] + ch[i + 1], gch[i + 1], temb) for i in range(3)])
        self.mid = nn.ModuleList([Res(gch[3], gch[3], temb), Res(gch[3], gch[3], temb)])
        self.ures = nn.ModuleList([Res(gch[i + 1] + gch[i + 1], gch[i], temb) for i in reversed(range(3))])
        self.uout = Res(gch[0] + gch[0], gch[0], temb)
        self.head = nn.Conv2d(gch[0], 8, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ---- context: everything except the generator; run once per sample ----
    def context(self, b):
        B, N = b["valid"].shape
        S = b["xt"].shape[-1]
        valid = b["valid"]
        inp = epoch_inputs(b["c"], b["x"], b["o"], b["p"], b["live"], b["ft"], b["g"])
        feats = self.enc(inp.flatten(0, 1))  # cached per epoch at inference (no dt inside)
        feats = [f.view(B, N, *f.shape[1:]) for f in feats]
        dt = b["dt"]
        de = self.demb(dt_features(dt))  # [B,N,E]
        m_full = (b["x"] > 0).float().unsqueeze(2)  # [B,N,1,S,S]
        ms = [F.avg_pool2d(m_full.flatten(0, 1), 2 ** (i + 1)).view(B, N, 1, S >> (i + 1), S >> (i + 1)) for i in range(3)]
        s3, b3 = self.film3(de).view(B, N, -1, 1, 1).chunk(2, 2)
        v8, a8 = self.motion(feats[2] * (1 + s3) + b3, ms[2], dt, valid.float())
        v = F.interpolate(v8, size=(S, S), mode="bilinear", align_corners=False)
        a = F.interpolate(a8, size=(S, S), mode="bilinear", align_corners=False)
        disp = displacement(v, a, dt)  # [B,N,2,S,S] full-res px
        tc = target_cond(b)
        fused = []
        for i in range(3):
            h = S >> (i + 1)
            d = F.avg_pool2d(disp.flatten(0, 1), 2 ** (i + 1)) / 2 ** (i + 1)
            fw = warp(feats[i].flatten(0, 1), d).view(B, N, -1, h, h)
            mw = warp(ms[i].flatten(0, 1), d).view(B, N, 1, h, h) * valid.view(B, N, 1, 1, 1)
            fused.append(self.fuse[i](fw, mw, de, F.avg_pool2d(tc, 2 ** (i + 1))))
        # Rate baseline from warped photons, time-weighted.
        cw = warp(b["c"].flatten(0, 1), disp.flatten(0, 1)).view(B, N, NB, S, S)
        xw = warp(b["x"].unsqueeze(2).flatten(0, 1), disp.flatten(0, 1)).view(B, N, S, S)
        w = valid.float() / (1 + dt.abs())
        rate, den = rate_baseline(cw, xw, b["g"], w)
        # Floor and fallback: the crop's mean context rate per band.
        mean = (rate * den).sum((2, 3), keepdim=True) / den.sum((2, 3), keepdim=True).clamp_min(1e-6)
        cov = (den / (w.sum(1).view(B, 1, 1, 1) * b["live"].mean(1).view(B, 1, 1, 1)).clamp_min(1e-6)).clamp(0, 1)
        rate = torch.where(cov > 0.05, rate, mean) + 1e-3 * mean + 1e-12
        chat = rate * b["xt"].unsqueeze(1) * b["gt"].view(B, NB, 1, 1)
        yhat = 2 * torch.sqrt(chat + 7 / 8)
        lr = torch.log(rate / mean.clamp_min(1e-12))
        gcond = torch.cat([torch.log1p(chat), lr.clamp(-10, 10), tc, cov], 1)
        return {"fused": fused, "v": v, "a": a, "v8": v8, "a8": a8, "disp": disp, "chat": chat, "yhat": yhat,
                "gcond": gcond, "cw": cw, "xw": xw, "cov": cov}

    # ---- rate head: expected counts per band at the target; photons are drawn Poisson from it ----
    def rate(self, ctx):
        """Expected counts [B,8,H,W] = c_hat * exp(correction). The head starts at zero, so at the start of
        training the rate is the motion-warped baseline c_hat."""
        B = ctx["gcond"].shape[0]
        te = self.temb(fourier(torch.zeros(B, 1, device=ctx["gcond"].device), 8))
        h = self.d0(self.gstem(ctx["gcond"]), te)
        skips = [h]
        for i in range(3):
            h = self.dres[i](torch.cat([self.downs[i](h), ctx["fused"][i]], 1), te)
            skips.append(h)
        for m in self.mid:
            h = m(h, te)
        for n, i in enumerate(reversed(range(3))):
            h = self.ures[n](torch.cat([h, skips[i + 1]], 1), te)
            h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.uout(torch.cat([h, skips[0]], 1), te)
        corr = self.head(F.silu(h)).float().clamp(-8, 8)
        return ctx["chat"].float() * torch.exp(corr)

    @torch.no_grad()
    def sample(self, b, ctx=None, lam=None, generator=None):
        """Integer count samples [B,8,H,W]: Poisson draws from the rate (Chandra's own photon noise)."""
        if lam is None:
            ctx = ctx or self.context(b)
            lam = self.rate(ctx)
        c = torch.poisson(lam, generator=generator)
        return c * (b["xt"] > 0).unsqueeze(1)


def gen_loss(model, ctx, b, mask):
    """Poisson NLL (nats per photon, without the log c! term) of the target counts in mask [B,H,W]."""
    ct = b["ct"]
    lam = model.rate(ctx).clamp_min(1e-8)
    m = mask.unsqueeze(1).float()
    return ((lam - ct * torch.log(lam)) * m).sum() / (ct * m).sum().clamp_min(1)


def motion_loss(ctx, b, mask_inner, sigma=1.0, full=0.5):
    """Leave-one-out Poisson NLL (nats per photon) of each context epoch's own counts, in its own frame.

    The prediction for epoch j comes from the other context epochs moved into j's frame by the relative
    displacement d_i - d_j (exact for smooth fields up to second order), weighted 1 / (1 + |dt_i - dt_j|).
    The scored pixels and photons are fixed by the data (j's own coverage inside the crop margin), so no
    motion can choose easier pixels. Where the moved context covers less than `full` of its expected
    exposure, the prediction blends towards the crop's mean rate, which scores worse; this is what keeps
    the motion from pushing the context out of the crop (run 1 did, with the earlier loss)."""
    disp = ctx["disp"]
    c, x, g, live, dt = b["c"], b["x"], b["g"], b["live"], b["dt"]
    B, N = b["valid"].shape
    S = x.shape[-1]
    valid = b["valid"].float()
    tot, ph = 0.0, 0.0
    for j in range(N):
        if not b["valid"][:, j].any():
            continue
        w = valid / (1 + (dt - dt[:, j:j + 1]).abs())
        w = w.clone()
        w[:, j] = 0
        if not (w.sum(1) > 0).any():
            continue
        rel = (disp - disp[:, j:j + 1]).flatten(0, 1)
        cw = warp(c.flatten(0, 1), rel).view(B, N, NB, S, S)
        xw = warp(x.unsqueeze(2).flatten(0, 1), rel).view(B, N, S, S)
        rate, den = rate_baseline(cw, xw, g, w, sigma)
        mean = (rate * den).sum((2, 3), keepdim=True) / den.sum((2, 3), keepdim=True).clamp_min(1e-6)
        expect = (w * live).sum(1).view(B, 1, 1, 1).clamp_min(1e-6)
        cs = (den / expect / full).clamp(0, 1)
        rate = cs * rate + (1 - cs) * mean + 1e-3 * mean + 1e-12
        xj = x[:, j]
        mu = (rate * xj.unsqueeze(1) * g[:, j].view(B, NB, 1, 1)).clamp_min(1e-6)
        ok = mask_inner & (xj > 0.3 * live[:, j].view(B, 1, 1)) & b["valid"][:, j].view(B, 1, 1)
        ok &= (w.sum(1) > 0).view(B, 1, 1)
        m = ok.unsqueeze(1).float()
        tot = tot + ((mu - c[:, j] * torch.log(mu)) * m).sum()
        ph = ph + (c[:, j] * m).sum()
    if isinstance(ph, float) or ph.item() == 0:
        return torch.zeros((), device=x.device)
    return tot / ph


def smooth_penalty(v8, a8):
    d = lambda t: (t[..., 1:, :] - t[..., :-1, :]).abs().mean() + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
    return d(v8) + d(a8)
