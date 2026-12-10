"""How a pulsar wind nebula's size and power change with age, from closed-form fits.

Source: Olmi & Bucciantini 2023 (2301.12903), equations 1-3 and 9-12, which use Bandiera et al. 2023.
Units: cgs inside; ages in years, radii in pc at the interface.

  spin_down(t)    L(t) = L0 (1 + t / tau0)^(-(n+1)/(n-1)), braking index n
  t_ch            SNR characteristic time Esn^-1/2 Mej^5/6 rho^-1/3 (eq 3); reverse shock reaches the
                  centre at about 2.4 t_ch
  r_pwn(t)        nebula radius in free expansion, fit valid until reverberation (eq 10)
  t_begrev        when the reverse shock first hits the nebula (eq 11)
  r_ts(t)         termination-shock radius: wind ram pressure L / (4 pi c r^2) equals the nebula
                  pressure, which the thin-shell energy equation d(4 pi P R^4)/dt = L R gives (eq 4).
                  Equatorial radius 0.825 r0 for a sin^2 wind (Porth et al. 2013 appendix A).
  standoff        bow-shock standoff distance d0 = sqrt(L / (4 pi c rho v^2)) (eq 12)

Run this file to check the formulas against the numbers quoted in the papers.
"""
from __future__ import annotations

import numpy as np

C = 2.998e10
MSUN = 1.989e33
PC = 3.086e18
YR = 3.156e7
MP = 1.673e-24
MU = 1.4  # mass per hydrogen atom, with helium

# Eq 10 coefficients (c_l, a, b) for braking index n.
_FIT = np.array([[1.8, 0.86310, 0.78492, 0.76490],
                 [2.33, 0.9517, 0.73014, 0.71979],
                 [3.0, 1.0329, 0.66355, 0.65937],
                 [4.1, 1.1334, 0.59129, 0.59210]])


def spin_down(t_yr, L0, tau0_yr, n=3.0):
    return L0 * (1 + np.asarray(t_yr, float) / tau0_yr) ** (-(n + 1) / (n - 1))


def t_ch(Esn=1e51, Mej_msun=6.0, n_ism=1.0):
    """Years."""
    return Esn ** -0.5 * (Mej_msun * MSUN) ** (5 / 6) * (MU * MP * n_ism) ** (-1 / 3) / YR


def r_ch(Mej_msun=6.0, n_ism=1.0):
    """pc."""
    return (Mej_msun * MSUN) ** (1 / 3) * (MU * MP * n_ism) ** (-1 / 3) / PC


def r_pwn(t_yr, L0, tau0_yr, n=3.0, Esn=1e51, Mej_msun=6.0, n_ism=1.0):
    """Nebula radius (pc) in free expansion, flat ejecta core (eq 10)."""
    cl, a, b = (np.interp(n, _FIT[:, 0], _FIT[:, k]) for k in (1, 2, 3))
    tc = t_ch(Esn, Mej_msun, n_ism)
    V0tau0 = 1.91 * (L0 * tau0_yr * YR / Esn) ** 0.2 * (tau0_yr / tc) * r_ch(Mej_msun, n_ism)
    x = np.asarray(t_yr, float) / tau0_yr
    return V0tau0 * (1 + (cl * x) ** b) ** (1 / b) / (1 + (0.82 * x) ** -a) ** (6 / (5 * a))


def r_pwn_early(t_yr, L0, Esn=1e51, Mej_msun=6.0, omega=9.0):
    """Eq 9 with delta = 0: constant power, t << tau0. pc."""
    vt = np.sqrt(2 * 5 * (omega - 5) * Esn / (3 * (omega - 3) * Mej_msun * MSUN))
    A = 5 * (omega - 5) * Esn / (2 * np.pi * omega * vt ** 5)
    t = np.asarray(t_yr, float) * YR
    return (3 * 125 / (9 * 11) * L0 * t ** 6 / (4 * np.pi * A)) ** 0.2 / PC


def t_begrev(L0, tau0_yr, Esn=1e51, Mej_msun=6.0, n_ism=1.0):
    """Years (eq 11, valid for tau0 << t_ch)."""
    lam = np.log10(L0 * tau0_yr * YR / Esn)
    f = 2.4102 * (1 - np.exp(-0.1494 + 1.1606 * lam)) / (1 + np.exp(1.6831 + 0.6805 * lam))
    return f * t_ch(Esn, Mej_msun, n_ism)


def r_ts(t_yr, L0, tau0_yr, n=3.0, Esn=1e51, Mej_msun=6.0, n_ism=1.0, steps=400):
    """Equatorial termination-shock radius (pc) at age t. Nebula pressure from the thin-shell energy
    equation: 4 pi P R^4 = integral of L R dt (adiabatic, no radiative losses)."""
    tt = np.geomspace(1e-3 * t_yr, t_yr, steps)
    L = spin_down(tt, L0, tau0_yr, n)
    R = r_pwn(tt, L0, tau0_yr, n, Esn, Mej_msun, n_ism) * PC
    f = L * R
    E4 = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(tt)) * YR + f[0] * tt[0] * YR / 2.2  # R ~ t^1.2 before tt[0]
    P = E4 / (4 * np.pi * R[-1] ** 4)
    return 0.825 * np.sqrt(L[-1] / (4 * np.pi * C * P)) / PC


def standoff(L, n_ism, v_kms):
    """Bow-shock standoff distance, pc."""
    return np.sqrt(L / (4 * np.pi * C * MU * MP * n_ism * (v_kms * 1e5) ** 2)) / PC


def sample(rng, stage="young", tries=200):
    """Draw a physically consistent young nebula: SN, pulsar and age. stage 'young' is free expansion
    (age < t_begrev); 'old' is after the reverse shock arrives (1-3 t_begrev). Returns a dict, or None
    if no draw gives a pulsar with Edot in 10^35.5 - 10^38.7 erg/s (the Crab is 10^38.66)."""
    for _ in range(tries):
        Esn = 10 ** np.clip(rng.normal(51.0, 0.2), 50.5, 51.6)
        Mej = rng.uniform(3.0, 15.0)
        n_ism = 10 ** rng.uniform(-1.5, 0.3)
        n = rng.uniform(2.0, 3.0)
        tau0 = 10 ** rng.uniform(2.3, 3.7)
        L0 = 10 ** rng.uniform(37.3, 39.8)
        tb = t_begrev(L0, tau0, Esn, Mej, n_ism)
        if not np.isfinite(tb) or tb < 300:
            continue
        lo, hi = (max(50.0, 0.03 * tb), 0.95 * tb) if stage == "young" else (tb, 3 * tb)
        age = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        L = float(spin_down(age, L0, tau0, n))
        if not 10 ** 35.5 <= L <= 10 ** 38.7:
            continue
        d = dict(Esn=Esn, Mej=Mej, n_ism=n_ism, n_brake=n, tau0=tau0, L0=L0, age=age, Edot=L,
                 t_ch=float(t_ch(Esn, Mej, n_ism)), t_begrev=float(tb), stage=stage)
        if stage == "young":
            d["R_pwn_pc"] = float(r_pwn(age, L0, tau0, n, Esn, Mej, n_ism))
            d["R_ts_pc"] = float(r_ts(age, L0, tau0, n, Esn, Mej, n_ism))
        return d
    return None


if __name__ == "__main__":
    ok = True

    def check(name, val, lo, hi):
        global ok
        good = lo <= val <= hi
        ok &= good
        print(f"{'ok ' if good else 'BAD'} {name}: {val:.4g} (want {lo:g}-{hi:g})")

    # Paper: Esn 1e51, n_ism 1, Mej 6 Msun -> implosion (2.4 t_ch) about 5000 yr; 2x mass -> 1.8x time.
    check("t_implo, 6 Msun (yr)", 2.4 * t_ch(1e51, 6, 1), 4000, 6000)
    check("t_ch ratio for 2x mass", t_ch(1e51, 12, 1) / t_ch(1e51, 6, 1), 1.75, 1.82)
    # Eq 9 and eq 10 should agree while t << tau0.
    L0, tau0 = 1e39, 3000.0
    check("eq10 / eq9 at t = 0.05 tau0", r_pwn(150, L0, tau0, 3, 1e51, 6, 1) / r_pwn_early(150, L0, 1e51, 6), 0.8, 1.25)
    # Crab-like: Mej 9, L(970 yr) = 4.6e38 with n = 2.33, tau0 = 700 yr: radius ~1.5-2.5 pc, R_ts / R ~ 0.06-0.12.
    L0c = 4.6e38 * (1 + 970 / 700) ** ((2.33 + 1) / (2.33 - 1))
    R = r_pwn(970, L0c, 700, 2.33, 1e51, 9, 1)
    check("Crab-like R_pwn (pc)", R, 1.3, 3.0)
    check("Crab-like R_ts / R_pwn", r_ts(970, L0c, 700, 2.33, 1e51, 9, 1) / R, 0.05, 0.13)
    # Reverberation begins at 1-2 t_ch for typical systems (lambda_E ~ -2 to -4).
    check("t_begrev / t_ch at L0 tau0 = 1e48 erg", t_begrev(1e48 / (1000 * YR), 1000, 1e51, 6, 1) / t_ch(1e51, 6, 1), 1.0, 2.0)
    # Standoff scales as L^1/2 n^-1/2 v^-1 (eq 12). L = 1e36, n = 1, v = 200 km/s gives 5.3e16 cm.
    check("standoff scaling L x4, v x2", standoff(4e36, 1.0, 400) / standoff(1e36, 1.0, 200), 0.999, 1.001)
    check("standoff, L36 n1 v200 (1e16 cm)", standoff(1e36, 1.0, 200) * PC / 1e16, 5.0, 5.6)
    rng = np.random.default_rng(0)
    s = [sample(rng) for _ in range(300)]
    s = [x for x in s if x]
    check("sample success share", len(s) / 300, 0.8, 1.0)
    rat = np.array([x["R_ts_pc"] / x["R_pwn_pc"] for x in s])
    print("samples: age %d-%d yr, Edot 1e%.1f-1e%.1f, R_pwn %.2f-%.2f pc, R_ts/R_pwn median %.3f" % (
        min(x["age"] for x in s), max(x["age"] for x in s), np.log10(min(x["Edot"] for x in s)),
        np.log10(max(x["Edot"] for x in s)), min(x["R_pwn_pc"] for x in s), max(x["R_pwn_pc"] for x in s), np.median(rat)))
    print("all ok" if ok else "SOME CHECKS FAILED")
