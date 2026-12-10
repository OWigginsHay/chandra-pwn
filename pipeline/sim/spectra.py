"""Photon spectra turned into shares of the 8 model energy bands.

Every share includes the telescope's on-axis response shape and absorption by interstellar gas
(column density nh, in units of 1e22 atoms per cm^2). The slow loss of soft response over the
mission is not included here: observe.py applies it per epoch, because it depends on the date.

Shapes are approximate. They are meant to give each kind of emission the right colour, not to
replace Chandra's calibration.
"""
from __future__ import annotations

import numpy as np

from pipeline.ml.epochs import EDGES

E = np.geomspace(0.3, 10.0, 3000)  # keV
DE = np.gradient(E)
BAND_KEV = EDGES / 1000.0
BAND_MID = np.sqrt(BAND_KEV[:-1] * BAND_KEV[1:])
_band = np.digitize(E, BAND_KEV) - 1

# Rough ACIS on-axis effective area shape (peak 1), without the contamination layer.
_AE = [0.3, 0.5, 0.7, 1.0, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
_AA = [0.15, 0.45, 0.75, 0.95, 1.0, 0.95, 0.82, 0.9, 0.85, 0.75, 0.65, 0.5, 0.4, 0.25, 0.08]
AREA = np.interp(E, _AE, _AA)

# Emission lines of young remnants: energy keV, temperature where the line is strongest keV.
LINES = {
    "O": (0.65, 0.25), "Fe-L": (0.95, 0.7), "Ne": (1.02, 0.45), "Mg": (1.35, 0.65),
    "Si": (1.86, 1.0), "S": (2.45, 1.5), "Ar": (3.12, 2.0), "Ca": (3.9, 2.6), "Fe-K": (6.65, 4.0),
}
# Ejecta mixes: line strength relative to the continuum, per element.
MIXES = {
    "si": dict(Si=6, S=4, Ar=1.5, Ca=1.2, Mg=1.0, O=0.5, **{"Fe-L": 0.5, "Fe-K": 0.4}),
    "fe": dict(Si=1.5, S=1.0, Ar=0.5, Ca=0.5, Mg=0.5, O=0.3, **{"Fe-L": 5, "Fe-K": 4}),
    "o": dict(O=6, Ne=4, Mg=2, Si=1, S=0.5, **{"Fe-L": 1.0}),
    "ism": dict(O=1, Ne=1, Mg=0.8, Si=1, S=0.6, **{"Fe-L": 1.2, "Fe-K": 0.3}),
}


def absorb(nh: float) -> np.ndarray:
    return np.exp(-nh * 2.2 * E ** -2.5)


def to_bands(spec: np.ndarray, nh: float) -> np.ndarray:
    """Shares of detected photons in the 8 bands (sum 1)."""
    f = spec * AREA * absorb(nh) * DE
    out = np.bincount(_band[(_band >= 0) & (_band < 8)], f[(_band >= 0) & (_band < 8)], minlength=8)
    return out / max(out.sum(), 1e-30)


def power_law(gamma: float) -> np.ndarray:
    """Synchrotron: photons per keV falling as E^-gamma. Older, cooled electrons give larger gamma."""
    return E ** -gamma


def thermal(kt: float, mix: str = "ism") -> np.ndarray:
    """Hot plasma: continuum E^-1 exp(-E/kT) plus lines, each strongest near its own temperature."""
    cont = E ** -1.0 * np.exp(-E / kt)
    s = cont.copy()
    for el, amp in MIXES[mix].items():
        e0, kpk = LINES[el]
        strength = amp * np.exp(-np.log(kt / kpk) ** 2 / (2 * 0.6 ** 2))
        c0 = e0 ** -1.0 * np.exp(-e0 / kt)
        w = 0.03 * e0
        s += strength * c0 * 0.15 * e0 * np.exp(-0.5 * ((E - e0) / w) ** 2) / (w * np.sqrt(2 * np.pi))
    return s


class Tables:
    """Band shares on a grid, so per-point spectra cost a lookup. Built once per simulated field."""

    GAMMAS = np.linspace(1.0, 3.6, 53)
    KTS = np.geomspace(0.15, 8.0, 48)

    def __init__(self, nh: float):
        self.nh = nh
        self.pl = np.array([to_bands(power_law(g), nh) for g in self.GAMMAS])
        self.th = {m: np.array([to_bands(thermal(k, m), nh) for k in self.KTS]) for m in MIXES}

    def power_law(self, gamma) -> np.ndarray:
        g = np.clip(np.asarray(gamma, float), self.GAMMAS[0], self.GAMMAS[-1])
        x = np.interp(g, self.GAMMAS, np.arange(len(self.GAMMAS)))
        return _lerp(self.pl, x)

    def thermal(self, kt, mix: str = "ism") -> np.ndarray:
        k = np.clip(np.log(np.asarray(kt, float)), np.log(self.KTS[0]), np.log(self.KTS[-1]))
        x = np.interp(k, np.log(self.KTS), np.arange(len(self.KTS)))
        return _lerp(self.th[mix], x)


def _lerp(tab: np.ndarray, x) -> np.ndarray:
    x = np.asarray(x, float)
    i = np.clip(np.floor(x).astype(int), 0, len(tab) - 2)
    f = (x - i)[..., None]
    if np.ndim(x) == 0:
        return tab[i] * (1 - f) + tab[i + 1] * f
    out = tab[i + 1] - tab[i]  # one gather fewer and in-place arithmetic: per-point spectra are big
    out *= f
    out += tab[i]
    return out


# ACIS contamination, measured from the real Crab and Vela sets (pipeline.sim.calibrate.load): both
# spectra are steady, so the drift of each band's share of counts against 2001-2002 is the filter's
# absorption. tau0 is the fitted depth at 0.67 keV by year; _CONTAM_K is each band's depth per unit
# tau0 (Vela 2022 and Crab 2025, averaged; band 1, 0.7-1 keV, sits on the fluorine/oxygen edges).
_CONTAM_YR = np.array([1999.5, 2001.0, 2002.0, 2003.6, 2006.0, 2009.5, 2010.7, 2012.0, 2013.6, 2014.1,
                       2015.3, 2016.3, 2018.0, 2020.0, 2022.4, 2025.0, 2030.0])
_CONTAM_T0 = np.array([0.0, 0.0, 0.05, 0.16, 0.27, 0.36, 0.45, 0.49, 0.65, 0.71, 0.95, 1.18, 1.6, 2.0,
                       2.5, 2.7, 3.0])
_CONTAM_K = np.array([1.36, 0.92, 0.40, 0.145, 0.036, 0.0, 0.0, 0.0])


def soft_gain(year: float, bi: bool = False) -> np.ndarray:
    """Per-band response relative to launch: a contamination layer builds up on the ACIS filter and
    absorbs soft photons. By 2025 the 0.5-0.7 keV band keeps ~3% of its launch response (measured).
    Back-illuminated chips start more soft-sensitive."""
    tau0 = float(np.interp(year, _CONTAM_YR, _CONTAM_T0))
    g = np.exp(-tau0 * _CONTAM_K)
    if bi:
        g = g * np.array([1.6, 1.35, 1.15, 1.05, 1.0, 1.0, 0.95, 0.9])
    return g
