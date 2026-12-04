"""R factors and F <-> I conversion: one implementation each (replaces 3 copies in DynRock)."""
from typing import NamedTuple

import numpy as np

NAN = float("nan")
OBS_SIGMA = 6.0          # reflection counts as observed if Fo > 6*sigma(Fo)  (i.e. I > 3 sigma)
INSTABILITY = 0.01


class RFactors(NamedTuple):
    Robs: float
    Rall: float
    wRall: float


def intensity_to_f(io, isigma):
    """Fo, sigma(Fo) from Io, sigma(Io). Negative Io gives Fo = 0."""
    io = np.asarray(io, dtype=float)
    isigma = np.asarray(isigma, dtype=float)
    fo = np.where(io >= 0, np.sqrt(np.abs(io)), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fsigma = np.where(io != 0, 0.5 * isigma / np.sqrt(np.abs(io)), 0.5 * isigma)
    return fo, fsigma


def f_to_intensity(fo, fsigma):
    fo = np.asarray(fo, dtype=float)
    return fo ** 2, 2 * fo * np.asarray(fsigma, dtype=float)


def safe_ratio(num, den):
    """num/den with NaN wherever den is 0 or NaN."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((den != 0) & ~np.isnan(den), num / den, np.nan)


def r_factors(fo, fc, fsigma, instability=INSTABILITY) -> RFactors:
    """Robs, Rall, wRall for arrays of structure factors."""
    fo, fc, fsigma = (np.asarray(a, dtype=float) for a in (fo, fc, fsigma))
    if not (len(fo) == len(fc) == len(fsigma)):
        return RFactors(NAN, NAN, NAN)
    diff = np.abs(fo - fc)
    absfo = np.abs(fo)
    obs = fo > OBS_SIGMA * fsigma
    var = fsigma ** 2 + (instability * fo) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(var != 0, 1.0 / var, 0.0)
    w = np.nan_to_num(w)

    def ratio(n, d):
        return float(n / d) if d > 0 else NAN

    return RFactors(
        Robs=ratio(diff[obs].sum(), absfo[obs].sum()),
        Rall=ratio(diff.sum(), absfo.sum()),
        wRall=(lambda r: float(np.sqrt(r)) if r == r else NAN)(
            ratio(np.abs(w * (fo - fc) ** 2).sum(), np.abs(w * fo ** 2).sum())))


def r_all(obs, calc) -> float:
    """Plain R = sum|obs-calc| / sum|obs| (works for F or F^2)."""
    obs, calc = np.asarray(obs, dtype=float), np.asarray(calc, dtype=float)
    den = np.abs(obs).sum()
    return float(np.abs(obs - calc).sum() / den) if den else NAN


def mean_and_su(values):
    """(mean, sample standard deviation)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1))
