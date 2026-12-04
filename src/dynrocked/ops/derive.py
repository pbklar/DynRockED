"""Fill derived reflection columns (Fo from Io or vice versa, ratios, differences).

Only columns that are missing are created; values read from a file are never overwritten.
"""
import numpy as np

from ..core.datasets import Dataset
from ..core.stats import f_to_intensity, intensity_to_f, safe_ratio


def complete_columns(ds: Dataset) -> Dataset:
    out = ds.copy()
    r = out.reflections
    if r is None or r.empty:
        return out
    has = lambda *names: all(n in r for n in names)

    if not has("Fo", "Fsigma") and has("Io", "Isigma"):
        r["Fo"], r["Fsigma"] = intensity_to_f(r["Io"], r["Isigma"])
    elif not has("Io", "Isigma") and has("Fo", "Fsigma"):
        r["Io"], r["Isigma"] = f_to_intensity(r["Fo"], r["Fsigma"])
    if "Ic" in r and "Fc" not in r:
        r["Fc"] = np.sqrt(r["Ic"].clip(lower=0))
    elif "Fc" in r and "Ic" not in r:
        r["Ic"] = r["Fc"] ** 2

    def add(name, values):
        if name not in r:
            r[name] = values

    if has("Io", "Isigma"):
        add("Io_over_sigma", safe_ratio(r["Io"], r["Isigma"]))
    if has("Fo", "Fsigma"):
        add("Fo_over_sigma", safe_ratio(r["Fo"], r["Fsigma"]))
    if has("Io", "Ic"):
        add("DeltaI", r["Io"] - r["Ic"])
        if "Isigma" in r:
            add("DI_over_sigma", safe_ratio(r["DeltaI"], r["Isigma"]))
    if has("Fo", "Fc"):
        add("DeltaF", r["Fo"] - r["Fc"])
        if "Fsigma" in r:
            add("DF_over_sigma", safe_ratio(r["DeltaF"], r["Fsigma"]))
        if "Fweight" in r:
            add("wDF", r["Fweight"] * r["DeltaF"])
    return out
