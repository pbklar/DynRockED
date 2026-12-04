"""Post-refinement statistics of a JANA refinement: R factors after merging symmetry-equivalent reflections
(MRobs, MRall, MwRall), blockwise R factors, and completeness / I/sigma by resolution shell.

Ports DynRock-era M83_RRR.py, M83_completeness.py and M83_stats.py (the latter was an unfinished fragment:
the shell statistics are written from its description 'completeness, I/sigma etc. as a function of resolution').
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..io.m50 import M50
from .symmetry import dstar, equivalent_key, possible_unique, reciprocal_matrices, systematic_absences, unpack

OBS_SIGMA = 3.0                 # 'observed': I > 3 sigma(I)


def m83_table(m83: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """All blocks of an m83 as one table with a 'block' column."""
    frames = []
    for block, df in sorted(m83.items()):
        part = df.copy()
        part["block"] = block
        frames.append(part)
    if not frames:
        raise ValueError("the m83 file holds no reflections")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------- R factors
@dataclass
class RSet:
    n_all: int
    n_obs: int
    robs: float
    rall: float
    wrall: float


def jana_r_factors(df: pd.DataFrame) -> RSet:
    """R factors as JANA reports them for the unmerged (P1) list: obs = Fo > 6 sigma(Fo)."""
    obs = df["Fo"] > 6 * df["Fsigma"]
    fo, fc = df["Fo"], df["Fc"]
    robs = (fo[obs] - fc[obs]).abs().sum() / fo[obs].abs().sum() if obs.any() else float("nan")
    rall = (fo - fc).abs().sum() / fo.abs().sum()
    wrall = float(np.sqrt((df["wDF"] ** 2).sum() / ((df["Fweight"] * fo) ** 2).sum()))
    return RSet(len(df), int(obs.sum()), float(robs), float(rall), wrall)


def merge_equivalents(df: pd.DataFrame, mats, instability: float = 0.01, unit_weight: bool = False) -> pd.DataFrame:
    """Average Io and Ic of symmetry-equivalent reflections (sigma(I) = sqrt(sum sigma^2)/n) and derive
    amplitudes and weights the way JANA treats strong and weak reflections."""
    key = equivalent_key(df[["h", "k", "l"]].to_numpy(), mats)
    grouped = pd.DataFrame({"key": key, "Io": df["Io"].to_numpy(), "Ic": df["Ic"].to_numpy(),
                            "s2": df["Isigma"].to_numpy() ** 2}).groupby("key", sort=True)
    n = grouped.size()
    out = pd.DataFrame({"n": n, "Io": grouped["Io"].mean(), "Ic": grouped["Ic"].mean(),
                        "Isigma": np.sqrt(grouped["s2"].sum()) / n})
    io, isg = out["Io"].to_numpy(), out["Isigma"].to_numpy()
    strong = (io >= 0.01 * isg) & (io > 0)                 # io = isigma = 0 would divide by zero
    out["Fc"] = np.sqrt(out["Ic"].clip(lower=0))
    out["Fo"] = np.sqrt(np.clip(io, 0, None))
    fsig = np.where(strong, isg / (2 * np.sqrt(np.where(strong, io, 1.0))), 5 * np.sqrt(isg))
    out["Fsigma"] = fsig
    var = fsig ** 2 + instability ** 2 * out["Fo"].to_numpy() ** 2
    out["Fweight"] = 1.0 if unit_weight else np.where(var > 0, 1 / np.sqrt(np.where(var > 0, var, 1.0)), 0.0)
    out["obs"] = io > OBS_SIGMA * isg
    out["hkl_key"] = out.index
    return out.reset_index(drop=True)


@dataclass
class MergedStats:
    p1: RSet
    n_unique_p1: int
    n_duplicates: int
    merged: RSet
    mrobs: float
    mrall: float
    mwrall: float
    blocks: Dict[int, RSet]


def merged_r_factors(m83: Dict[int, pd.DataFrame], m50: M50, instability: float = 0.01,
                     unit_weight: bool = False, friedel: bool = False) -> MergedStats:
    df = m83_table(m83)
    mats = reciprocal_matrices(m50, friedel)
    merged = merge_equivalents(df, mats, instability, unit_weight)
    obs = merged["obs"].to_numpy()
    fo, fc, w = merged["Fo"].to_numpy(), merged["Fc"].to_numpy(), merged["Fweight"].to_numpy()
    mrobs = np.abs(fo[obs] - fc[obs]).sum() / np.abs(fo[obs]).sum() if obs.any() else float("nan")
    mrall = np.abs(fo - fc).sum() / np.abs(fo).sum()
    mwrall = float(np.sqrt(((w * (fo - fc)) ** 2).sum() / ((w * fo) ** 2).sum()))
    n_unique_p1 = len(df[["h", "k", "l"]].drop_duplicates())
    return MergedStats(
        p1=jana_r_factors(df), n_unique_p1=n_unique_p1, n_duplicates=len(df) - n_unique_p1,
        merged=RSet(len(merged), int(obs.sum()), float(mrobs), float(mrall), float(mwrall)),
        mrobs=float(mrobs), mrall=float(mrall), mwrall=mwrall,
        blocks={int(b): jana_r_factors(g) for b, g in df.groupby("block")})


# ---------------------------------------------------------------------------------------- shells
SPACINGS = ("width", "volume")


def shell_edges(limit: float, shells: int, spacing: str = "width") -> np.ndarray:
    """Edges in d* of `shells` resolution shells up to `limit`: equal width in d*, or equal volume of
    reciprocal space (about the same number of possible reflections per shell, as PETS2 uses)."""
    if shells < 1:
        raise ValueError("at least one shell is needed")
    if spacing not in SPACINGS:
        raise ValueError(f"spacing must be one of {SPACINGS}")
    f = np.linspace(0, 1, shells + 1)
    edges = limit * (f if spacing == "width" else np.cbrt(f))
    edges[-1] = limit * (1 + 1e-12)
    return edges


def shell_statistics(df: pd.DataFrame, m50, shells: int = 10, resolution: Optional[float] = None,
                     friedel: bool = False, spacing: str = "width", possible_dstar: Optional[np.ndarray] = None,
                     obs_sigma: float = OBS_SIGMA) -> pd.DataFrame:
    """Completeness, redundancy, <I/sigma> and R_merge in resolution shells (equal width in d* = 1/d, or equal
    volume). The last row 'all' is the overall statistic. `m50` is anything with cell, symmetry and centering:
    an M50 (space group: screws and glides give absences too) or dynrocked.ops.pointgroups.PointSymmetry (Laue class
    and lattice centring, as PETS2 knows them). A 'dstar' column in `df` is used instead of the cell (data sets
    with slightly different cells); `possible_dstar` = d* of the possible unique reflections, if already known.
    n_obs = unique reflections whose merged I/sigma exceeds `obs_sigma`."""
    hkl = df[["h", "k", "l"]].to_numpy()
    ds = df["dstar"].to_numpy(dtype=float) if "dstar" in df else dstar(hkl, m50.cell)
    limit = 1.0 / resolution if resolution else float(ds.max())
    edges = shell_edges(limit, shells, spacing)
    keep = (ds <= limit) & ~systematic_absences(hkl, m50)
    sub = df[keep].copy()
    mats = reciprocal_matrices(m50, friedel)
    sub["key"] = equivalent_key(sub[["h", "k", "l"]].to_numpy(), mats)
    sub["dstar"] = ds[keep]
    sub["i_over_sigma"] = sub["Io"] / sub["Isigma"].replace(0, np.nan)

    if possible_dstar is None:
        possible_dstar = dstar(unpack(possible_unique(m50, limit, friedel)), m50.cell)
    p_ds = np.asarray(possible_dstar, dtype=float)

    def one(lo, hi, label):
        sel = sub[(sub["dstar"] >= lo) & (sub["dstar"] < hi)]
        n_unique = sel["key"].nunique()
        n_possible = int(((p_ds >= lo) & (p_ds < hi)).sum())
        grp = sel.groupby("key")["Io"]
        multi = grp.transform("size") > 1
        mean_i = grp.transform("mean")
        rmerge = (sel["Io"][multi] - mean_i[multi]).abs().sum() / sel["Io"][multi].abs().sum() if multi.any() else np.nan
        merged = sel.groupby("key").agg(i=("Io", "mean"), s2=("Isigma", lambda s: float(np.sum(np.square(s)))),
                                        n=("Io", "size"))
        sig = np.sqrt(merged["s2"]) / merged["n"]
        n_obs = int((merged["i"] > obs_sigma * sig.where(sig > 0, np.inf)).sum())
        return {"shell": label, "d_high": 1 / hi if hi > 0 else np.inf, "d_low": 1 / lo if lo > 0 else np.inf,
                "dstar_low": lo, "dstar_high": min(hi, limit),
                "n_reflections": len(sel), "n_obs": n_obs, "n_unique": n_unique, "n_possible": n_possible,
                "completeness": n_unique / n_possible if n_possible else np.nan,
                "redundancy": len(sel) / n_unique if n_unique else np.nan,
                "mean_i_over_sigma": float(sel["i_over_sigma"].mean()) if len(sel) else np.nan,
                "rmerge": float(rmerge)}

    rows = [one(edges[i], edges[i + 1], str(i + 1)) for i in range(shells)]
    rows.append(one(0.0, edges[-1], "all"))
    return pd.DataFrame(rows)
