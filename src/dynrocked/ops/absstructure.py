"""Absolute structure from two dynamical refinements (e.g. a structure and its inverted twin).

Z score of Klar et al., Nat. Chem. 15, 848-855 (2023), Methods, 'Absolute structure determination':
k of N reflections are fitted better by refinement 1 (|Io - Ic| smaller); z = (k - N/2) / (sqrt(N)/2), and
p = Phi(z) is the probability that refinement 1 has the correct enantiomorph.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def prepare(m83: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Table with Io, Ic, Isigma, Fo, Fc, DeltaI, DeltaF and block of an m83 (amplitudes recomputed from the
    intensities: the amplitudes in the m83 file have limited precision)."""
    frames = []
    for block, df in sorted(m83.items()):
        t = pd.DataFrame({"h": df["h"], "k": df["k"], "l": df["l"], "Io": df["Io"], "Ic": df["Ic"],
                          "Isigma": df["Isigma"], "block": block})
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t["Fo"] = np.sqrt(t["Io"].clip(lower=0))              # JANA: weak and negative intensities give Fo = 0
    t["Fc"] = np.sqrt(t["Ic"].clip(lower=0))
    t["DeltaI"] = t["Io"] - t["Ic"]
    t["DeltaF"] = t["Fo"] - t["Fc"]
    return t


def compatible(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same reflections and same measured intensities in the same order."""
    return len(a) == len(b) and bool(np.all(a["h"].to_numpy() == b["h"].to_numpy())
                                     and np.all(a["k"].to_numpy() == b["k"].to_numpy())
                                     and np.all(a["l"].to_numpy() == b["l"].to_numpy())
                                     and np.all(a["Io"].to_numpy() == b["Io"].to_numpy()))


def _phi(z: float) -> float:
    return 0.5 + 0.5 * math.erf(z / math.sqrt(2))


@dataclass
class ZResult:
    block: object                  # block id or 'comb.'
    n: int
    k: int
    z: float
    p: float
    r_all_1: float
    r_all_2: float
    w: Optional[float] = None      # weighted variant only


def z_score(df1: pd.DataFrame, df2: pd.DataFrame, select=None) -> tuple:
    """(z, p, N, k) from the number of reflections that refinement 1 fits better."""
    d1 = df1["DeltaI"] if select is None else df1["DeltaI"][select]
    d2 = df2["DeltaI"] if select is None else df2["DeltaI"][select]
    n = len(d1)
    if n == 0:
        return float("nan"), float("nan"), 0, 0
    k = int(np.count_nonzero(np.abs(d1.to_numpy()) < np.abs(d2.to_numpy())))
    z = (k - n / 2) / (math.sqrt(n) / 2)
    return z, _phi(z), n, k


def weighted_z_score(df1: pd.DataFrame, df2: pd.DataFrame, select=None) -> tuple:
    """Variant that takes sigma(Io) into account (work in progress in the original; use with care)."""
    s1, s2 = (df1, df2) if select is None else (df1[select], df2[select])
    n = len(s1)
    if n == 0:
        return float("nan"), float("nan"), 0, 0, float("nan")
    d_by_2s = (s1["DeltaI"] - s2["DeltaI"]).abs() / (2 * s1["Isigma"])
    w = float(sum(0.5 - 0.5 * math.erf(v / math.sqrt(2)) for v in d_by_2s))
    k = int(np.count_nonzero(np.abs(s1["DeltaI"].to_numpy()) < np.abs(s2["DeltaI"].to_numpy())))
    z = (k - n / 2) / (math.sqrt(n - w) / 2)
    return z, _phi(z), n, k, w


def r_all(df: pd.DataFrame, select=None) -> float:
    d = df if select is None else df[select]
    if len(d) == 0:
        return float("nan")
    return float(np.abs(d["DeltaF"]).sum() / np.abs(d["Fo"]).sum())


def compare(m83_1: Dict[int, pd.DataFrame], m83_2: Dict[int, pd.DataFrame], weighted: bool = False) -> List[ZResult]:
    """Per data block, and combined for multi-block refinements."""
    a, b = prepare(m83_1), prepare(m83_2)
    if not compatible(a, b):
        raise ValueError("the two m83 files are not compatible (different reflections or intensities)")
    results = []
    blocks = sorted(set(a["block"]))
    for block in blocks:
        sel = (a["block"] == block).to_numpy()
        results.append(_result(block, a, b, sel, weighted))
    if len(blocks) > 1:
        results.append(_result("comb.", a, b, None, weighted))
    return results


def _result(label, a, b, sel, weighted) -> ZResult:
    if weighted:
        z, p, n, k, w = weighted_z_score(a, b, sel)
    else:
        (z, p, n, k), w = z_score(a, b, sel), None
    return ZResult(label, n, k, z, p, r_all(a, sel), r_all(b, sel), w)
