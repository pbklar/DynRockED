"""R factors and observed-reflection counts for the whole block and for each frame."""
import pandas as pd

from ..core.datasets import Dataset
from ..core.stats import NAN, OBS_SIGMA, r_all, r_factors

NAN3 = (NAN, NAN, NAN)


def _block_stats(r: pd.DataFrame) -> dict:
    stats = {"Nall": len(r)}
    if "Fo" not in r:                                  # calculated intensities only (rocking-curve simulator)
        return stats
    has_fc = "Fc" in r
    if "Fsigma" in r:
        stats["Nobs"] = int((r["Fo_over_sigma"] >= OBS_SIGMA).sum())
        stats["Robs"], stats["Rall"], stats["wRall"] = (
            r_factors(r["Fo"], r["Fc"], r["Fsigma"]) if has_fc else NAN3)
    else:
        stats["Rall"] = r_all(r["Fo"], r["Fc"]) if has_fc else NAN
    return stats


def update_r_factors(ds: Dataset) -> Dataset:
    out = ds.copy()
    r = out.reflections
    if r is None or r.empty:
        return out
    out.meta.stats.update(_block_stats(r))

    if out.frames is not None and "zone_id" in r:
        indices = r.groupby("zone_id").indices
        rows = []
        for zid in out.frames["zone_id"]:
            idx = indices.get(zid)
            rows.append(_block_stats(r.iloc[idx]) if idx is not None else {"Nall": 0, "Nobs": 0})
        stats = pd.DataFrame(rows, index=out.frames.index)
        for col in ("Robs", "Rall", "wRall", "Nobs", "Nall"):
            out.frames[col] = stats[col] if col in stats else (0 if col.startswith("N") else NAN)
    return out
