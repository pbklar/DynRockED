"""Numbers behind the plots: which columns, which rows, sorting and binning.

No matplotlib here, so the data preparation is testable and usable without the plotting package.
Every function returns a `Series`; dynrocked.plotting only draws them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.datasets import Dataset
from ..core.stats import r_all, safe_ratio
from .filtering import to_query
from .frame_check import frame_label

R_FACTOR = "R-factor"                      # pseudo column for y: R factor per bin (needs Fo and Fc)
ALIASES = {"zoneid": "zone_id", "zone": "zone_id", "frame id": "zone_id", "virtual frame id": "zone_id",
           "image": "zone_id", "frame": "zone_id", "rocking-curve point": "zone_id"}
USE_FOR_CALC = "useforcalc"            # PETS2 image-list flag: 0 = image excluded from all calculations
PETS2_DIFFERENCES = {"dalpha": ("alpha", "alphaorig"),      # plot-only columns of PETS2 image lists: how far
                     "dbeta": ("beta", "betaorig")}         # the refined angles moved from the original ones
ZONE_LABELS = {"pets2": "Image", "rprof": "Frame", "rocking": "Rocking-curve point"}


def column_label(column: str, geometry=None, fmt=None) -> str:
    """Name shown for a column. zone_id is a 'Virtual Frame ID' (continuous rotation) or 'Frame ID' (precession)
    in JANA jobs and cif_pets files; the image number of a PETS2 job, the frame of a PETS2 profile, and the point
    of a simulated rocking curve."""
    if column == "zone_id":
        return ZONE_LABELS.get(fmt) or frame_label(geometry)
    return column


class PlotError(ValueError):
    """The requested plot cannot be made (unknown column, nothing left after filtering, ...)."""


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    label: str                              # legend entry, e.g. 'Block 1'
    xname: str
    yname: str
    n: int                                  # rows that went into the series
    rall: Optional[float] = None            # overall R of the selected reflections (Fo/Fc present)
    point_labels: Optional[List[str]] = None
    kind: str = "reflections"               # 'frames' | 'reflections' | 'profile'
    xlabel: str = ""                        # axis labels (default: xname / yname)
    ylabel: str = ""
    hidden: int = 0                         # rows left out on purpose (PETS2 images with useforcalc 0)

    def __post_init__(self):
        self.xlabel = self.xlabel or self.xname
        self.ylabel = self.ylabel or self.yname

    def description(self) -> str:
        text = f"{self.label}: {self.n} " + ("frames" if self.kind == "frames" else "reflections")
        if self.rall is not None and self.rall == self.rall:
            text += f", Rall {100 * self.rall:.1f} %"
        if self.hidden:
            text += f" ({self.hidden} with {USE_FOR_CALC} 0 not plotted)"
        return text


def collect_series(blocks: Sequence[Dataset], make, tolerant: bool = False) -> Tuple[List[Series], List[str]]:
    """make(ds) for every block. With `tolerant` a block that cannot be plotted (e.g. no Rall in a cif_pets
    block) is skipped and reported, unless no block works at all. Returns (series, skipped messages)."""
    series: List[Series] = []
    skipped: List[str] = []
    for ds in blocks:
        try:
            series.append(make(ds))
        except PlotError as exc:
            if not tolerant:
                raise
            skipped.append(str(exc))
    if not series and skipped:
        raise PlotError(skipped[0])
    return series, skipped


# ------------------------------------------------------------------ columns
def numeric_columns(df: Optional[pd.DataFrame], exclude: Sequence[str] = ()) -> List[str]:
    if df is None:
        return []
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def frame_table(ds: Dataset) -> Optional[pd.DataFrame]:
    """The frame table for plotting: PETS2 image lists get dalpha = alpha - alphaorig and dbeta = beta - betaorig
    (computed here, after their source columns; the block's own table is not changed)."""
    df = ds.frames
    if df is None or ds.meta.source_format != "pets2":
        return df
    extra = {name: (a, b) for name, (a, b) in PETS2_DIFFERENCES.items()
             if a in df.columns and b in df.columns and name not in df.columns}
    if not extra:
        return df
    df = df.copy()
    for name, (a, b) in extra.items():
        df.insert(df.columns.get_loc(a) + 1, name, df[a].astype(float) - df[b].astype(float))
    return df


def frame_columns(ds: Dataset) -> List[str]:
    return numeric_columns(frame_table(ds))


def reflection_columns(ds: Dataset) -> List[str]:
    return numeric_columns(ds.reflections)


def resolve_column(df: Optional[pd.DataFrame], name: str, what: str = "table") -> str:
    """Column name, tolerant of case and of the old DynRock spelling ('ZoneID')."""
    if df is None:
        raise PlotError(f"the block has no {what}")
    if name in df.columns:
        return name
    lowered = {c.lower(): c for c in df.columns}
    key = ALIASES.get(name.lower(), name).lower()
    if key in lowered:
        return lowered[key]
    raise PlotError(f"no column {name!r} in the {what}; available: {', '.join(numeric_columns(df))}")


def _label(ds: Dataset) -> str:
    return f"Block {ds.block_id}" if ds.block_id is not None else (ds.meta.origin.name if ds.meta.origin else "data")


def _finite(*arrays) -> np.ndarray:
    ok = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        ok &= np.isfinite(a)
    return ok


# ------------------------------------------------------------------ frames
def frame_series(ds: Dataset, x: str, y: str) -> Series:
    """Frame table column y against column x (e.g. zone_id vs scale), in table order."""
    if ds.frames is None or not len(ds.frames):
        raise PlotError(f"{_label(ds)} has no frames")
    frames = frame_table(ds)
    xc, yc = resolve_column(frames, x, "frame table"), resolve_column(frames, y, "frame table")
    xv, yv = frames[xc].to_numpy(float), frames[yc].to_numpy(float)
    ok = _finite(xv, yv)
    g, fmt = ds.meta.geometry, ds.meta.source_format
    hidden = 0
    if fmt == "pets2" and USE_FOR_CALC in frames.columns and USE_FOR_CALC not in (xc, yc):
        used = frames[USE_FOR_CALC].to_numpy(float) != 0             # PETS2 ignores these images
        hidden = int((ok & ~used).sum())
        ok &= used
    if not ok.any():
        raise PlotError(f"{_label(ds)}: {xc} / {yc} contain no values"
                        + (f" ({hidden} images with {USE_FOR_CALC} 0 are not plotted)" if hidden else ""))
    return Series(xv[ok], yv[ok], _label(ds), xc, yc, int(ok.sum()), kind="frames",
                  xlabel=column_label(xc, g, fmt), ylabel=column_label(yc, g, fmt), hidden=hidden)


# ------------------------------------------------------------------ reflections
def select_reflections(ds: Dataset, where: str = "") -> pd.DataFrame:
    if ds.reflections is None or not len(ds.reflections):
        raise PlotError(f"{_label(ds)} has no reflections")
    if not where.strip():
        return ds.reflections
    try:
        return ds.reflections.query(to_query(where))
    except Exception as exc:
        raise PlotError(f"invalid filter {where!r}: {exc}") from exc


def reflection_series(ds: Dataset, x: str, y: str, where: str = "", bin: int = 1) -> Series:
    """Reflection column y against x, sorted by x. `y='R-factor'` gives the R factor per bin
    (per reflection for bin=1: (Fo-Fc)/Fo). bin>1 averages consecutive groups of `bin` reflections
    after sorting; a last incomplete group is dropped."""
    if bin < 1:
        raise PlotError("bin must be at least 1")
    df = select_reflections(ds, where)
    xc = resolve_column(df, x, "reflection table")
    want_r = y == R_FACTOR
    yc = "Fo" if want_r else resolve_column(df, y, "reflection table")
    if want_r and not {"Fo", "Fc"} <= set(df.columns):
        raise PlotError(f"{_label(ds)} has no Fo and Fc; an R-factor plot needs both")
    cols = [xc, yc] + (["Fc"] if want_r else [])
    work = df[list(dict.fromkeys(cols))].replace([np.inf, -np.inf], np.nan).dropna()
    if work.empty:
        raise PlotError(f"{_label(ds)}: no reflections left with values for {', '.join(cols)}")
    work = work.sort_values(xc, kind="stable")
    xv = work[xc].to_numpy(float)
    yv = work[yc].to_numpy(float)
    fc = work["Fc"].to_numpy(float) if want_r else None

    rall = None
    if {"Fo", "Fc"} <= set(work.columns):
        rall = r_all(work["Fo"], work["Fc"])
    elif {"Fo", "Fc"} <= set(df.columns):
        both = df[["Fo", "Fc"]].dropna()
        rall = r_all(both["Fo"], both["Fc"]) if len(both) else None

    if bin > 1:
        nbins = len(xv) // bin
        if nbins == 0:
            raise PlotError(f"bin {bin} is larger than the {len(xv)} reflections selected")
        cut = nbins * bin
        xb = xv[:cut].reshape(nbins, bin).mean(axis=1)
        if want_r:
            fo_b, fc_b = yv[:cut].reshape(nbins, bin), fc[:cut].reshape(nbins, bin)
            yb = safe_ratio(np.abs(fo_b - fc_b).sum(axis=1), np.abs(fo_b).sum(axis=1))
        else:
            yb = yv[:cut].reshape(nbins, bin).mean(axis=1)
        xv, yv = xb, yb
    elif want_r:
        yv = safe_ratio(yv - fc, yv)
        ok = np.isfinite(yv)
        xv, yv = xv[ok], yv[ok]
    label = _label(ds) + (f" [{where.strip()}]" if where.strip() else "") + (f" bin {bin}" if bin > 1 else "")
    g, fmt = ds.meta.geometry, ds.meta.source_format
    return Series(xv, yv, label, xc, R_FACTOR if want_r else yc, int(len(work)), rall, kind="reflections",
                  xlabel=column_label(xc, g, fmt), ylabel=R_FACTOR if want_r else column_label(yc, g, fmt))


# ------------------------------------------------------------------ profiles
def parse_hkl(text: str) -> Tuple[int, int, int]:
    parts = text.replace(",", " ").split()
    try:
        if len(parts) != 3:
            raise ValueError
        h, k, l = (int(p) for p in parts)
    except ValueError:
        raise PlotError(f"hkl must be three integers like '4 2 0', got {text!r}") from None
    return h, k, l


def hkl_list(ds: Dataset, zone: Optional[int] = None) -> List[Tuple[int, int, int]]:
    """Sorted unique (h, k, l) of the block, optionally only those on one frame."""
    if ds.reflections is None:
        return []
    df = ds.reflections if zone is None else ds.reflections[ds.reflections["zone_id"] == zone]
    return sorted(set(map(tuple, df[["h", "k", "l"]].drop_duplicates().to_numpy(int).tolist())))


def next_hkl(ds: Dataset, current: Optional[Tuple[int, int, int]], zone: Optional[int] = None):
    """The hkl after `current` in the sorted list (wraps around); the first one if `current` is unknown."""
    items = hkl_list(ds, zone)
    if not items:
        return None
    if current in items:
        return items[(items.index(current) + 1) % len(items)]
    return items[0]


def most_measured_hkl(ds: Dataset) -> Optional[Tuple[int, int, int]]:
    """The reflection that appears on most frames: the best default for a profile plot."""
    if ds.reflections is None or ds.reflections.empty:
        return None
    sizes = ds.reflections.groupby(["h", "k", "l"]).size()
    h, k, l = sizes.idxmax()
    return int(h), int(k), int(l)


def profile_series(ds: Dataset, hkl: Tuple[int, int, int], x: str = "Sg", y: str = "Io",
                   zone: Optional[int] = None) -> Series:
    """All measurements of one reflection (one per frame it appears on), sorted by x."""
    if ds.reflections is None:
        raise PlotError(f"{_label(ds)} has no reflections")
    r = ds.reflections
    xc, yc = resolve_column(r, x, "reflection table"), resolve_column(r, y, "reflection table")
    sel = r[(r["h"] == hkl[0]) & (r["k"] == hkl[1]) & (r["l"] == hkl[2])]
    if zone is not None:
        sel = sel[sel["zone_id"] == zone]
    sel = sel[[xc, yc, "zone_id"]].replace([np.inf, -np.inf], np.nan).dropna().sort_values(xc, kind="stable")
    if sel.empty:
        raise PlotError(f"{_label(ds)}: reflection {hkl[0]} {hkl[1]} {hkl[2]} has no values for {xc} / {yc}"
                        + ("" if zone is None else f" on frame {zone}"))
    s = Series(sel[xc].to_numpy(float), sel[yc].to_numpy(float), f"{_label(ds)}  hkl {hkl[0]} {hkl[1]} {hkl[2]}  {yc}",
               xc, yc, len(sel), point_labels=[str(int(z)) for z in sel["zone_id"]], kind="profile",
               xlabel=column_label(xc, ds.meta.geometry, ds.meta.source_format),
               ylabel=column_label(yc, ds.meta.geometry, ds.meta.source_format))
    return s
