"""Figure builders: data in, matplotlib Figure out.

They never touch pyplot or a GUI, so the same code serves the tkinter tabs (FigureCanvasTkAgg),
PNG export from the command line and notebooks:

    fig = reflections_figure([ds], "Fo", "Fc", where="g < 1.3")
    fig.savefig("fo_fc.png", dpi=150)
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from ..core.datasets import Dataset
from ..ops.plotdata import (PlotError, Series, frame_series, profile_series, reflection_series)
from .style import MARKERS, look

Limits = Optional[Tuple[Optional[float], Optional[float]]]
DIAGONAL_PAIRS = {("Fo", "Fc"), ("Io", "Ic"), ("Fo", "Fc")}


def _plain(axis) -> None:
    fmt = ScalarFormatter(useMathText=False)
    fmt.set_useOffset(False)
    axis.set_major_formatter(fmt)


def series_figure(series: Sequence[Series], *, theme: str = "light", title: str = "",
                  xlim: Limits = None, ylim: Limits = None, logx: bool = False, logy: bool = False,
                  size: Tuple[float, float] = (7.0, 4.8), figure: Optional[Figure] = None) -> Figure:
    """Draw one or more series on a single axes. Pass `figure` to redraw into an existing one (GUI)."""
    if not series:
        raise PlotError("nothing to plot")
    lk = look(theme)
    fig = figure if figure is not None else Figure(figsize=size, dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    ax = fig.add_subplot(111)
    ax.set_facecolor(lk.surface)

    for i, s in enumerate(series):
        colour, marker = lk.series[i % len(lk.series)], MARKERS[i % len(MARKERS)]
        many = len(s.x) > 400
        if s.kind == "reflections" and many:                       # dense cloud: small translucent dots
            ax.plot(s.x, s.y, linestyle="", marker=".", markersize=4, alpha=0.55, color=colour,
                    markeredgewidth=0, label=s.description())
        elif s.kind == "reflections" and len(s.x) > 60:
            ax.plot(s.x, s.y, linestyle="", marker=marker, markersize=3.5, alpha=0.8, color=colour,
                    markeredgewidth=0, label=s.description())
        else:                                                    # few points: line + visible markers
            ax.plot(s.x, s.y, linestyle="-", linewidth=1.6, marker=marker, markersize=5, color=colour,
                    markeredgecolor=lk.surface, markeredgewidth=0.8, label=s.description())
        if s.point_labels and len(s.x) <= 40:
            for x, y, text in zip(s.x, s.y, s.point_labels):
                ax.annotate(text, (x, y), textcoords="offset points", xytext=(4, 5), fontsize=7, color=lk.ink2)

    first = series[0]
    if first.kind == "reflections" and any((s.xname, s.yname) in DIAGONAL_PAIRS for s in series):
        lo = min(float(np.nanmin(np.concatenate([s.x, s.y]))) for s in series)
        hi = max(float(np.nanmax(np.concatenate([s.x, s.y]))) for s in series)
        ax.plot([lo, hi], [lo, hi], color=lk.axis, linewidth=1, zorder=0)

    xnames = list(dict.fromkeys(s.xlabel for s in series))
    ynames = list(dict.fromkeys(s.ylabel for s in series))
    ax.set_xlabel(" / ".join(xnames), color=lk.ink)
    ax.set_ylabel(" / ".join(ynames), color=lk.ink)
    if title or len(series) == 1:
        ax.set_title(title or series[0].description(), color=lk.ink, fontsize=10, loc="left")
    if len(series) > 1:
        leg = ax.legend(frameon=False, fontsize=8, loc="best")
        for t in leg.get_texts():
            t.set_color(lk.ink2)

    ax.set_xscale("log" if logx else "linear")
    ax.set_yscale("log" if logy else "linear")
    if not logx:
        _plain(ax.xaxis)
    if not logy:
        _plain(ax.yaxis)
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(True, color=lk.grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=lk.ink2, labelsize=8)
    for name, spine in ax.spines.items():
        spine.set_color(lk.axis)
        spine.set_visible(name in ("left", "bottom"))
    fig.set_layout_engine("tight")                 # re-run on every draw, so GUI resizing keeps working
    return fig


def frames_figure(datasets: Sequence[Dataset], x: str = "zone_id", y: str = "scale", **style) -> Figure:
    """Frame table: one line per block (scale, thickness, orientation angles, R factors ...)."""
    return series_figure([frame_series(ds, x, y) for ds in datasets], **style)


def reflections_figure(datasets: Sequence[Dataset], x: str = "Fo", y: str = "Fc", where: str = "", bin: int = 1,
                       **style) -> Figure:
    """Reflection table: y against x, optionally filtered ('g 0 1.3', 'DSg > 0.0025') and binned."""
    return series_figure([reflection_series(ds, x, y, where, bin) for ds in datasets], **style)


def profile_figure(dataset: Dataset, hkl: Tuple[int, int, int], x: str = "Sg", y: str = "Io",
                   zone: Optional[int] = None, **style) -> Figure:
    """Rocking-curve-like profile of one reflection over the frames it appears on."""
    return series_figure([profile_series(dataset, hkl, x, y, zone)], **style)
