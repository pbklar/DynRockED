"""Rocking-curve figures: an overview grid of profiles and a detailed plot of one reflection."""
from __future__ import annotations

from typing import Optional, Tuple

from matplotlib.figure import Figure

from ..ops.rocking import RockingCurves
from .style import look


def _style_axes(ax, lk, ticks: bool = True) -> None:
    ax.set_facecolor(lk.surface)
    for name, spine in ax.spines.items():
        spine.set_color(lk.axis)
        spine.set_visible(name in ("left", "bottom"))
    if ticks:
        ax.tick_params(colors=lk.ink2, labelsize=8)
        ax.grid(True, color=lk.grid, linewidth=0.8)
        ax.set_axisbelow(True)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def rocking_overview_figure(rc: RockingCurves, size: int = 4, *, theme: str = "light",
                            figure: Optional[Figure] = None) -> Figure:
    """size x size small plots; the reflections are spread evenly over the list sorted by |Sg|."""
    lk = look(theme)
    fig = figure if figure is not None else Figure(figsize=(1.9 * size, 1.7 * size), dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    order = rc.by_abs_sg()
    cells = size * size
    for n in range(cells):
        ax = fig.add_subplot(size, size, n + 1)
        hkl = order[int(n / (cells - 1) * (len(order) - 1))] if cells > 1 else order[0]
        sg, intensity = rc.profile(hkl)
        ax.plot(sg, intensity, color=lk.series[0], linewidth=1.4)
        row = rc.table.iloc[rc.index(hkl)]
        ax.text(0.04, 0.96, f"{hkl[0]} {hkl[1]} {hkl[2]}\ng {row.g:.3f}\nSg {row.Sg:.3f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color=lk.ink)
        _style_axes(ax, lk, ticks=False)
    fig.set_layout_engine("tight")
    return fig


def rocking_detail_figure(rc: RockingCurves, hkl: Tuple[int, int, int], *, theme: str = "light",
                          figure: Optional[Figure] = None) -> Figure:
    """Profile of one reflection with its geometry on the original frame; the dashed line is the Sg of
    the original frame."""
    lk = look(theme)
    fig = figure if figure is not None else Figure(figsize=(6.5, 4.5), dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    ax = fig.add_subplot(111)
    sg, intensity = rc.profile(hkl)
    row = rc.table.iloc[rc.index(hkl)]
    ax.axvline(row.Sg, color=lk.axis, linestyle="--", linewidth=1)
    ax.plot(sg, intensity, color=lk.series[0], linewidth=1.8, marker="o", markersize=3,
            markeredgecolor=lk.surface, markeredgewidth=0.5)
    ax.set_xlabel("Sg (1/Å)", color=lk.ink)
    ax.set_ylabel("I", color=lk.ink)
    ax.set_title(f"Rocking curve {hkl[0]} {hkl[1]} {hkl[2]}  (block {rc.job.block}, frame {rc.job.frame})",
                 color=lk.ink, fontsize=10, loc="left")
    label = (f"g {row.g:.3f}\nd2x {row.d2x:.3f}\nazimuth {row.azimuth:.0f}\nSg {row.Sg:.3f}\n"
             f"RSg {row.RSg:.3f}\nDSg {row.DSg:.3f}")
    ax.text(0.02, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=8, color=lk.ink2)
    _style_axes(ax, lk)
    fig.set_layout_engine("tight")
    return fig
