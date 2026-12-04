"""Figures for PETS2 jobs: statistics of the tracked snapshots of a data reduction, and the completeness of
combined data sets by resolution shell."""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence

import numpy as np
from matplotlib.figure import Figure

from .misc import _axes, _figure
from .style import MARKERS, look

# the Tk canvas starts tiny before the window is laid out: the tight layout then cannot fit and says so
warnings.filterwarnings("ignore", message="Tight layout not applied")


def tracker_figure(numbers: Sequence[int], completeness: Sequence[Optional[float]],
                   rint_obs: Sequence[Optional[float]], *, theme: str = "light", size=(6.0, 2.6),
                   figure=None) -> Figure:
    """Completeness (left axis) and Rint(obs) (right axis) of the total line of every snapshot."""
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax1,) = _axes(fig, lk)
    ax2 = ax1.twinx()
    ax2.tick_params(colors=lk.ink2, labelsize=8)
    for name, s in ax2.spines.items():
        s.set_color(lk.axis)
        s.set_visible(name == "right")
    x = np.asarray(numbers, dtype=float)
    as_array = lambda v: np.array([np.nan if a is None else a for a in v], dtype=float)
    comp, rint = as_array(completeness), as_array(rint_obs)
    lines = []
    for ax, y, colour, label in ((ax1, comp, lk.series[0], "completeness"), (ax2, rint, lk.series[1], "Rint(obs) (%)")):
        ok = np.isfinite(y)
        lines += ax.plot(x[ok], y[ok], "-o", color=colour, markersize=4, linewidth=1.4, label=label)
        ax.set_ylabel(label, color=colour, fontsize=9)
    if not np.isfinite(comp).any() and not np.isfinite(rint).any():
        ax1.text(0.5, 0.5, "no statistics yet (finalize the integration in PETS2)" if len(x) else "no snapshots yet",
                 transform=ax1.transAxes, ha="center", va="center", color=lk.ink2, fontsize=9)
    ax1.set_xlabel("snapshot", color=lk.ink, fontsize=9)
    if len(x):
        ax1.set_xlim(x.min() - 0.5, x.max() + 0.5)
        step = max(1, int(np.ceil(len(x) / 15)))
        ax1.set_xticks(x[::step])
    fig.set_layout_engine("tight")              # re-applied when the Tk canvas resizes the figure
    return fig


def completeness_figure(edges: Sequence[float], combined: Sequence[float], single: Dict[str, Sequence[float]],
                        *, theme: str = "light", size=(7.0, 3.6), figure=None) -> Figure:
    """Completeness per resolution shell (x = outer d* of the shell): the combined data (thick) and each data
    set alone (thin)."""
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax,) = _axes(fig, lk)
    x = np.asarray(edges, dtype=float)
    for i, (label, values) in enumerate(single.items()):
        c = lk.series[(i + 1) % len(lk.series)]
        ax.plot(x, values, marker=MARKERS[(i // len(lk.series)) % len(MARKERS)], markersize=3, linewidth=1.0,
                color=c, alpha=0.8, label=label)
    ax.plot(x, combined, "-o", color=lk.series[0], linewidth=2.4, markersize=5, label="combined", zorder=5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("d* of the shell (1/Å)", color=lk.ink)
    ax.set_ylabel("completeness", color=lk.ink)
    leg = ax.legend(fontsize=8, frameon=False, ncol=2 if len(single) > 6 else 1, loc="best")
    for t in leg.get_texts():
        t.set_color(lk.ink2)
    fig.set_layout_engine("tight")              # re-applied when the Tk canvas resizes the figure
    return fig
