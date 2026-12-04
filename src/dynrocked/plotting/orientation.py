"""Overlay of a*, b*, c* of many crystals: 3D view and equal-area (pole figure) view.

Preferred orientation shows as clusters: if the crystals lie on the grid in a preferred way, one axis
(or a few) of all crystals points into the same region."""
from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.figure import Figure

from ..ops.orientation import OrientationSet, equal_area_projection
from .style import look

AXIS_NAMES = ("a*", "b*", "c*")
VIEWS = ("both", "3d", "stereo")


def _sphere_wire(ax, lk) -> None:
    u = np.linspace(0, 2 * np.pi, 49)
    v = np.linspace(0, np.pi, 25)
    for lat in np.linspace(0.2, np.pi - 0.2, 5):
        ax.plot(np.sin(lat) * np.cos(u), np.sin(lat) * np.sin(u), np.full_like(u, np.cos(lat)),
                color=lk.grid, linewidth=0.6)
    for lon in np.linspace(0, np.pi, 6, endpoint=False):
        ax.plot(np.cos(lon) * np.sin(v), np.sin(lon) * np.sin(v), np.cos(v), color=lk.grid, linewidth=0.6)


def _style3d(ax, lk) -> None:
    ax.set_facecolor(lk.surface)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(lk.surface)
        axis.pane.set_edgecolor(lk.grid)
        axis._axinfo["grid"]["color"] = lk.grid
    ax.tick_params(colors=lk.ink2, labelsize=7)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-1.05, 1.05)
    ax.set_xlabel("x (tilt axis)", color=lk.ink2, fontsize=8)
    ax.set_ylabel("y", color=lk.ink2, fontsize=8)
    ax.set_zlabel("z (beam)", color=lk.ink2, fontsize=8)


def draw_3d(ax, orientations: OrientationSet, lk, show_names: bool) -> None:
    _sphere_wire(ax, lk)
    for k in range(3):                                          # laboratory axes through the origin
        a, b = np.zeros(3), np.zeros(3)
        a[k], b[k] = -1.0, 1.0
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=lk.axis, linewidth=1.0)
    n = len(orientations.names)
    alpha = 0.9 if n <= 5 else max(0.25, 4.5 / n)
    for i in range(3):
        colour = lk.series[i]
        for vec in orientations.axes[:, i, :]:
            ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=colour, linewidth=1.6 if n <= 5 else 0.9,
                    alpha=alpha)
        ax.scatter(*orientations.axes[:, i, :].T, color=colour, s=14, depthshade=False, alpha=min(1.0, alpha + 0.1),
                   label=AXIS_NAMES[i])
    if show_names:
        for name, vecs in zip(orientations.names, orientations.axes):
            ax.text(*(vecs[2] * 1.08), name, color=lk.ink2, fontsize=7)
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=lk.ink2)


def draw_stereo(ax, orientations: OrientationSet, lk, axial: bool, show_names: bool) -> None:
    ax.set_facecolor(lk.surface)
    r = np.sqrt(2.0)
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(r * np.cos(t), r * np.sin(t), color=lk.axis, linewidth=1)
    for tilt in (30, 60):                                      # circles at 30 and 60 degrees from the beam
        rad = 2 * np.sin(np.radians(tilt) / 2)
        ax.plot(rad * np.cos(t), rad * np.sin(t), color=lk.grid, linewidth=0.7)
    ax.plot([-r, r], [0, 0], color=lk.grid, linewidth=0.7)
    ax.plot([0, 0], [-r, r], color=lk.grid, linewidth=0.7)
    for i in range(3):
        pts = equal_area_projection(orientations.axes[:, i, :], axial)
        n = len(pts)
        ax.scatter(pts[:, 0], pts[:, 1], color=lk.series[i], s=26 if n <= 30 else 14, alpha=0.85 if n <= 30 else 0.55,
                   edgecolor=lk.surface, linewidth=0.5, label=AXIS_NAMES[i])
        if show_names and i == 2:
            for name, p in zip(orientations.names, pts):
                ax.annotate(name, p, textcoords="offset points", xytext=(4, 3), fontsize=6, color=lk.ink2)
    ax.set_aspect("equal")
    ax.set_xlim(-r * 1.08, r * 1.08)
    ax.set_ylim(-r * 1.08, r * 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(r * 1.04, 0, "x", color=lk.ink2, fontsize=8, va="center")
    ax.text(0, r * 1.05, "y", color=lk.ink2, fontsize=8, ha="center")
    ax.set_title("equal-area projection, z (beam) at the centre" + ("; axes are lines" if axial else ""),
                 color=lk.ink2, fontsize=8)
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=lk.ink2)


def orientation_figure(orientations: OrientationSet, *, view: str = "both", axial: bool = True, theme: str = "light",
                       title: str = "", figure: Optional[Figure] = None, size=(11.0, 5.2)) -> Figure:
    """a*, b*, c* of all data sets as unit vectors. view: '3d', 'stereo' or 'both'."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    lk = look(theme)
    fig = figure if figure is not None else Figure(figsize=size, dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    n = len(orientations.names)
    names = n <= 8
    panels = 2 if view == "both" else 1
    pos = 1
    if view in ("both", "3d"):
        ax = fig.add_subplot(1, panels, pos, projection="3d")
        _style3d(ax, lk)
        draw_3d(ax, orientations, lk, names)
        pos += 1
    if view in ("both", "stereo"):
        ax = fig.add_subplot(1, panels, pos)
        draw_stereo(ax, orientations, lk, axial, names)
    ref = "stored orientation (alpha = beta = 0)" if orientations.reference == "zero" else "middle frame"
    fig.suptitle(title or f"{n} crystal{'s' if n != 1 else ''}: a*, b*, c* in the laboratory frame, {ref}",
                 color=lk.ink, fontsize=10)
    return fig
