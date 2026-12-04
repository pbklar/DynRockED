"""Figures of the PETS2 distortion model: ideal vs distorted shapes, displacement field, and the interactive
slider panel (works inside a Tk canvas as well as in a standalone matplotlib window)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider

from ..ops.distortions import (HARMONICS, MDESC, POWERS, SHAPES, TABLE1, TIES, DistortionModel, model_from_values,
                               shape_geometry)
from .style import look

AXIS_MARGIN = 200.0          # half-width reserved for the largest primary-beam offset (px)
KIND_NAME = {"rad": "radial", "tan": "tangential"}
SYMBOL = {"rad": r"\rho", "tan": r"\tau"}
PHASE_SYMBOL = {"rad": r"\phi_{r", "tan": r"\phi_{t"}
ROW_Y = {0: 0.58, 1: 0.44, 2: 0.30}
BLOCK_X = {"rad": 0.04, "tan": 0.53}
COL, SW = 0.105, 0.085


def draw(ax_rings, ax_field, model: DistortionModel, rmax: float, k: float, shape: str, lk=None) -> None:
    """Ideal (grey) and distorted (coloured) shape, and the displacement field, on a frame centred on the primary beam."""
    lk = lk or look("light")
    cx, cy = model.centre
    dx, dy = model.diff_shift
    px, py = cx + dx, cy + dy                                  # primary beam: centre of the pattern
    cmap = colormaps["viridis"]
    curves, as_points = shape_geometry(shape, rmax)
    half = 1.1 * rmax + AXIS_MARGIN
    for ax in (ax_rings, ax_field):
        ax.cla()
        ax.set_facecolor(lk.surface)
        ax.tick_params(colors=lk.ink2, labelsize=8)
        for s in ax.spines.values():
            s.set_color(lk.axis)

    for i, (x, y) in enumerate(curves):
        _, _, ux, uy = model.distort(dx + x, dy + y, 1.0)     # evaluated relative to the distortion centre
        xd, yd = px + x + k * ux, py + y + k * uy
        if as_points:
            ax_rings.scatter(px + x, py + y, s=3, color=lk.axis, zorder=1)
            ax_rings.scatter(xd, yd, s=5, color=lk.series[0], zorder=2)
        else:
            ax_rings.plot(px + x, py + y, color=lk.axis, lw=0.8, ls="--")
            ax_rings.plot(xd, yd, color=cmap(i / max(len(curves) - 1, 1)), lw=1.8)
    ax_rings.plot(cx, cy, "+", ms=12, color=lk.ink, label="distortion centre")
    ax_rings.plot(px, py, "x", ms=8, color=lk.series[7], label="primary beam")
    ax_rings.set_aspect("equal")
    ax_rings.set_xlim(-half, half)
    ax_rings.set_ylim(-half, half)
    ax_rings.set_xlabel("x (px, detector)", color=lk.ink2)
    ax_rings.set_ylabel("y (px, detector)", color=lk.ink2)
    ax_rings.set_title(f"{shape}: grey = ideal, colour = distorted x{k:g}", color=lk.ink, fontsize=9)
    leg = ax_rings.legend(loc="lower left", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(lk.ink2)

    spacing = rmax / 8
    g = np.arange(-rmax, rmax + spacing / 2, spacing)
    X, Y = np.meshgrid(g, g)
    inside = X ** 2 + Y ** 2 <= rmax ** 2
    x, y = X[inside], Y[inside]
    _, _, ux, uy = model.distort(dx + x, dy + y, 1.0)
    U, V = k * ux, k * uy
    ax_field.quiver(px + x, py + y, U, V, angles="xy", scale_units="xy", scale=1, color=lk.series[7], width=0.004)
    ax_field.plot(cx, cy, "+", ms=12, color=lk.ink)
    ax_field.plot(px, py, "x", ms=8, color=lk.series[7])
    ax_field.set_aspect("equal")
    ax_field.set_xlim(-half, half)
    ax_field.set_ylim(-half, half)
    max_disp = float(np.hypot(U, V).max()) if U.size else 0.0
    ax_field.set_title(f"Displacement field x{k:g} (max {max_disp:.2f} px)", color=lk.ink, fontsize=9)
    ax_field.set_xlabel("x (px, detector)", color=lk.ink2)


def distortion_figure(model: DistortionModel, *, rmax: float = 400.0, exaggeration: float = 5.0,
                      shape: str = "rings", theme: str = "light", title: str = "",
                      figure: Optional[Figure] = None) -> Figure:
    lk = look(theme)
    fig = figure if figure is not None else Figure(figsize=(12, 6), dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    ax_r, ax_f = fig.subplots(1, 2)
    draw(ax_r, ax_f, model, rmax, exaggeration, shape, lk)
    if title:
        fig.suptitle(title, color=lk.ink, fontsize=10)
    fig.set_layout_engine("constrained")
    return fig


class DistortionExplorer:
    """Slider panel (fig_controls) that drives the plots in fig_plot. Both figures can be pyplot figures (standalone
    window) or plain Figure objects inside a GUI. Keep a reference to the object: widgets are garbage collected."""

    def __init__(self, fig_plot: Figure, fig_controls: Figure, source: DistortionModel, shape: str = "rings",
                 exaggeration: float = 5.0, rmax: float = 400.0, theme: str = "light", title: str = ""):
        self.source, self.fig_p, self.fig_c, self.lk = source, fig_plot, fig_controls, look(theme)
        lk = self.lk
        unit = "%" if source.units == "percent" else "px"
        fig_plot.set_facecolor(lk.surface)
        fig_controls.set_facecolor(lk.surface)
        if title:
            fig_plot.suptitle(title, color=lk.ink, fontsize=10)
        self.ax_r = fig_plot.add_axes([0.06, 0.12, 0.40, 0.76])
        self.ax_f = fig_plot.add_axes([0.56, 0.12, 0.40, 0.76])
        fig_controls.suptitle("Controls", fontweight="bold", color=lk.ink, fontsize=10)
        self.S: Dict[str, Slider] = {}
        self._busy = False

        general = [("exag", "exaggeration x  (1 = none)", 1.0, 20.0, exaggeration, 0.5),
                   ("rmax", "max radius (px)", 100.0, 800.0, rmax, 10.0),
                   ("cx", "distortion centre x (px)", -200.0, 200.0, source.centre[0], 0.5),
                   ("cy", "distortion centre y (px)", -200.0, 200.0, source.centre[1], 0.5),
                   ("px", "primary beam x (px)", -200.0, 200.0, source.centre[0] + source.diff_shift[0], 0.5),
                   ("py", "primary beam y (px)", -200.0, 200.0, source.centre[1] + source.diff_shift[1], 0.5)]
        for j, (key, label, lo, hi, init, step) in enumerate(general):
            self._add(key, 0.03 + j * 0.16, 0.78, 0.13, label, lo, hi, float(init), step)

        for kind in ("rad", "tan"):
            x0 = BLOCK_X[kind]
            coeffs = source.rho if kind == "rad" else source.tau
            phases = source.phi_r if kind == "rad" else source.phi_t
            sym, psym = SYMBOL[kind], PHASE_SYMBOL[kind]
            self._text(x0, 0.73, f"{KIND_NAME[kind].upper()} COMPONENT", 10, bold=True)
            for i, m in enumerate(POWERS):
                self._text(x0 + i * COL, 0.67, f"m = {m}  ({MDESC[m]})", 8, bold=True)
            self._text(x0 + 3 * COL, 0.67, "phase", 8, bold=True)
            for n in HARMONICS:
                y = ROW_Y[n]
                self._text(x0 - 0.035, y + 0.01, f"n = {n}", 9, bold=True)
                for i, m in enumerate(POWERS):
                    lo = -2.0 if n == 0 else 0.0           # n = 1, 2: the sign is expressed by the phase
                    self._add(f"{kind}_{n}_{m}", x0 + i * COL, y, SW, rf"${sym}_{{{n}{m}}}$ amplitude ({unit})",
                              lo, 2.0, float(coeffs[n, i]), 0.001)
                    name = TABLE1.get((kind, n, m))
                    if name:
                        self._text(x0 + i * COL, y - 0.045, name, 8, bold=True, color=lk.series[7])
                label = rf"${psym}{n}}}$ phase (deg)" + ("  (no effect)" if n == 0 else "")
                ps = self._add(f"{kind}_phi_{n}", x0 + 3 * COL, y, SW, label, 0.0, 360.0, float(phases[n]), 0.1)
                if n == 0:
                    self._deactivate(ps)

        self.ax_shape = fig_controls.add_axes([0.02, 0.88, 0.12, 0.09], facecolor=lk.surface)
        self.shape_radio = RadioButtons(self.ax_shape, SHAPES, active=SHAPES.index(shape))
        self.ax_tie = fig_controls.add_axes([0.17, 0.89, 0.22, 0.07], facecolor=lk.surface)
        self.tie_checks = CheckButtons(self.ax_tie, ["tie elliptical (tan n=2, m=1)", "tie parabolic (tan n=1, m=2)"],
                                       [True, True])
        for txt in list(self.tie_checks.labels) + list(self.shape_radio.labels):
            txt.set_fontsize(8)
            txt.set_color(lk.ink)
        self.ax_reset = fig_controls.add_axes([0.42, 0.90, 0.12, 0.05])
        self.reset_btn = Button(self.ax_reset, "Reset to neutral", color=lk.grid, hovercolor=lk.axis)
        self.reset_btn.label.set_color(lk.ink)
        self._text(0.02, 0.10,
                   "n = periodicity of the angular term cos[n(phi - phi_n)];   m = power of r.   Rows: harmonic n.   "
                   "Columns: power m, then phase.\nNames in red: Table 1 of Brazda et al. (2022).\n"
                   "Ties (Table 1): tangential elliptical = radial elliptical, phase -45 deg; tangential parabolic = "
                   "radial parabolic / 3, phase -90 deg.\nTies work in both directions: the slider you move is the master.\n"
                   "Centre and primary beam are detector coordinates; the centre only changes the distortion.\n"
                   "Amplitudes for n = 1, 2 are non-negative; a sign is expressed by a phase shift of 180/n deg.\n"
                   "Sg (precession) terms from the file are kept but not applied.", 8, color=lk.ink2)

        for key, s in self.S.items():
            s.on_changed(self._handler(key))
        self.shape_radio.on_clicked(lambda _label: self.refresh())
        self.tie_checks.on_clicked(self._tie_toggled)
        self.reset_btn.on_clicked(self.reset)
        self.refresh()

    # ------------------------------------------------------------------ construction helpers
    def _text(self, x, y, text, size, bold=False, color=None):
        self.fig_c.text(x, y, text, fontsize=size, fontweight="bold" if bold else "normal", color=color or self.lk.ink,
                        va="bottom")

    def _add(self, key, x, y, w, label, lo, hi, init, step):
        ax = self.fig_c.add_axes([x, y, w, 0.02], facecolor=self.lk.grid)
        s = Slider(ax, "", min(lo, init), max(hi, init), valinit=init, valstep=step, color=self.lk.series[0])
        s.valtext.set_color(self.lk.ink2)
        self.fig_c.text(x, y + 0.03, label, fontsize=7, va="bottom", color=self.lk.ink2)
        self.S[key] = s
        return s

    def _deactivate(self, slider):
        try:
            slider.set_active(False)
        except AttributeError:
            pass
        slider.valtext.set_color(self.lk.axis)

    # ------------------------------------------------------------------ behaviour
    def values(self) -> dict:
        return {key: s.val for key, s in self.S.items()}

    def model(self) -> DistortionModel:
        return model_from_values(self.values(), self.source)

    def _sync_ties(self, changed=None):
        S = self.S
        for tie, on in zip(TIES, self.tie_checks.get_status()):
            if not on:
                continue
            if changed == tie["tan_amp"]:
                S[tie["rad_amp"]].set_val(S[tie["tan_amp"]].val / tie["amp_scale"])
            elif changed in (None, tie["rad_amp"]):
                S[tie["tan_amp"]].set_val(S[tie["rad_amp"]].val * tie["amp_scale"])
            if changed == tie["tan_phase"]:
                S[tie["rad_phase"]].set_val((S[tie["tan_phase"]].val - tie["phase_offset"]) % 360.0)
            elif changed in (None, tie["rad_phase"]):
                S[tie["tan_phase"]].set_val((S[tie["rad_phase"]].val + tie["phase_offset"]) % 360.0)

    def refresh(self, _event=None):
        v = self.values()
        draw(self.ax_r, self.ax_f, model_from_values(v, self.source), v["rmax"], v["exag"],
             self.shape_radio.value_selected, self.lk)
        self.fig_p.canvas.draw_idle()
        self.fig_c.canvas.draw_idle()

    def _handler(self, key):
        def handler(_value):
            if self._busy:
                return
            self._busy = True
            try:
                self._sync_ties(key)
            finally:
                self._busy = False
            self.refresh()
        return handler

    def _tie_toggled(self, _label):
        if self._busy:
            return
        self._busy = True
        try:
            self._sync_ties(None)
        finally:
            self._busy = False
        self.refresh()

    def reset(self, _event=None):
        self._busy = True
        try:
            for key, s in self.S.items():
                if key != "rmax":                          # keep the chosen ring radius
                    s.set_val(1.0 if key == "exag" else 0.0)
        finally:
            self._busy = False
        self.refresh()
