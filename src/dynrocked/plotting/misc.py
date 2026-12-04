"""Small figures of the helper tools: form factors (electrons, X-rays, contrast), particle speed, electron range,
thickness batches, smoothing of PETS columns, map value histograms."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from matplotlib.figure import Figure

from ..core.formfactors import scattering_factor, xray_factor
from .style import MARKERS, look


def _axes(fig: Figure, lk, rows: int = 1):
    fig.set_facecolor(lk.surface)
    axs = fig.subplots(rows, 1, squeeze=False)[:, 0]
    for ax in axs:
        ax.set_facecolor(lk.surface)
        ax.grid(True, color=lk.grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=lk.ink2, labelsize=8)
        for name, s in ax.spines.items():
            s.set_color(lk.axis)
            s.set_visible(name in ("left", "bottom"))
    return axs


def _legend(ax, lk):
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(lk.ink2)


def _element_colours(n: int, lk, theme: str):
    """Categorical colours for up to 8 elements, a viridis ramp for more (as on the web page)."""
    if n <= len(lk.series):
        return list(lk.series[:n])
    from matplotlib import colormaps
    lo, hi = (0.2, 1.0) if theme == "dark" else (0.0, 0.85)
    return [colormaps["viridis"](lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def formfactor_figure(elements: Sequence, s_max: float = 2.0, u: float = 0.0, *, radiation: str = "e",
                      theme: str = "light", size=(7.0, 4.6), figure=None) -> Figure:
    """Form factors f(s) of the elements (symbols or atomic numbers): electrons ('e', Peng et al., ITC 4.3.2.2),
    X-rays ('x', ITC 6.1.1.4) or both side by side."""
    from ..core.chemistry import symbol_of
    lk = look(theme)
    fig = _figure(figure, size, lk)
    kinds = {"e": ["e"], "x": ["x"], "both": ["x", "e"]}[radiation]
    axs = fig.subplots(1, len(kinds), squeeze=False)[0]
    s = np.linspace(0, s_max, 201)
    names = [symbol_of(e) if not isinstance(e, str) else e for e in elements]
    colours = _element_colours(len(names), lk, theme)
    for ax, kind in zip(axs, kinds):
        _style_axes(ax, lk)
        for name, colour in zip(names, colours):
            values = scattering_factor(name, s, u) if kind == "e" else xray_factor(name, s)
            ax.plot(s, values, color=colour, linewidth=1.6, label=name)
        ax.set_xlabel("sin(θ)/λ (1/Å)", color=lk.ink)
        ax.set_ylabel("f (Å)" if kind == "e" else "f (electrons)", color=lk.ink)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        title = ("Electrons (Peng et al., ITC 4.3.2.2)" if kind == "e" else "X-rays (ITC 6.1.1.4)")
        ax.set_title(title + (f", U = {u:g} Å²" if u and kind == "e" else ""), color=lk.ink, fontsize=9, loc="left")
    if 1 < len(names) <= 12:
        _legend(axs[-1], lk)
    fig.set_layout_engine("tight")
    return fig


def contrast_figure(a, b, s_max: float = 0.75, *, theme: str = "light", size=(7.0, 3.6), figure=None) -> Figure:
    """f(A)/f(B) for X-rays (solid) and electrons (dashed); dotted line: equal scattering power."""
    from ..core.chemistry import symbol_of
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax,) = _axes(fig, lk)
    s = np.linspace(0, s_max, 201)
    sa, sb = (symbol_of(e) if not isinstance(e, str) else e for e in (a, b))
    ax.plot(s, xray_factor(sa, s) / xray_factor(sb, s), color=lk.series[0], linewidth=1.8, label="X-rays")
    ax.plot(s, scattering_factor(sa, s) / scattering_factor(sb, s), color=lk.series[1], linewidth=1.8,
            linestyle="--", label="electrons")
    ax.axhline(1, color=lk.axis, linewidth=1, linestyle=":")
    ax.set_xlabel("sin(θ)/λ (1/Å)", color=lk.ink)
    ax.set_ylabel(f"f({sa}) / f({sb})", color=lk.ink)
    _legend(ax, lk)
    fig.set_layout_engine("tight")
    return fig


def speed_figure(rest_energy: float, current: Optional[float] = None, *, theme: str = "light", size=(7.0, 3.4),
                 figure=None) -> Figure:
    """v/c against kinetic energy: relativistic (solid) and classical (dashed); the dot marks `current` (keV)."""
    from ..ops.calculators import speed_curve
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax,) = _axes(fig, lk)
    t, rel, cls = speed_curve(rest_energy)
    ax.plot(t, rel, color=lk.series[0], linewidth=1.8, label="relativistic")
    ax.plot(t, np.minimum(cls, 1.5), color=lk.series[1], linewidth=1.6, linestyle="--", label="classical")
    ax.axhline(1, color=lk.axis, linewidth=1, linestyle=":")
    if current is not None and t[0] <= current <= t[-1]:
        pc = np.sqrt(current * (current + 2 * rest_energy))
        ax.plot([current], [pc / (current + rest_energy)], "o", color=lk.ink, markersize=6)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("kinetic energy (keV)", color=lk.ink)
    ax.set_ylabel("v / c", color=lk.ink)
    _legend(ax, lk)
    fig.set_layout_engine("tight")
    return fig


def range_figure(z: float, a: float, density: float, voltages_kv: Sequence[float] = (), *, relativistic: bool = True,
                 theme: str = "light", size=(7.0, 3.4), figure=None) -> Figure:
    """Kanaya-Okayama electron range (um) against the acceleration voltage (10-1000 kV)."""
    from ..core.physics import kanaya_okayama
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax,) = _axes(fig, lk)
    kv = np.logspace(1, 3, 120)
    ax.plot(kv, kanaya_okayama(kv * 1000, z, a, density, relativistic) * 1e6, color=lk.series[0], linewidth=1.8)
    if len(voltages_kv):
        v = np.asarray(voltages_kv, dtype=float)
        ax.plot(v, kanaya_okayama(v * 1000, z, a, density, relativistic) * 1e6, "o", color=lk.ink, markersize=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("acceleration voltage (kV)", color=lk.ink)
    ax.set_ylabel("range (µm)", color=lk.ink)
    fig.set_layout_engine("tight")
    return fig


def _style_axes(ax, lk) -> None:
    ax.set_facecolor(lk.surface)
    ax.grid(True, color=lk.grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=lk.ink2, labelsize=8)
    for name, s in ax.spines.items():
        s.set_color(lk.axis)
        s.set_visible(name in ("left", "bottom"))


def _figure(figure, size, lk) -> Figure:
    fig = figure if figure is not None else Figure(figsize=size, dpi=100)
    fig.clear()
    fig.set_facecolor(lk.surface)
    return fig


def thickness_batches_figure(batches, *, theme: str = "light", size=(8.0, 4.8), figure=None,
                             xlabel: str = "frame") -> Figure:
    """Thickness factor per frame (1/cos alpha and its monotonic variant) with the batch limits."""
    lk = look(theme)
    fig = _figure(figure, size, lk)
    (ax,) = _axes(fig, lk)
    n = len(batches.factor)
    lo = batches.monotonic.min()
    for i in range(len(batches.table) + 1):
        ax.axhline(lo + batches.step * i, color=lk.axis, linewidth=0.8)
    for i, row in enumerate(batches.table.itertuples()):
        ax.annotate(f"{row.frames} in B{row.batch:02d}", (n * 0.74, lo + batches.step * (i + 0.4)), fontsize=8,
                    color=lk.ink2)
    frames = np.arange(1, n + 1)
    ax.plot(frames, batches.factor, color=lk.series[0], marker=MARKERS[0], markersize=3.5, linewidth=1.2,
            label="1/cos(α)")
    ax.plot(frames, batches.monotonic, color=lk.series[1], marker=MARKERS[1], markersize=3.5, linewidth=1.2,
            label="monotonic: 2 − 1/cos(α) for α < 0")
    ax.set_xlabel(xlabel, color=lk.ink)
    ax.set_ylabel("(adapted) thickness factor", color=lk.ink)
    ax.set_title(f"{len(batches.table)} thickness batches", color=lk.ink, fontsize=10, loc="left")
    _legend(ax, lk)
    fig.set_layout_engine("tight")
    return fig


def frame_check_figure(check, *, theme: str = "light", size=(8.0, 4.8), figure=None) -> Figure:
    """R factor per frame of every block: active frames, frames already off, suggested ones, outlier limit."""
    lk = look(theme)
    fig = _figure(figure, size, lk)
    blocks = sorted(set(check.table["block"]))
    axs = _axes(fig, lk, len(blocks))
    status = lk.series[7]                                   # red: suggested
    for ax, block in zip(axs, blocks):
        t = check.table[check.table["block"] == block]
        y = 100 * t[check.metric]
        active = t["active"] & ~t["deactivate"]
        ax.plot(t["zone_id"], y.where(t["active"]), color=lk.series[0], linewidth=1.2, marker="o", markersize=3.5,
                markeredgecolor=lk.surface, markeredgewidth=0.6, label="active")
        off = ~t["active"]
        if off.any():
            ax.plot(t["zone_id"][off], y[off], linestyle="", marker="x", markersize=6, color=lk.axis,
                    label="already deactivated")
        sug = t["deactivate"]
        if sug.any():
            nobs0 = sug & (t["Nobs"] < 1)
            ax.plot(t["zone_id"][sug & ~nobs0], y[sug & ~nobs0], linestyle="", marker="o", markersize=9,
                    markerfacecolor="none", markeredgecolor=status, markeredgewidth=1.8, label="suggested: deactivate")
            if nobs0.any():
                base = float(np.nanmin(y[active])) if active.any() and np.isfinite(y[active]).any() else 0.0
                ax.plot(t["zone_id"][nobs0], np.full(int(nobs0.sum()), base), linestyle="", marker="v", markersize=8,
                        color=status, label="no observed reflections")
        limit = check.limits.get(block, np.inf)
        if np.isfinite(limit):
            ax.axhline(100 * limit, color=status, linestyle="--", linewidth=1, label=f"outlier limit {100 * limit:.2f} %")
        ax.set_ylabel(f"{check.metric} (%)" + (f"  block {block}" if len(blocks) > 1 else ""), color=lk.ink)
        _legend(ax, lk)
    axs[-1].set_xlabel(check.label, color=lk.ink)
    n = int(check.table["deactivate"].sum())
    axs[0].set_title(f"{n} frame{'s' if n != 1 else ''} suggested for deactivation", color=lk.ink, fontsize=10, loc="left")
    fig.set_layout_engine("tight")
    return fig


def smoothing_figure(original: Dict[str, np.ndarray], fitted: Dict[str, np.ndarray], order: int, *,
                     theme: str = "light") -> Figure:
    lk = look(theme)
    cols = list(original)
    fig = Figure(figsize=(8.0, 3.2 * len(cols)), dpi=100)
    axs = _axes(fig, lk, len(cols))
    for ax, col in zip(axs, cols):
        x = np.arange(len(original[col]))
        ax.plot(x, original[col], linestyle="", marker="o", markersize=4, color=lk.series[0], alpha=0.6, label="original")
        ax.plot(x, fitted[col], color=lk.series[1], linewidth=2, label=f"polynomial fit (order {order})")
        ax.set_ylabel(col, color=lk.ink)
        _legend(ax, lk)
    axs[-1].set_xlabel("frame index", color=lk.ink)
    fig.set_layout_engine("tight")
    return fig


def histogram_figure(values: np.ndarray, sigma: float, sigma_label: str = "σ", bins: int = 200, *,
                     theme: str = "light") -> Figure:
    lk = look(theme)
    fig = Figure(figsize=(7.0, 4.2), dpi=100)
    (ax,) = _axes(fig, lk)
    ax.hist(np.asarray(values).ravel(), bins=bins, color=lk.series[0], alpha=0.85)
    for m, ls in ((2, "--"), (3, "-."), (5, ":")):
        ax.axvline(m * sigma, color=lk.series[1], linestyle=ls, linewidth=1.2, label=f"{m}{sigma_label} = {m * sigma:.4g}")
    ax.set_yscale("log")
    ax.set_xlabel("map value", color=lk.ink)
    ax.set_ylabel("count", color=lk.ink)
    _legend(ax, lk)
    fig.set_layout_engine("tight")
    return fig
