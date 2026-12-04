"""Plot tools: write a figure as PNG / SVG / PDF. (The GUI shows the same figures in notebook tabs.)

matplotlib is imported inside the functions, so listing tools or running other commands stays fast and
works without matplotlib installed.
"""
import logging
from pathlib import Path
from typing import Literal

from ...ops.plotdata import (PlotError, collect_series, frame_series, parse_hkl, profile_series,
                            reflection_series)
from .. import ToolError, ToolResult, param, params, resolve_block, tool

log = logging.getLogger("dynrocked")


@params
class PlotParams:
    output: Path = param(label="Output file", kind="file_out", short="o",
                         help="image to write; the extension picks the format (png, svg, pdf)")
    block: int | None = param(None, label="Block", kind="block")
    all_blocks: bool = param(False, label="All blocks", help="draw every loaded block into one plot")
    title: str = param("", label="Title")
    theme: Literal["light", "dark"] = param("light", label="Theme")
    logx: bool = param(False, label="Log x axis")
    logy: bool = param(False, label="Log y axis")
    xmin: float | None = param(None, label="x from")
    xmax: float | None = param(None, label="x to")
    ymin: float | None = param(None, label="y from")
    ymax: float | None = param(None, label="y to")
    width: float = param(7.0, label="Width", unit="in", min=2, max=40)
    height: float = param(4.8, label="Height", unit="in", min=2, max=40)
    dpi: int = param(150, label="Resolution", unit="dpi", min=30, max=1200)


@params
class FramesPlotParams(PlotParams):
    x: str = param("zone_id", label="X column", short="x", help="frame table column, e.g. zone_id, alpha")
    y: str = param("scale", label="Y column", short="y",
                   help="frame table column: scale, thickness, alpha, beta, Robs, Rall, wRall, Nobs, Nall ...")


@params
class ReflectionsPlotParams(PlotParams):
    x: str = param("Fo", label="X column", short="x", help="reflection column, e.g. Fo, Sg, g, zone_id")
    y: str = param("Fc", label="Y column", short="y",
                   help="reflection column, or 'R-factor' for the R factor per bin (use --bin 20 or more)")
    where: str = param("", label="Filter", short="w", help="same syntax as the filter tool: 'g 0 1.3' or 'DSg > 0.0025'")
    bin: int = param(1, label="Bin", min=1, help="average groups of this many reflections (sorted by x)")


@params
class ProfilePlotParams(PlotParams):
    hkl: str = param(label="hkl", help="reflection to follow over the frames, e.g. '4 2 0'")
    x: str = param("Sg", label="X column", short="x")
    y: str = param("Io", label="Y column", short="y", help="Io, Ic, Fo, Fc, Isigma, Io_over_sigma ...")
    zone: int | None = param(None, label="Only frame", min=1, help="restrict to one frame (zone_id)")


def _blocks(session, p):
    return list(session.datasets.values()) if p.all_blocks else [resolve_block(session, p.block)]


def _limits(lo, hi):
    return None if lo is None and hi is None else (lo, hi)


def _save(session, p, make) -> ToolResult:
    """make(dataset) -> Series for every selected block; blocks that lack the data are skipped with --all-blocks."""
    from ...plotting import series_figure
    try:
        series, skipped = collect_series(_blocks(session, p), make, tolerant=p.all_blocks)
        for message in skipped:
            log.warning("skipped: %s", message)
        fig = series_figure(series, theme=p.theme, title=p.title, xlim=_limits(p.xmin, p.xmax),
                            ylim=_limits(p.ymin, p.ymax), logx=p.logx, logy=p.logy, size=(p.width, p.height))
        p.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p.output, dpi=p.dpi, facecolor=fig.get_facecolor())
    except PlotError as exc:
        raise ToolError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise ToolError(f"could not write {p.output}: {exc}") from exc
    return ToolResult(text=f"Wrote {p.output} ({'; '.join(s.description() for s in series)})",
                      data={"output": str(p.output), "series": [s.description() for s in series]})


@tool("frames", params=FramesPlotParams, group="plot", category="Plots", title="Save frame plot")
def plot_frames(session, p: FramesPlotParams) -> ToolResult:
    """Plot a frame table column against another (scale, thickness, angles, R factors) as image."""
    return _save(session, p, lambda ds: frame_series(ds, p.x, p.y))


@tool("reflections", params=ReflectionsPlotParams, group="plot", category="Plots", title="Save reflection plot")
def plot_reflections(session, p: ReflectionsPlotParams) -> ToolResult:
    """Plot one reflection column against another (e.g. Fo/Fc, R factor against g) as image."""
    return _save(session, p, lambda ds: reflection_series(ds, p.x, p.y, p.where, p.bin))


@tool("profile", params=ProfilePlotParams, group="plot", category="Plots", title="Save reflection profile")
def plot_profile(session, p: ProfilePlotParams) -> ToolResult:
    """Plot one reflection (hkl) over the frames it was measured on, e.g. Io against Sg."""
    try:
        hkl = parse_hkl(p.hkl)
    except PlotError as exc:
        raise ToolError(str(exc)) from exc
    return _save(session, p, lambda ds: profile_series(ds, hkl, p.x, p.y, p.zone))
