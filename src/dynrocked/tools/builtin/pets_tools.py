"""PETS-related tools: unit cells and orientations of cif_pets files and PETS2 jobs, distortion viewer, smoothing of
beam centres, virtual <-> real frame numbers, Aperpixel. Tools with formats=("pets2",) take the loaded PETS2 job
(right-click menu)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from ...core import particles as pt
from ...io.pts import read_distortions, read_imagelist
from ...ops.calculators import aperpixel_rows
from ...ops.completeness import combined_completeness, read_pets_reflections, shells_text, summary_text
from ...ops.distortions import DEMO_CALIBRATION, model_from_block, sample_model
from ...ops.orientation import cell_table, orientation_set
from ...ops.pointgroups import CENTERINGS, LAUE_CLASSES
from ...ops.pts_smooth import smooth_columns
from ...ops.virtual_frames import real2virtual, virtual2real
from .. import ToolError, ToolResult, param, params, pets_dataset, tool, try_pets

log = logging.getLogger("dynrocked")


# ------------------------------------------------------------------------------------------ cell
@params
class CellParams:
    pass


@tool("cell", params=CellParams, group="pets", category="PETS", title="Unit cells and orientations")
def cell(session, p: CellParams) -> ToolResult:
    """Unit cell parameters from the orientation matrix of every loaded block, and the angles of a*, b*, c* to x, y, z."""
    table = cell_table([session.datasets[b] for b in sorted(session.datasets)])
    if table.empty:
        raise ToolError("none of the loaded blocks has an orientation matrix")
    show = table.drop(columns=[c for c in ("file_cell",) if c in table])
    text = show.to_string(index=False, float_format=lambda v: f"{v:.3f}")
    return ToolResult(text=text, data={"cells": table.drop(columns=["a*_xyz", "b*_xyz", "c*_xyz"]).to_dict("records")})


# ------------------------------------------------------------------------------------------ orientations
@params
class OrientationParams:
    output: Path = param(label="Output image", kind="file_out", short="o")
    view: Literal["both", "3d", "stereo"] = param("both", label="View", help="3D vectors, equal-area projection, or both")
    reference: Literal["zero", "mid"] = param("zero", label="Orientation", help="zero: OM as stored (alpha = beta = 0); "
                                                                              "mid: rotated to the middle frame")
    lines: bool = param(True, label="Axes are lines", help="projection: a* and -a* are the same orientation")
    theme: Literal["light", "dark"] = param("light", label="Theme")
    width: float = param(11.0, label="Width", unit="in", min=3, max=40)
    height: float = param(5.2, label="Height", unit="in", min=3, max=40)
    dpi: int = param(150, label="Resolution", unit="dpi", min=30, max=1200)


@tool("orientations", params=OrientationParams, group="pets", category="PETS", title="Save orientation overlay")
def orientations(session, p: OrientationParams) -> ToolResult:
    """Overlay of a*, b*, c* of all loaded crystals: 3D view and pole figure (preferred orientation)."""
    from ...plotting.orientation import orientation_figure
    try:
        sets = orientation_set([session.datasets[b] for b in sorted(session.datasets)], p.reference)
        fig = orientation_figure(sets, view=p.view, axial=p.lines, theme=p.theme, size=(p.width, p.height))
        p.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p.output, dpi=p.dpi, facecolor=fig.get_facecolor())
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(text=f"Wrote {p.output} ({len(sets.names)} crystals)", data={"output": str(p.output),
                                                                                    "crystals": sets.names})


# ------------------------------------------------------------------------------------------ distortions
@params
class DistortionParams:
    pts: Path | None = param(None, label="PETS2 file", positional=True, help="file with a distortions block")
    demo: bool = param(False, label="Demo", help="teaching mode with example values instead of a file")
    calibration: float = param(DEMO_CALIBRATION, label="Calibration", unit="1/A/px", min=1e-6,
                               help="used if the file has none (percent units)")
    shape: Literal["rings", "squares", "dense grid"] = param("rings", label="Shape")
    exaggeration: float = param(5.0, label="Exaggeration", min=1, max=20)
    rmax: float = param(400.0, label="Outer radius", unit="px", min=50, max=2000)
    output: Path | None = param(None, label="Image", kind="file_out", short="o", help="write a static figure")
    interactive: bool = param(False, label="Interactive window", help="open the slider window (needs a display)")
    theme: Literal["light", "dark"] = param("light", label="Theme")


def _distortion_prefill(session, block):
    ds = try_pets(session, block)
    return {"pts": ds.meta.origin} if ds else {}


@tool("distortions", params=DistortionParams, group="pets", category="PETS", inputs=False,
      title="PETS2 distortion viewer", formats=("pets2",), prefill=_distortion_prefill)
def distortions(session, p: DistortionParams) -> ToolResult:
    """Show what the distortion parameters of a PETS2 file do to rings, squares or a dense grid."""
    if bool(p.demo) == bool(p.pts):
        raise ToolError("give either a PETS2 file or --demo")
    if not p.output and not p.interactive:
        raise ToolError("choose --output IMAGE and/or --interactive")
    try:
        if p.demo:
            model, title = sample_model(), "Demo: starts from the example values of a PETS2 file"
        else:
            model = model_from_block(read_distortions(p.pts), p.calibration)
            title = f"PETS2 distortions: {p.pts.name}"
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    from ...plotting.distortion import distortion_figure
    written = []
    if p.output:
        fig = distortion_figure(model, rmax=p.rmax, exaggeration=p.exaggeration, shape=p.shape, theme=p.theme, title=title)
        fig.savefig(p.output, dpi=150, facecolor=fig.get_facecolor())
        written.append(str(p.output))
    if p.interactive:
        import matplotlib.pyplot as plt
        from ...plotting.distortion import DistortionExplorer
        fig_p, fig_c = plt.figure(figsize=(13, 6.5)), plt.figure(figsize=(16, 10))
        _explorer = DistortionExplorer(fig_p, fig_c, model, p.shape, p.exaggeration, p.rmax, p.theme, title)
        plt.show()                      # _explorer must stay alive while the window is open (matplotlib widgets)
    return ToolResult(text=model.summary() + ("\n" + "\n".join("Note: " + n for n in model.notes) if model.notes else "")
                      + (f"\nWrote {', '.join(written)}" if written else ""),
                      data={"units": model.units, "calibration": model.calibration, "centre": model.centre,
                            "notes": model.notes, "written": written})


# ------------------------------------------------------------------------------------------ smooth centres
@params
class SmoothParams:
    block: int | None = param(None, label="PETS2 job", kind="block")
    columns: list[str] = param(["xcenter", "ycenter"], label="Columns", short="c",
                               help="image list columns to smooth, e.g. xcenter ycenter alpha beta")
    order: int = param(1, label="Polynomial order", short="n", min=0, max=10)
    output: Path | None = param(None, label="New file", kind="file_out", short="o", help="default: <name>_smooth.<ext>")
    plot: Path | None = param(None, label="Plot", kind="file_out", help="original data and fit")


def _smooth_prefill(session, block):
    ds = try_pets(session, block)
    return {"output": ds.meta.origin.with_name(ds.meta.origin.stem + "_smooth" + ds.meta.origin.suffix)} if ds else {}


@tool("smooth-centers", params=SmoothParams, group="pets", category="PETS", title="Smooth image list columns",
      formats=("pets2",), prefill=_smooth_prefill)
def smooth_centers(session, p: SmoothParams) -> ToolResult:
    """Replace columns of the PETS2 image list (e.g. beam centres) by a polynomial fit over the frame index."""
    pts = pets_dataset(session, p.block).meta.origin
    try:
        result = smooth_columns(read_imagelist(pts), p.columns, p.order)
        out = p.output or pts.with_name(pts.stem + "_smooth" + pts.suffix)
        out.write_text(result.image_list.to_text(), encoding="utf-8")
        if p.plot:
            from ...plotting.misc import smoothing_figure
            smoothing_figure(result.original, result.fitted, p.order).savefig(p.plot, dpi=150)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    rms = ", ".join(f"{c}: {v:.4f}" for c, v in result.rms_change.items())
    return ToolResult(text=f"{out} written; polynomial order {p.order}; rms change {rms}",
                      data={"output": str(out), "rms_change": result.rms_change})


# ------------------------------------------------------------------------------------------ virtual frames
@params
class VirtualParams:
    merge: int = param(label="Merged frames", short="m", min=1, help="real frames per virtual frame")
    step: int = param(label="Step", short="s", help="frames between virtual frames; negative = overlapping frames")
    virtual: int | None = param(None, label="Virtual frame", min=1, help="show the real frames of this virtual frame")
    real: int | None = param(None, label="Real frame", min=1, help="show the virtual frames that contain this real frame")


def _virtual_prefill(session, block):
    ds = try_pets(session, block)
    vf = ds.meta.info.get("settings", {}).get("virtualframes") if ds else None
    return {"merge": vf[0], "step": vf[1]} if isinstance(vf, tuple) and len(vf) >= 2 else {}


@tool("virtual-frames", params=VirtualParams, group="pets", category="PETS", inputs=False,
      title="Virtual and real frame numbers", formats=("pets2",), prefill=_virtual_prefill)
def virtual_frames(session, p: VirtualParams) -> ToolResult:
    """Convert between the numbers of virtual (merged) frames and real frames."""
    if p.virtual is None and p.real is None:
        raise ToolError("give --virtual and/or --real")
    lines, data = [], {}
    try:
        if p.virtual is not None:
            first, last = virtual2real(p.virtual, p.merge, p.step)
            lines.append(f"virtual frame {p.virtual}: real frames {first} .. {last}")
            data["virtual"] = {"first": first, "last": last}
        if p.real is not None:
            ids = real2virtual(p.real, p.merge, p.step)
            lines.append(f"real frame {p.real}: in virtual frame(s) {', '.join(map(str, ids)) or 'none'}")
            for v in ids:
                a, b = virtual2real(v, p.merge, p.step)
                lines.append(f"  virtual {v:03d}: {a} .. {b}")
            data["real"] = ids
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(text="\n".join(lines), data=data)


# ------------------------------------------------------------------------------------------ aperpixel
@params
class AperpixelParams:
    camera_length: float | None = param(None, label="Camera length", unit="mm", short="L", min=1e-3,
                                        help="effective (calibrated) camera length")
    camera: str = param("cheetah", label="Camera", short="c", choices=tuple(pt.CAMERAS),
                        help="sets the pixel size: " + ", ".join(f"{k} = {v[0]} ({v[1]:g} µm)"
                                                                 for k, v in pt.CAMERAS.items()))
    pixel_size: float | None = param(None, label="Pixel size", unit="µm", short="p", min=1e-3,
                                     help="physical pixel size (instead of the camera's)")
    binning: int = param(1, label="Binning of the stored images", short="b", min=1, max=64)
    voltage: float | None = param(None, label="Acceleration voltage", unit="kV", short="U", min=1e-3,
                                  help="gives the relativistic wavelength (default 200 kV unless -w is given)")
    wavelength: float | None = param(None, label="Wavelength", unit="A", short="w", min=1e-5,
                                     help="instead of the voltage")
    aperpixel: float | None = param(None, label="Current Aperpixel", unit="1/A", min=1e-9,
                                    help="Aperpixel of the PETS2 job: gives its effective camera length")
    a_pets: float | None = param(None, label="Cell parameter (PETS2)", unit="A", min=1e-3,
                                 help="with --a-ref: corrected Aperpixel")
    a_ref: float | None = param(None, label="Cell parameter (reference)", unit="A", min=1e-3)


def _aperpixel_prefill(session, block):
    ds = try_pets(session, block)
    if ds is None:
        return {}
    s = ds.meta.info.get("settings", {})
    values = {k: s[src] for k, src in (("wavelength", "lambda"), ("aperpixel", "aperpixel")) if isinstance(s.get(src), float)}
    if ds.meta.cell:
        values["a_pets"] = round(float(ds.meta.cell[0]), 5)
    return values


@tool("aperpixel", params=AperpixelParams, group="pets", category="PETS", inputs=False, title="Aperpixel (detector calibration)",
      formats=("pets2",), prefill=_aperpixel_prefill, run_label="Calculate")
def aperpixel(session, p: AperpixelParams) -> ToolResult:
    """PETS2 Aperpixel = pixel size / (wavelength · camera length), from a camera model or pixel size, the voltage or
    wavelength, and the camera length; also the camera length of a given Aperpixel and its correction from a cell
    parameter of a reference structure."""
    if p.wavelength is not None and p.voltage is not None:
        raise ToolError("give the voltage or the wavelength, not both")
    label, pixel = (f"pixel size {p.pixel_size:g} µm", p.pixel_size) if p.pixel_size else \
        (f"{pt.CAMERAS[p.camera][0]}, {pt.CAMERAS[p.camera][1]:g} µm", pt.CAMERAS[p.camera][1])
    try:
        lam = p.wavelength if p.wavelength is not None else pt.electron_wavelength(p.voltage or 200.0)
        if p.camera_length is None and p.aperpixel is None:
            raise ValueError("give the camera length (-L) or the current Aperpixel (--aperpixel)")
        rows = aperpixel_rows(pixel, p.camera_length, lam, p.binning, p.aperpixel, p.a_pets, p.a_ref)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    source = f"{p.voltage:g} kV" if p.voltage is not None else ("λ given" if p.wavelength is not None else "200 kV")
    text = f"{label}, binning {p.binning}, {source}\n" + "\n".join(f"{a:<58}{b:>16}  {c}" for a, b, c in rows)
    data = {"wavelength": lam, "pixel_um": pixel * p.binning}
    if p.camera_length is not None:
        data["aperpixel"] = pt.sampling_per_pixel(pixel * p.binning, p.camera_length, lam)
    if p.aperpixel is not None:
        data["camera_length_mm"] = pt.camera_length_for(p.aperpixel, pixel * p.binning, lam)
    if p.a_pets and p.a_ref:
        data["corrected_aperpixel"] = p.aperpixel * p.a_pets / p.a_ref
    return ToolResult(text=text, data=data)


# ------------------------------------------------------------------------------------------ completeness
@params
class CompletenessParams:
    jobs: list[Path] = param([], label="PETS2 jobs", positional=True,
                             help="*.pts2 files (their <job>.cif_pets is read) or cif_pets files; "
                                  "default: the loaded PETS2 jobs")
    laue: str | None = param(None, label="Laue class", choices=LAUE_CLASSES,
                             help="default: the one PETS2 used for the first job (integrationmode)")
    centering: str | None = param(None, label="Lattice centring", choices=tuple(CENTERINGS),
                                  help="default: cellCentering of the first job")
    dstar_max: float | None = param(None, label="d*max", unit="1/A", min=0.01, help="default: dstarmax of the jobs")
    shells: int = param(10, label="Shells", short="n", min=1, max=100)
    spacing: Literal["volume", "width"] = param("volume", label="Shells of equal",
                                                help="volume (as PETS2) or width in d*")
    output: Path | None = param(None, label="CSV file", kind="file_out", short="o")
    plot: Path | None = param(None, label="Plot", kind="file_out", help="completeness per shell (png, svg, pdf)")


@tool("completeness", params=CompletenessParams, group="pets", category="PETS", inputs=False, gui=False,
      title="Completeness of combined PETS2 jobs")
def completeness(session, p: CompletenessParams) -> ToolResult:
    """Completeness of several PETS2 data sets combined, of each alone, and the unique reflections only one of them
    contributes (Laue class and lattice centring as in PETS2; main reflections of <job>.cif_pets)."""
    paths = list(p.jobs) or [ds.meta.origin for _, ds in sorted(session.datasets.items())
                             if ds.meta.source_format == "pets2"]
    if not paths:
        raise ToolError("give *.pts2 or cif_pets files (or load PETS2 jobs)")
    try:
        sets = [read_pets_reflections(x) for x in paths]
        res = combined_completeness(sets, p.laue, p.centering, p.dstar_max, p.shells, p.spacing)
    except (OSError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    text = shells_text(res) + "\n\n" + summary_text(res) + "".join(f"\nNote: {n}" for n in res.notes)
    if p.output:
        table = res.shells.copy()
        for label, single in res.single.items():
            table[f"completeness {label}"] = single["completeness"].to_numpy()
        table.to_csv(p.output, index=False)
    if p.plot:
        from ...plotting.pets import completeness_figure
        shells = res.shells.iloc[:-1]
        fig = completeness_figure(shells["dstar_high"], shells["completeness"],
                                  {k: v.iloc[:-1]["completeness"] for k, v in res.single.items()})
        p.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p.plot, dpi=150, facecolor=fig.get_facecolor())
    return ToolResult(text=text, data={"completeness": res.completeness, "laue": res.laue, "centering": res.centering,
                                       "dstar_max": res.dstar_max, "shells": res.shells.to_dict("records"),
                                       "data_sets": res.summary.to_dict("records"), "notes": res.notes})
