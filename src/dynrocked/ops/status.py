"""Human-readable summary of a dataset (used by CLI and GUI)."""
from pathlib import Path

import numpy as np

from ..core.datasets import Dataset
from ..io.jana import JANA_EXTENSIONS

FRAME_ITEMS = ("scale", "thickness", "alpha", "beta", "omega", "phi", "EDphi", "EDtheta", "xcenter", "ycenter",
               "intscale")
REFL_ITEMS = ("Fo", "Fc", "Io_over_sigma", "DF_over_sigma", "g", "Sg", "d2x", "RSg", "DSg")


def _range(series):
    v = series.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return (v.min(), v.max()) if v.size else None


def _pets2_lines(ds: Dataset) -> list:
    info, s = ds.meta.info, ds.meta.info.get("settings", {})
    lines = []
    for key, label, unit in (("aperpixel", "calibration", "1/A per pixel"), ("phi", "phi", "deg"),
                             ("omega", "omega", "deg"), ("dstarmax", "d* max", "1/A")):
        if isinstance(s.get(key), float):
            lines.append(f"  {label:<12} {s[key]:g} {unit}")
    if isinstance(s.get("virtualframes"), tuple) and len(s["virtualframes"]) >= 2:
        merge, step = s["virtualframes"][:2]
        lines.append(f"  virtual frames: {merge} images merged, step {step}")
    cell = ds.meta.cell
    if cell:
        lines.append(f"  cell ({info.get('cell_name') or 'cell list'}): " + "  ".join(f"{v:.4f}" for v in cell[:3])
                     + "  " + "  ".join(f"{v:.3f}" for v in cell[3:6]) + f"  {info.get('centering') or 'P'}")
    if info.get("qvec"):
        lines.append("  q vector: " + "  ".join(f"{v:.4f}" for v in info["qvec"]))
    if info.get("laue"):
        lines.append(f"  Laue class (frame scaling, statistics): {info['laue']}")
    files = [Path(f).name for kind in ("cif_pets", "rprofall", "rprofstr") for f in info.get("files", {}).get(kind, [])]
    lines.append("  files next to it: " + (", ".join(files) if files else "none (no cif_pets or rprof* yet)"))
    return lines


FOUND, MISSING = "✓", "✗"


def jana_file_lines(ds: Dataset) -> list:
    """Checklist of the files of a JANA job (<job>.m40 ... <job>.ref) as they are on disk now."""
    base = Path(ds.meta.origin).resolve()
    paths = [base.with_suffix(ext) for ext in JANA_EXTENSIONS]
    n = sum(p.is_file() for p in paths)
    lines = [f"  job files: {n} of {len(paths)} found"]
    for p in paths:
        ok = p.is_file()
        lines.append(f"    {FOUND if ok else MISSING} {p.suffix[1:]:<4} {'found' if ok else 'MISSING'}")
    return lines


def describe(ds: Dataset) -> str:
    lines = [f"{ds.label()}  ({ds.kind})"]
    m = ds.meta
    if m.origin is not None:
        lines.append(f"  path: {Path(m.origin).resolve()}")
        if m.source_format == "jana":
            lines += jana_file_lines(ds)
    geometry = m.info.get("geometry", m.geometry) if m.source_format == "pets2" else m.geometry
    lines.append(f"  format {m.source_format}, geometry {geometry}, wavelength {m.wavelength}")
    if m.source_format == "pets2":
        lines += _pets2_lines(ds)
    elif m.source_format == "rprof":
        lines.append(f"  {m.info.get('profiles', '?')} reflection profiles"
                     + (" (strong reflections only)" if m.info.get("strong_only") else ""))
    elif m.source_format == "rocking":
        lines.append(f"  simulated with JANA from block {m.info.get('block')}, frame {m.info.get('frame')} of "
                     f"{Path(m.info.get('source', '?')).name} ({m.info.get('steps')} points); Icalc only")
    if ds.frames is not None:
        f = ds.frames
        lines.append(f"  {len(f)} {'images' if m.source_format == 'pets2' else 'frames'}" + (f" ({int((f['in_refinement'] == 0).sum())} excluded)"
                                              if "in_refinement" in f else ""))
        for item in FRAME_ITEMS:
            if item in f and (rg := _range(f[item])):
                lines.append(f"    {item:<12} {rg[0]:10.3f} {rg[1]:10.3f}")
    if ds.reflections is not None:
        r, s = ds.reflections, ds.meta.stats
        nobs = f"{s['Nobs']}/" if "Nobs" in s else ""
        lines.append(f"  {nobs}{len(r)} reflections")
        if "Rall" in s and np.isfinite(s["Rall"]):
            lines.append("  " + "   ".join(f"{k}: {100 * s[k]:.2f}" for k in ("Robs", "Rall", "wRall") if k in s))
        if len(r):
            lines.append("  " + "  ".join(f"{c}: {int(r[c].min())}..{int(r[c].max())}" for c in "hkl"))
        for item in REFL_ITEMS:
            if item in r and (rg := _range(r[item])):
                lines.append(f"    {item:<14} {rg[0]:10.4f} {rg[1]:10.3f}")
    return "\n".join(lines)
