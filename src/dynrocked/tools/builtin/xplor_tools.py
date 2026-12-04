"""XPLOR map tools (JANA Fourier maps / electrostatic potential) and VESTA export."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ...io.m40 import read_m40
from ...io.vesta import vesta_file
from ...io.xplor import POTENTIAL_FACTOR, read_xplor, write_xplor
from ...ops.xplor_ops import cut_around_atoms, statistics
from .. import ToolError, ToolResult, param, params, tool


def _map(path: Path):
    if not path.is_file():
        raise ToolError(f"XPLOR file not found: {path}")
    try:
        return read_xplor(path)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def _atoms(map_path: Path, m40: Path | None):
    path = m40 or map_path.with_suffix(".m40")
    if not path.is_file():
        raise ToolError(f"m40 file not found: {path} (give it with --m40)")
    atoms = read_m40(path)
    if not atoms:
        raise ToolError(f"no atoms found in {path}")
    return atoms


@params
class XplorStatsParams:
    map: Path = param(label="XPLOR file", positional=True)
    bins: int = param(500, label="Histogram bins", min=20, max=10000, help="for the sigma from the histogram FWHM")
    factor: float = param(POTENTIAL_FACTOR, label="Factor to e/A", help="3.32491847 (3.32367 in older notes)")
    csv: Path | None = param(None, label="Values as CSV", kind="file_out", help="all map values, one per line")
    plot: Path | None = param(None, label="Histogram image", kind="file_out")


@tool("stats", params=XplorStatsParams, group="xplor", category="XPLOR maps", inputs=False, title="Map statistics")
def xplor_stats(session, p: XplorStatsParams) -> ToolResult:
    """Min, max, mean, sigma (from all values and from the histogram) and RMSD of a map."""
    m = _map(p.map)
    st = statistics(m.values, p.bins)
    f = p.factor
    lines = [f"{p.map.name}: {st.n} values, grid {m.grid[0]} x {m.grid[1]} x {m.grid[2]}",
             "REAL:", f"RMSD:   {st.rmsd:.5f}", f"MIN:    {st.minimum:.5f}", f"MAX:    {st.maximum:.5f}",
             f"Mean:   {st.mean:.5f}", f"1sigma: {st.sigma:.5f}", f"2sigma: {2 * st.sigma:.5f}",
             f"3sigma: {3 * st.sigma:.5f}", f"sigma from histogram FWHM: {st.sigma_fwhm:.5f}",
             f"sigma to use for contour levels: {st.sigma_used:.5f}", "-" * 20,
             f"Factor to get units e/A: {f}", f"RMSD:   {st.rmsd * f:.5f}", f"MIN:    {st.minimum * f:.5f}",
             f"MAX:    {st.maximum * f:.5f}", f"1sigma: {st.sigma * f:.5f}"]
    if p.csv:
        np.savetxt(p.csv, m.values.ravel(), header="value", comments="")
    if p.plot:
        from ...plotting.misc import histogram_figure
        histogram_figure(m.values, st.sigma_used).savefig(p.plot, dpi=150)
    return ToolResult(text="\n".join(lines),
                      data={"n": st.n, "min": st.minimum, "max": st.maximum, "mean": st.mean, "sigma": st.sigma,
                            "sigma_fwhm": st.sigma_fwhm, "sigma_used": st.sigma_used, "rmsd": st.rmsd})


@params
class XplorVestaParams:
    map: Path = param(label="XPLOR file", positional=True)
    m40: Path | None = param(None, label="m40 file", help="default: same name as the map")
    sigmas: list[float] = param([2.0, 3.0, 5.0], label="Isosurface levels", unit="sigma", min=0.1,
                                help="contour levels as multiples of sigma")
    sigma: float | None = param(None, label="Sigma", help="override the sigma determined from the map")
    output: Path | None = param(None, label="VESTA file", kind="file_out", short="o")


@tool("vesta", params=XplorVestaParams, group="xplor", category="XPLOR maps", inputs=False,
      title="VESTA file for a map")
def xplor_vesta(session, p: XplorVestaParams) -> ToolResult:
    """Write a VESTA file with the m40 atoms, the cell and the map with isosurfaces at multiples of sigma."""
    m = _map(p.map)
    atoms = _atoms(p.map, p.m40)
    sigma = p.sigma or statistics(m.values).sigma_used
    out = p.output or p.map.with_suffix(".vesta")
    out.write_text(vesta_file(p.map.stem, m.cell, [a.as_tuple() for a in atoms], xplorlink=p.map.name,
                              isosurface=[s * sigma for s in p.sigmas]))
    return ToolResult(text=f"{out} written (sigma {sigma:.5f}; levels {', '.join(f'{s * sigma:.4f}' for s in p.sigmas)})",
                      data={"output": str(out), "sigma": sigma})


@params
class XplorCutParams:
    map: Path = param(label="XPLOR file", positional=True)
    m40: Path | None = param(None, label="m40 file", help="default: same name as the map")
    limit: float = param(1.8, label="Distance limit", unit="A", min=0.1, max=10,
                         help="map values farther than this from every atom are set to zero")
    sigmas: list[float] = param([2.0, 3.0, 5.0], label="Isosurface levels", unit="sigma", min=0.1)
    ignore_prefix: str = param("B", label="Ignore atoms starting with",
                               help="dummy atoms; 'B' (as in the original program) also skips real B, Ba, Br ... "
                                    "- use '' to keep all atoms")


@tool("cut", params=XplorCutParams, group="xplor", category="XPLOR maps", inputs=False, title="Cut map around atoms")
def xplor_cut(session, p: XplorCutParams) -> ToolResult:
    """Cut a map to the volume around the atoms: writes <name>.CleanAdapt.xplor and the matching .vesta."""
    m = _map(p.map)
    atoms = _atoms(p.map, p.m40)
    sigma = statistics(m.values).sigma_used                 # sigma of the full map, as in the original program
    try:
        cut = cut_around_atoms(m, atoms, p.limit, p.ignore_prefix)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    xplor_file = write_xplor(cut.map, p.map.with_name(p.map.stem + ".CleanAdapt.xplor"))     # never the input file
    vesta_path = p.map.with_name(p.map.stem + ".CleanAdapt.vesta")
    vesta_path.write_text(vesta_file(p.map.stem + "_CLEAN_ADAPT", cut.cell, cut.atoms, xplorlink=xplor_file.name,
                                     isosurface=[s * sigma for s in p.sigmas]))
    rng = "\n".join(f"{r['axis']}: asymmetric unit {r['asym'][0]:.3f}..{r['asym'][1]:.3f}, extended "
                    f"{r['extended'][0]:.3f}..{r['extended'][1]:.3f}, grid steps {r['first']}..{r['last']}"
                    for r in cut.ranges)
    return ToolResult(text=f"{rng}\nnew grid {cut.map.grid}, cell {' '.join(f'{c:.4f}' for c in cut.cell)}\n"
                           f"written: {xplor_file.name}, {vesta_path.name}",
                      data={"xplor": str(xplor_file), "vesta": str(vesta_path), "grid": cut.map.grid})
