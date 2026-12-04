"""Physics and chemistry calculators on the command line: particle properties, Bragg's law, detector calibration,
composition, form factors, contrast of two elements, electron interaction range.

In the GUI these live in the Physics tab (dynrocked.gui.physics_view), so the tools are command-line only (gui=False);
both use dynrocked.ops.calculators.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from ...core import chemistry, particles as pt, physics
from ...core.chemistry import symbol_of
from ...core.formfactors import PENG2, load_parameter_file, parse_element_list, scattering_factor, xray_factor
from ...ops import calculators as calc
from .. import ToolError, ToolResult, param, params, tool


def _table(rows) -> str:
    width = max((len(r[0]) for r in rows), default=0)
    return "\n".join(f"{label:<{width}}  {value:>16}  {unit}".rstrip() for label, value, unit in rows)


# ------------------------------------------------------------------------------------------ particles
@params
class ParticleParams:
    values: list[float] = param(label="Values", positional=True, min=0, help="e.g. 120 200 300 (kinetic energies)")
    particle: Literal[tuple(pt.PARTICLES)] = param("electron", label="Particle", short="p")
    given: Literal[pt.GIVEN] = param("energy", label="Given quantity", short="g",
                                     help="energy, wavelength, beta (= v/c) or speed (m/s)")
    unit: str = param("", label="Unit", short="u",
                      help="meV eV keV MeV GeV (energy) or pm Å nm (wavelength); default keV / Å")
    pixel_size: float | None = param(None, label="Pixel size", unit="um", min=1e-6,
                                     help="with --camera-length: calibration in 1/A per pixel")
    camera_length: float | None = param(None, label="Camera length", unit="mm", min=1e-3)


@tool("particle", params=ParticleParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Particle properties")
def particle(session, p: ParticleParams) -> ToolResult:
    """Relativistic wavelength, energy and speed of electrons, neutrons, protons, alpha particles, ions or photons."""
    unit = {"A": "Å", "a": "Å", "um": "µm"}.get(p.unit, p.unit) or None
    if unit and unit not in (pt.ENERGY_UNITS if p.given == "energy" else pt.LENGTH_UNITS if p.given == "wavelength"
                             else {}):
        raise ToolError(f"unit {unit!r} does not fit --given {p.given}")
    blocks, data = [], []
    for value in p.values:
        try:
            rows, state = calc.particle_rows(p.particle, p.given, value, unit)
        except ValueError as exc:
            raise ToolError(f"{value:g}: {exc}") from exc
        if p.pixel_size and p.camera_length:
            rows += calc.detector_rows(p.pixel_size, p.camera_length, state.wavelength)
        blocks.append(f"{pt.PARTICLES[p.particle].label}, {p.given} {value:g} {unit or ''}".rstrip() + "\n" + _table(rows))
        data.append({"kinetic_energy_keV": state.T, "wavelength_A": state.wavelength, "beta": state.beta,
                     "gamma": state.gamma if state.M else None,
                     "interaction_constant_rad_per_V_nm": state.interaction_constant if p.particle == "electron" else None})
    return ToolResult(text="\n\n".join(blocks), data={"particle": p.particle, "results": data})


# ------------------------------------------------------------------------------------------ Bragg, detector
@params
class BraggParams:
    value: float = param(label="Value", positional=True, min=0)
    wavelength: float = param(round(pt.State(200.0, pt.ME).wavelength, 9), label="Wavelength", unit="A", min=1e-6,
                              short="w", help="default: 200 keV electrons")
    given: Literal[tuple(pt.BRAGG_GIVEN)] = param("twotheta", label="Given quantity", short="g",
                                                   help="theta, twotheta (deg), twothetamrad, d (A) or dstar (1/A)")


@tool("bragg", params=BraggParams, group="physics", category="Physics", inputs=False, gui=False, title="Bragg's law")
def bragg(session, p: BraggParams) -> ToolResult:
    """lambda = 2 d sin(theta): theta, 2theta, d, d* and q from the wavelength and one of them."""
    try:
        rows = calc.bragg_rows(p.wavelength, p.given, p.value)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(text=_table(rows), data={label or "": value for label, value, _ in rows})


@params
class DetectorParams:
    pixel_size: float = param(label="Pixel size", unit="um", min=1e-6, short="p")
    camera_length: float = param(label="Camera length", unit="mm", min=1e-3, short="L")
    wavelength: float = param(label="Wavelength", unit="A", min=1e-6, short="w")
    pixels: float | None = param(None, label="Distance from the direct beam", unit="px", min=0, short="n")


@tool("detector", params=DetectorParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Detector calibration")
def detector(session, p: DetectorParams) -> ToolResult:
    """Reciprocal-space sampling per pixel (PETS2 aperpixel) and the exact d*, d at a distance from the beam."""
    try:
        rows = calc.detector_rows(p.pixel_size, p.camera_length, p.wavelength, p.pixels)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult(text=_table(rows), data={"aperpixel": pt.sampling_per_pixel(p.pixel_size, p.camera_length,
                                                                                  p.wavelength)})


# ------------------------------------------------------------------------------------------ composition
@params
class CompositionParams:
    formula: str = param(label="Formula", positional=True,
                         help="e.g. 'Ca3(PO4)2', 'Al4.5Si1.5O9.75', 'CuSO4*5H2O', 'K Al3 Si3 O12 H2'")
    mass: float | None = param(None, label="Total mass", min=0, short="m")
    unit: Literal[tuple(chemistry.MASS_UNITS)] = param("g", label="Mass unit")
    cell_volume: float | None = param(None, label="Cell volume", unit="A3", min=1e-6, short="V")
    z_units: float | None = param(None, label="Formula units per cell (Z)", min=1e-6, short="Z")


@tool("composition", params=CompositionParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Chemical composition")
def composition(session, p: CompositionParams) -> ToolResult:
    """Atom % and weight % of a formula, molar mass, mass per element, density from the unit cell."""
    try:
        header, rows, footer, summary, res = calc.composition_table(p.formula, p.mass, p.unit)
        density = calc.density_rows(res.molar_mass, p.cell_volume, p.z_units) if p.cell_volume and p.z_units else []
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    widths = [max(len(str(r[i])) for r in [header, footer] + rows) for i in range(len(header))]
    line = lambda r: "  ".join(f"{v:<{w}}" if i == 0 else f"{v:>{w}}" for i, (v, w) in enumerate(zip(r, widths)))
    text = "\n".join([line(header)] + [line(r) for r in rows] + [line(footer), ""] + summary
                     + ([_table(density)] if density else []))
    data = {"composition": {r.symbol: r.atoms for r in res.rows}, "molar_mass": res.molar_mass,
            "atom_percent": {r.symbol: r.atom_percent for r in res.rows},
            "weight_percent": {r.symbol: r.weight_percent for r in res.rows}, "notes": res.notes}
    if p.mass:
        data["mass"] = {r.symbol: r.mass for r in res.rows}
        data["moles"] = res.moles
    if density:
        data["density"] = p.z_units * res.molar_mass / (chemistry.NA * p.cell_volume * 1e-24)
    return ToolResult(text=text, data=data)


# ------------------------------------------------------------------------------------------ form factors
@params
class FormFactorParams:
    elements: list[str] = param(label="Elements", positional=True, help="symbols, atomic numbers or ranges: Si O 1-8")
    radiation: Literal["e", "x", "both"] = param("e", label="Radiation", short="r", help="electrons, X-rays or both")
    s: list[float] = param([0.0, 0.1, 0.25, 0.5, 1.0, 2.0], label="sin(theta)/lambda", unit="1/A", min=0, max=2,
                           help="values at which the factors are listed")
    u: float = param(0.0, label="Displacement U", unit="A2", min=0, help="isotropic mean-square displacement (electrons)")
    parameters: Path | None = param(None, label="Parameter file",
                                    help="JSON {symbol: [[a1..a5],[b1..b5]]} instead of the built-in Peng table")
    plot: Path | None = param(None, label="Plot", kind="file_out", help="image of f(s)")
    smax: float = param(2.0, label="Plot up to", unit="1/A", min=0.01, max=2)


@tool("formfactor", params=FormFactorParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Form factors")
def formfactor(session, p: FormFactorParams) -> ToolResult:
    """Atomic form factors f(s): electrons (Peng et al., ITC 4.3.2.2) and/or X-rays (ITC 6.1.1.4), Z = 1-98."""
    try:
        symbols = [symbol_of(z) for z in parse_element_list(" ".join(p.elements))]
        params_ = load_parameter_file(p.parameters) if p.parameters else PENG2
        s = np.array(p.s, dtype=float)
        kinds = {"e": ["e"], "x": ["x"], "both": ["x", "e"]}[p.radiation]
        tables = {k: {el: (scattering_factor(el, s, p.u, params_) if k == "e" else xray_factor(el, s))
                      for el in symbols} for k in kinds}
        if p.plot:
            from ...plotting.misc import formfactor_figure
            formfactor_figure(symbols, p.smax, p.u, radiation=p.radiation).savefig(p.plot, dpi=150)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    parts = []
    for k in kinds:
        lines = [("electrons, f in A" if k == "e" else "X-rays, f in electrons"),
                 "  s (1/A) " + "".join(f"{el:>10}" for el in symbols)]
        for i, sv in enumerate(s):
            lines.append(f"{sv:9.3f} " + "".join(f"{tables[k][el][i]:10.4f}" for el in symbols))
        parts.append("\n".join(lines))
    data = {"s": s.tolist(), "f": {el: v.tolist() for el, v in tables.get("e", {}).items()},
            "f_xray": {el: v.tolist() for el, v in tables.get("x", {}).items()}}
    return ToolResult(text="\n\n".join(parts), data=data)


@params
class ContrastParams:
    a: str = param(label="Element A", positional=True)
    b: str = param(label="Element B", positional=True)
    smax: float = param(0.75, label="Upper limit of sin(theta)/lambda", unit="1/A", min=0.01, max=2)
    plot: Path | None = param(None, label="Plot", kind="file_out", help="image of f(A)/f(B)")


@tool("contrast", params=ContrastParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Contrast of two elements")
def contrast(session, p: ContrastParams) -> ToolResult:
    """Ratio f(A)/f(B) of the form factors of two elements for X-rays and electrons."""
    try:
        a, b = parse_element_list(p.a)[0], parse_element_list(p.b)[0]
        header, rows, (mean_x, mean_e) = calc.contrast_table(a, b, p.smax)
        if p.plot:
            from ...plotting.misc import contrast_figure
            contrast_figure(a, b, p.smax).savefig(p.plot, dpi=150)
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    lines = ["  ".join(f"{v:>{w}}" for v, w in zip(r, widths)) for r in [header] + rows]
    lines.append(f"mean ratio for 0 <= s <= {p.smax:g} 1/A: X-rays {mean_x:.4g}, electrons {mean_e:.4g}")
    return ToolResult(text="\n".join(lines), data={"mean_ratio_xray": mean_x, "mean_ratio_electrons": mean_e})


# ------------------------------------------------------------------------------------------ interaction range
@params
class InteractionParams:
    voltages: list[float] = param(label="Acceleration voltages", unit="kV", positional=True, min=1)
    formula: str = param("", label="Formula", short="f", help="e.g. 'K Al3 Si3 O12 H2' or 'Fe3O4'")
    density: float | None = param(None, label="Density", unit="g/cm3", min=1e-6)
    cell_volume: float | None = param(None, label="Cell volume", unit="A3", min=1,
                                      help="with --z-units: density from the unit cell")
    z_units: float | None = param(None, label="Formula units per cell (Z)", min=0.01)
    atomic_number: float | None = param(None, label="Z (override)", min=1, help="average atomic number")
    atomic_weight: float | None = param(None, label="A (override)", unit="g/mol", min=0.1)
    classical: bool = param(False, label="Without relativistic correction", help="eq. 9 instead of eq. 10")


@tool("interaction-range", params=InteractionParams, group="physics", category="Physics", inputs=False, gui=False,
      title="Electron interaction range")
def interaction_range(session, p: InteractionParams) -> ToolResult:
    """Kanaya-Okayama range of electrons in a material (approximate size of the interaction volume)."""
    try:
        comp = chemistry.parse_formula(p.formula) if p.formula.strip() else None
        z = p.atomic_number or (chemistry.average_atomic_number(comp) if comp else None)
        a = p.atomic_weight or (chemistry.average_atomic_weight(comp) if comp else None)
        rho = p.density
        if rho is None and comp and p.cell_volume and p.z_units:
            rho = chemistry.density_from_cell(comp, p.z_units, p.cell_volume)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    if z is None or a is None:
        raise ToolError("give a formula, or --atomic-number and --atomic-weight")
    if rho is None:
        raise ToolError("the density is needed: give --density, or --cell-volume with --z-units")
    lines = [f"average Z {z:.3f}, average atomic weight {a:.3f} g/mol, density {rho:.4f} g/cm3",
             "    U/kV   range/um"]
    ranges = []
    for v in p.voltages:
        r = float(physics.kanaya_okayama(v * 1000, z, a, rho, relativistic=not p.classical)) * 1e6
        ranges.append(r)
        lines.append(f"{v:8g} {r:10.4f}")
    lines.append("Empirical estimate (Kanaya & Okayama 1972, 10-1000 kV); for compounds with average Z and A.")
    return ToolResult(text="\n".join(lines), data={"Z": z, "A": a, "density": rho, "range_um": ranges})
