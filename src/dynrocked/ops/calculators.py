"""The calculators of the Physics tab (and of `dynrocked physics ...`) as plain functions that return result rows.

A row is (label, value text, unit). Numbers are formatted as on the author's web page: 7 significant digits,
powers of ten as '× 10⁻⁵'. Invalid input raises ValueError with a message meant for the user.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ..core import chemistry, particles as pt
from ..core.constants import NA
from ..core.formfactors import scattering_factor, xray_factor
from ..core.chemistry import symbol_of

Row = Tuple[str, str, str]
_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def fmt(x: float, digits: int = 7) -> str:
    """7 significant digits; very small or large numbers as 'm × 10ⁿ'."""
    if x is None or not math.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e7:
        mantissa, exponent = f"{x:.5e}".split("e")
        return f"{mantissa} × 10{str(int(exponent)).translate(_SUP)}"
    return f"{float(f'{x:.{digits}g}'):.{digits}g}"


# ------------------------------------------------------------------------------------------ particles
def particle_rows(name: str, given: str, value: float, unit: Optional[str] = None) -> Tuple[List[Row], pt.State]:
    """Wavelength, energy, speed, gamma (and the interaction constant of electrons) from one given quantity."""
    p = pt.particle(name)
    state = pt.State(pt.kinetic_energy(name, given, value, unit), p.rest_energy)
    if not state.T > 0 or not math.isfinite(state.T):
        raise ValueError("No valid result for this input.")
    e_value, e_unit = pt.best_energy(state.T)
    lam = state.wavelength
    if p.rest_energy == 0:
        return [("Energy", fmt(e_value), e_unit), ("Wavelength λ", fmt(lam * 100), "pm"), ("", fmt(lam), "Å"),
                ("Speed v", fmt(pt.C), "m/s"), ("β = v/c", "1", "")], state
    rows = [("Kinetic energy", fmt(e_value), e_unit), ("Wavelength λ (relativistic)", fmt(lam * 100), "pm"),
            ("", fmt(lam), "Å"), ("Speed v", fmt(state.beta * pt.C), "m/s"), ("β = v/c", fmt(state.beta), ""),
            ("Lorentz factor γ", fmt(state.gamma), "")]
    if name == "electron":
        rows.append(("Interaction constant σ", fmt(state.interaction_constant), "rad V⁻¹ nm⁻¹"))
    dev = (state.wavelength_classic / lam - 1) * 100
    dev_text = f"{dev:.1f}" if abs(dev) >= 0.1 else fmt(dev)
    rows += [("λ, non-relativistic formula", fmt(state.wavelength_classic * 100),
              f"pm ({'+' if dev >= 0 else ''}{dev_text} %)"),
             ("v/c, non-relativistic formula", fmt(state.beta_classic),
              "(exceeds c)" if state.beta_classic >= 1 else "")]
    return rows, state


def speed_curve(rest_energy: float, n: int = 161):
    """(T in keV, relativistic v/c, classical v/c) from 0.001 to 10 rest energies (log spaced)."""
    t = np.logspace(np.log10(rest_energy * 1e-3), np.log10(rest_energy * 10), n)
    pc = np.sqrt(t * (t + 2 * rest_energy))
    return t, pc / (t + rest_energy), np.sqrt(2 * t / rest_energy)


# ------------------------------------------------------------------------------------------ Bragg, detector
def bragg_rows(wavelength: float, given: str, value: float) -> List[Row]:
    theta = pt.bragg_theta(wavelength, given, value)
    d = wavelength / (2 * math.sin(theta))
    return [("θ", fmt(math.degrees(theta)), "°"), ("2θ", fmt(2 * math.degrees(theta)), "°"),
            ("2θ", fmt(2000 * theta), "mrad"), ("d", fmt(d), "Å"), ("d* = 1/d", fmt(1 / d), "Å⁻¹"),
            ("q = 2π d*", fmt(2 * math.pi / d), "Å⁻¹")]


def detector_rows(pixel_um: float, camera_length_mm: float, wavelength: float,
                  pixels: Optional[float] = None) -> List[Row]:
    rows = [("Reciprocal-space sampling (aperpixel)",
             fmt(pt.sampling_per_pixel(pixel_um, camera_length_mm, wavelength)), "Å⁻¹ / pixel")]
    if pixels is not None and pixels > 0:
        two_theta, dstar = pt.at_distance(pixels, pixel_um, camera_length_mm, wavelength)
        rows += [(f"At {fmt(pixels)} px from the direct beam: 2θ", fmt(two_theta * 1000), "mrad"),
                 ("d* (exact)", fmt(dstar), "Å⁻¹"), ("d", fmt(1 / dstar), "Å")]
    return rows


def aperpixel_rows(pixel_um: float, camera_length_mm: Optional[float], wavelength: float, binning: int = 1,
                   current: Optional[float] = None, a_pets: Optional[float] = None,
                   a_ref: Optional[float] = None) -> List[Row]:
    """PETS2 Aperpixel = pixel size / (λ · camera length) for a physical pixel size and the binning of the stored
    images. With the Aperpixel of a PETS2 job (`current`): the effective camera length it implies; with a cell
    parameter as refined by PETS2 (`a_pets`) and its reference value (`a_ref`): the corrected Aperpixel
    (cell parameters scale with 1/Aperpixel)."""
    if not binning >= 1:
        raise ValueError("The binning must be 1 or more.")
    if not (pixel_um > 0 and wavelength > 0):
        raise ValueError("Please enter positive values for pixel size and λ.")
    p = pixel_um * binning
    rows: List[Row] = [("Wavelength λ", fmt(wavelength), "Å"), ("Pixel size of the stored images", fmt(p), "µm")]
    if camera_length_mm is not None:
        rows.append(("Aperpixel = p / (λ L)", fmt(pt.sampling_per_pixel(p, camera_length_mm, wavelength)),
                     "Å⁻¹ / pixel"))
    if current is not None:
        rows.append(("Effective camera length of the current Aperpixel", fmt(pt.camera_length_for(current, p, wavelength)),
                     "mm"))
    if a_pets is not None or a_ref is not None:
        if current is None or not (a_pets and a_ref and a_pets > 0 and a_ref > 0):
            raise ValueError("The correction needs the current Aperpixel and both cell parameters (PETS2, reference).")
        corrected = current * a_pets / a_ref
        hint = "decrease" if corrected < current else "increase"
        rows += [("Corrected Aperpixel = Aperpixel · a(PETS2) / a(reference)", fmt(corrected), f"Å⁻¹ / pixel ({hint})"),
                 ("Effective camera length after the correction", fmt(pt.camera_length_for(corrected, p, wavelength)),
                  "mm")]
    return rows


# ------------------------------------------------------------------------------------------ composition
def composition_table(formula: str, total_mass: Optional[float] = None, unit: str = "g"):
    """(header, rows, footer, summary lines, result) for the composition table."""
    res = chemistry.composition(formula, total_mass, unit)
    sig = lambda v: f"{float(f'{v:.5g}'):g}"
    header = ["Element", "Atoms per formula unit", "Atom %", "Weight %"] + ([f"Mass ({unit})"] if total_mass else [])
    rows = [[r.symbol, sig(r.atoms), f"{r.atom_percent:.2f}", f"{r.weight_percent:.2f}"]
            + ([sig(r.mass)] if total_mass else []) for r in res.rows]
    footer = ["Total", sig(res.atoms), "100.00", "100.00"] + ([sig(total_mass)] if total_mass else [])
    summary = [f"Molar mass M = {res.molar_mass:.3f} g/mol",
               f"Mass of one formula unit M/N_A = {fmt(res.unit_mass_g)} g"]
    if res.moles is not None:
        summary.append(f"Amount of formula units n = m/M = {sig(res.moles)} mol")
    return header, rows, footer, summary + res.notes, res


def density_rows(molar_mass: float, volume: float, z_units: float) -> List[Row]:
    """rho = Z M / (N_A V) with V in A^3."""
    if not (volume > 0 and z_units > 0):
        raise ValueError("V and Z must be positive numbers.")
    cell_mass = z_units * molar_mass / NA
    return [("Mass of the unit cell content (Z formula units)", fmt(cell_mass), "g"),
            ("Density ρ", f"{float(f'{cell_mass / (volume * 1e-24):.5g}'):g}", "g/cm³")]


# ------------------------------------------------------------------------------------------ form factors
CONTRAST_S = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2)


def contrast_table(a: int, b: int, s_max: float):
    """Rows of f_X(A), f_X(B), ratio, f_e(A), f_e(B), ratio at standard sin(theta)/lambda values <= s_max,
    and the mean ratios over 0..s_max (X-rays, electrons)."""
    s = np.linspace(0, s_max, 201)
    mean_x = float(np.mean(xray_factor(a, s) / xray_factor(b, s)))
    mean_e = float(np.mean(scattering_factor(a, s) / scattering_factor(b, s)))
    n4 = lambda v: f"{float(f'{v:.4g}'):g}"
    rows = []
    for v in (x for x in CONTRAST_S if x <= s_max + 1e-9):
        xa, xb = float(xray_factor(a, v)), float(xray_factor(b, v))
        ea, eb = float(scattering_factor(a, v)), float(scattering_factor(b, v))
        rows.append([f"{v:.2f}", n4(1 / (2 * v)) if v else "∞", n4(xa), n4(xb), n4(xa / xb), n4(ea), n4(eb), n4(ea / eb)])
    sa, sb = symbol_of(a), symbol_of(b)
    header = ["sin θ/λ (Å⁻¹)", "d (Å)", f"f_X({sa})", f"f_X({sb})", "ratio X", f"f_e({sa}) (Å)", f"f_e({sb}) (Å)", "ratio e"]
    return header, rows, (mean_x, mean_e)
