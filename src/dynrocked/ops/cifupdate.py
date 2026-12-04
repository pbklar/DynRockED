"""Update the CIF written by JANA2020 after a dynamical refinement (port of dyn+cif.py).

Adds a description of the dynamical refinement (thickness, thickness model, R factors of every data block and of
the merged data), fills statistics fields that JANA leaves '?' (multi-block refinements: JANA writes only the first
block), the acceleration voltage from the wavelength, removes empty loops and unwanted fields, and fills in
instrument information given by the user.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..core.physics import voltage_from_wavelength
from ..io.m50 import M50
from .merged_stats import OBS_SIGMA, m83_table, merge_equivalents
from .symmetry import reciprocal_matrices

log = logging.getLogger("dynrocked")

PRESETS: Dict[str, Dict[str, str]] = {
    "generic-ed": {
        "_diffrn_standards_number": "0", "_diffrn_source": "'transmission electron microscope'",
        "_diffrn_radiation_source": "'LaB6'", "_diffrn_measurement_device_type": "'TEM'",
        "_diffrn_detector": "''", "_diffrn_measurement_method": "'continuous-rotation 3D electron diffraction'"},
    "eldico-ed1": {
        "_diffrn_standards_number": "0", "_diffrn_source": "'electron diffractometer'",
        "_diffrn_radiation_source": "'LaB6'", "_diffrn_measurement_device_type": "'ELDICO ED-1'",
        "_diffrn_detector": "'hybrid-pixel detector, DECTRIS Quadro'",
        "_diffrn_measurement_method": "'continuous-rotation 3D electron diffraction'"},
}
DEFAULT_REMOVE = ("_diffrn_standards_interval_count", "_diffrn_standards_interval_time", "_diffrn_standards_decay_%",
                  "_diffrn_radiation_monochromator", "_diffrn_source_power", "_diffrn_source_current")


# ---------------------------------------------------------------------------------------- R factors
def with_amplitudes(df: pd.DataFrame) -> pd.DataFrame:
    """Add Fo, Fc, Fsigma from Io, Ic, Isigma the way JANA treats strong and weak reflections."""
    out = df.copy()
    io, isg = out["Io"].to_numpy(float), out["Isigma"].to_numpy(float)
    strong = io >= 0.01 * isg
    out["Fo"] = np.sqrt(np.clip(io, 0, None))
    out["Fc"] = np.sqrt(np.clip(out["Ic"].to_numpy(float), 0, None))
    out["Fsigma"] = np.where(strong, isg / (2 * np.sqrt(np.where(strong & (io > 0), io, 1.0))), 5 * np.sqrt(isg))
    return out


def calc_r_factors(df: pd.DataFrame, instability: float = 0.01) -> dict:
    """Robs, Rall, wRobs, wRall, Nobs, Nall; observed = Io > 3 sigma(Io); weights 1/sqrt(Fsigma^2 + (u Fo)^2)."""
    d = df if "Fsigma" in df and "Fo" in df else with_amplitudes(df)
    obs = d["Io"] > OBS_SIGMA * d["Isigma"]
    fo, fc = d["Fo"], d["Fc"]
    var = d["Fsigma"] ** 2 + (instability * fo) ** 2
    w = pd.Series(np.where(var > 0, 1 / np.sqrt(var.where(var > 0, 1.0)), 0.0), index=d.index)

    def r(mask):
        return float((fo[mask] - fc[mask]).abs().sum() / fo[mask].abs().sum()) if mask.any() else float("nan")

    def wr(mask):
        return float(np.sqrt(((w[mask] * (fo[mask] - fc[mask])) ** 2).sum() / ((w[mask] * fo[mask]) ** 2).sum())) \
            if mask.any() else float("nan")

    every = pd.Series(True, index=d.index)
    return {"Robs": r(obs), "Rall": r(every), "wRobs": wr(obs), "wRall": wr(every), "Nobs": int(obs.sum()),
            "Nall": int(len(d))}


# ---------------------------------------------------------------------------------------- text of the details
def refinement_details(m83: Dict[int, pd.DataFrame], m42: dict, m50: M50) -> str:
    """The text for _refine_special_details (starts with ';', without the closing ';')."""
    df = with_amplitudes(m83_table(m83))
    cfg, frames = m42["config"], pd.DataFrame(m42["frames"])
    block_of = np.repeat(np.arange(1, len(cfg["nzones"]) + 1), cfg["nzones"])[:len(frames)]
    frames["block"] = block_of
    text = ";\nCalculated intensities based on dynamical theory of electron diffraction.\n"
    blocks = sorted(set(df["block"]))
    text += f"Number of individual data blocks in refinement: {len(blocks)}\n"
    text += "Block     Thickness     Nobs    Nall    Robs    Rall   wRall\n"
    for b in blocks:
        t = set(frames.loc[frames["block"] == b, "thickness"])
        if len(t) == 1:
            thickness = f"{t.pop():>13.2f}"
        elif t:
            thickness = f"{min(t):.0f}<t<{max(t):.0f}".rjust(13)
        else:
            thickness = " " * 13
        r = calc_r_factors(df[df["block"] == b])
        text += f"{b:5} {thickness} {r['Nobs']:>8}{r['Nall']:>8d}{r['Robs']:>8.4f}{r['Rall']:>8.4f}{r['wRall']:>8.4f}\n"
    text += "Thickness given in Angstrom.\n"
    tokens = " ".join(m42.get("header", [m42.get("commands", "")])).split()
    if "thickmodel" in tokens and tokens.index("thickmodel") + 1 < len(tokens):
        text += (f"A crystal with a thickness distribution of a '{tokens[tokens.index('thickmodel') + 1]}' is assumed.\n"
                 "The refined thickness corresponds to the maximum thickness of the shape.\n")
    else:
        text += "A block-shaped crystal with constant thickness is assumed.\n"
    if any(cfg["tiltcorr"]):
        text += "The effective crystal thickness was adapted based on the goniometer angle.\n"
    else:
        text += "The effective crystal thickness was assumed to be independent of the goniometer angle.\n"

    r = calc_r_factors(df)
    n_unique = len(df[["h", "k", "l"]].drop_duplicates())
    text += f"""
Refinement statistics relevant for the non-linear least-squares minimisation of wR(all):
Number of reflections in refinement (obs/all):   {r['Nobs']} / {r['Nall']}
Number of reflections present more than once:    {r['Nall'] - n_unique}
Number of reflections unique in point group 1:   {n_unique}
Robs:   {r['Robs']:6.4f}
Rall:   {r['Rall']:6.4f}
wRall:  {r['wRall']:6.4f}
"""
    mr = calc_r_factors(merge_equivalents(df, reciprocal_matrices(m50)))
    text += f"""
Post-refinement analysis of symmetrically-equivalent reflections:
Number of unique reflections (obs/all): {mr['Nobs']} / {mr['Nall']}
MRobs:  {mr['Robs']:6.4f}
MRall:  {mr['Rall']:6.4f}
MwRall: {mr['wRall']:6.4f}
"""
    return text


# ---------------------------------------------------------------------------------------- the CIF itself
@dataclass
class CifUpdate:
    text: str
    log: List[str] = field(default_factory=list)
    voltage: Optional[float] = None
    statistics: Dict[str, str] = field(default_factory=dict)


def _tag(line: str) -> Optional[str]:
    parts = line.split()
    return parts[0] if parts else None


def update_cif(cif_text: str, m83: Dict[int, pd.DataFrame], m42: dict, m50: M50,
               replace: Optional[Dict[str, str]] = None, remove: Sequence[str] = DEFAULT_REMOVE,
               author_name: str = "", author_email: str = "") -> CifUpdate:
    lines = cif_text.splitlines(keepends=True)
    notes: List[str] = []
    df = with_amplitudes(m83_table(m83))
    details = refinement_details(m83, m42, m50)

    jana_version = next((ln for ln in lines if ln.startswith("_audit_creation_method")), "")
    if "data_I\n" in lines:                                    # drop most of the data_global part
        del lines[:max(0, lines.index("data_I\n") - 2)]
    else:
        notes.append("'data_I' not found: the global header was kept")

    n_parameters = wavelength = None
    voltage = None
    empty_loops = []
    for i, line in enumerate(lines):
        if line == "loop_\n":
            j = 2
            while i + j < len(lines) and (lines[i + j][1:2] == "_" or lines[i + j][:1] == "_"):
                j += 1
            if i + j < len(lines) and set(lines[i + j].strip().replace(" ", "")) == {"?"}:
                empty_loops.append((i, i + j, lines[i + 1].strip()))
        elif line.startswith("_refine_ls_number_parameters"):
            n_parameters = int(line.split()[1])
        elif line.startswith("_diffrn_radiation_wavelength"):
            wavelength = float(line.split()[1])
            voltage = round(float(voltage_from_wavelength(wavelength * 1e-10)) / 1e4) * 1e4
        elif line == " _refln_index_h\n":
            break
    for start, stop, label in reversed(empty_loops):
        notes.append(f"removed empty loop {label}")
        del lines[start:stop + 1]

    remove_tags = set(remove)
    kept = []
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] in remove_tags and parts[1] == "?":
            notes.append(f"removed {parts[0]}")
            continue
        kept.append(line)
    lines = kept

    pending = dict(replace or {})
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 2 and parts[0] in pending and parts[1] == "?":
            lines[i] = line.replace("?", pending.pop(parts[0]), 1)
    notes += [f"not found (or already filled in): {tag}" for tag in pending]

    r = calc_r_factors(df)
    if n_parameters is not None and len(df) > n_parameters:
        gof_all = math.sqrt(float(((df["Fweight"] * (df["Fc"] - df["Fo"])) ** 2).sum()) / (len(df) - n_parameters))
        obs = df["Io"] > OBS_SIGMA * df["Isigma"]
        sub = df[obs]
        gof_obs = (math.sqrt(float(((sub["Fweight"] * (sub["Fc"] - sub["Fo"])) ** 2).sum()) / (len(sub) - n_parameters))
                   if len(sub) > n_parameters else float("nan"))
    else:
        gof_all = gof_obs = float("nan")
    update = {"_reflns_number_total": str(r["Nall"]), "_reflns_number_gt": str(r["Nobs"]),
              "_reflns_threshold_expression": "'I>3\\s(I)'", "_refine_ls_R_factor_gt": f"{r['Robs']:.4f}",
              "_refine_ls_wR_factor_gt": f"{r['wRobs']:.4f}", "_refine_ls_R_factor_all": f"{r['Rall']:.4f}",
              "_refine_ls_wR_factor_ref": f"{r['wRall']:.4f}", "_refine_ls_number_reflns": str(r["Nall"])}
    if voltage is not None:
        update["_diffrn_source_voltage"] = f"{voltage:.0f}"
    if gof_all == gof_all:
        update["_refine_ls_goodness_of_fit_ref"] = f"{gof_all:.2f}"
        update["_refine_ls_goodness_of_fit_gt"] = f"{gof_obs:.2f}"

    special = None
    for i, line in enumerate(lines):
        if line == " _refln_index_h\n":
            break
        if line == "_refine_special_details\n":
            special = i
        elif len(line.split()) == 2 and line.split()[0] in update:
            tag, old = line.split()
            lines[i] = line.replace(old, update[tag], 1)
    if special is not None and special + 2 < len(lines) and lines[special + 1] == "; ?\n" and lines[special + 2] == ";\n":
        lines[special + 1] = details
    elif special is not None:
        notes.append("_refine_special_details already has content: not replaced")

    author = ""
    if author_name:
        author += f"_publ_contact_author_name                '{author_name}'\n"
    if author_email:
        author += f"_publ_contact_author_email               '{author_email}'\n"
    if author:
        lines.insert(0, author + "\n")
    header = ("\n#=======================================================================\ndata_global\n"
              "#=======================================================================\n\n" + jana_version)
    lines.insert(0, header)

    out: List[str] = []
    for line in lines:                                          # no run of more than one empty line
        if line == "\n" and out and out[-1] == "\n":
            continue
        out.append(line)
    return CifUpdate("".join(out), notes, voltage, update)
