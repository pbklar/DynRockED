"""PETS2 files: dyn.cif_pets reader and writer (ported from DynRock zones.py / reflections.py /
dynrockcomponents.export_cif_pets).
(rprof*: dynrocked.io.rprof; still TODO: dyntmp, ptsopt readers)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from ..core.datasets import BlockMeta, Dataset
from ..core.lattice import unit_cell_parameters

log = logging.getLogger("dynrocked")

_CELL_KEYS = ("_diffrn_radiation_wavelength",) + tuple(
    f"_diffrn_orient_matrix_UB_{r}{c}" for r in (1, 2, 3) for c in (1, 2, 3))
_CELL_PARAMS = tuple(f"_cell_length_{x}" for x in "abc") + tuple(f"_cell_angle_{x}" for x in ("alpha", "beta", "gamma"))


def split_value_su(text: str) -> Tuple[float, float]:
    """'5.84168(30)' -> (5.84168, 0.0003);  '12.5' -> (12.5, 0)."""
    if "(" not in text:
        return float(text), 0.0
    value, su = text.split("(")
    value = value.strip()
    decimals = len(value) - value.index(".") - 1 if "." in value else 0
    return float(value), float(su.replace(")", "")) * 10 ** -decimals


def _read_loops(lines: List[str]):
    """Yield (labels, rows) for every `loop_` block; rows = lists of split tokens."""
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            labels = []
            while i < n and lines[i].startswith("_"):
                labels.append(lines[i].strip())
                i += 1
            rows = []
            while i < n:
                tokens = lines[i].split()
                if len(tokens) == len(labels):
                    rows.append(tokens)
                elif "*****" in lines[i]:
                    log.warning("failed to import reflection line: %s", lines[i].strip())
                else:
                    break
                i += 1
            yield labels, rows
        else:
            i += 1


def read_cif_pets(path) -> Dataset:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    params, sus, details, geometry = {}, {}, "", None
    for line in lines:
        parts = line.split()
        if parts and parts[0] == "_diffrn_zone_axis_id":        # header done (an earlier loop_ may hold q vectors)
            break
        if parts and (parts[0] in _CELL_KEYS or parts[0] in _CELL_PARAMS):
            params[parts[0]], sus[parts[0]] = split_value_su(parts[1])
        elif ":" in line:
            details += line + "\n"
            if line.startswith("data collection geometry:"):
                geometry = line.split(":")[1]

    zone_tab = refl_tab = None
    for labels, rows in _read_loops(lines):
        if "_diffrn_zone_axis_id" in labels:
            zone_tab = pd.DataFrame(rows, columns=labels)
        elif "_refln_index_h" in labels:
            refl_tab = pd.DataFrame(rows, columns=labels)
    if zone_tab is None or refl_tab is None:
        raise ValueError(f"{path}: zone or reflection loop not found")

    def z(name, dtype=float):                     # older PETS2 versions write no omega (and no scale) per frame
        col = "_diffrn_zone_axis_" + name
        return zone_tab[col].astype(dtype) if col in zone_tab else pd.Series(0.0, index=zone_tab.index)

    frames = pd.DataFrame({
        "zone_id": z("id", int), "alpha": z("alpha"), "beta": z("beta"), "omega": z("omega"),
        "phi": z("precession_angle"), "u": z("u"), "v": z("v"), "w": z("w")})
    if "_diffrn_zone_axis_scale" in zone_tab:
        frames["scale"] = z("scale")
    r = lambda name, dtype=float: refl_tab["_refln_" + name].astype(dtype)
    reflections = pd.DataFrame({
        "h": r("index_h", int), "k": r("index_k", int), "l": r("index_l", int),
        "Io": r("intensity_meas"), "Isigma": r("intensity_sigma"), "zone_id": r("zone_axis_id", int)})
    satellites = sorted(c for c in refl_tab.columns if c.startswith("_refln_index_m_"))
    for i, c in enumerate(satellites, 1):                        # modulated structures: satellite indices m1, m2, ...
        reflections.insert(2 + i, f"m{i}", refl_tab[c].astype(int))

    om = np.array([[params[f"_diffrn_orient_matrix_UB_{i}{j}"] for j in (1, 2, 3)] for i in (1, 2, 3)])
    has_cell = all(k in params for k in _CELL_PARAMS)
    cell = tuple(params[k] for k in _CELL_PARAMS) if has_cell else None
    cell_su = tuple(sus[k] for k in _CELL_PARAMS) if has_cell else None
    meta = BlockMeta(origin=Path(path), source_block_id=1, source_format="cif_pets", cell=cell, cell_su=cell_su,
                     wavelength=params["_diffrn_radiation_wavelength"], om=om, details=details,
                     geometry=None if geometry is None else
                     ("continuous" if "continuous" in geometry else "precession"))
    return Dataset(meta, frames, reflections)


def load_cif_pets(path) -> List[Dataset]:
    return [read_cif_pets(path)]


def write_cif_pets(ds: Dataset, path, comment: str | None = None) -> Path:
    """Write header, frame table and reflection table in the layout PETS2/JANA import expects."""
    meta, frames, refl = ds.meta, ds.frames, ds.reflections
    if meta.om is None or meta.wavelength is None:
        raise ValueError("orientation matrix and wavelength are required to write cif_pets")
    cell = unit_cell_parameters(meta.om)
    cell_fmt = "{:20}{:10.5f}\n"
    out = ["data_pets_dynrocked_export\n"]
    out += [cell_fmt.format(f"_cell_length_{x}", cell[x]) for x in "abc"]
    out += [cell_fmt.format(f"_cell_angle_{x}", cell[x]) for x in ("alpha", "beta", "gamma")]
    out += [cell_fmt.format("_cell_volume", cell["V"]),
            "_diffrn_radiation_wavelength {:7.5f}\n".format(meta.wavelength)]
    out += ["{:27}{:9.5f}\n".format(f"_diffrn_orient_matrix_UB_{r + 1}{c + 1}", meta.om[r, c])
            for r in range(3) for c in range(3)]
    if meta.details:
        out.append("_diffrn_measurement_details\n;\n" + meta.details + ";\n")
    out.append(f"\n# Original file: {meta.origin}")
    if comment:
        out.append("\n# " + comment.replace("\n", "\n# "))

    out.append("\n\nloop_\n" + "".join(f"_diffrn_zone_axis_{n}\n" for n in (
        "id", "u", "v", "w", "precession_angle", "alpha", "beta", "omega", "scale")))
    col = lambda name, default: frames[name].to_numpy() if name in frames else np.full(len(frames), default)
    u, v, w, om_, sc = col("u", 0.0), col("v", 0.0), col("w", 0.0), col("omega", 0.0), col("scale", 1.0)
    zone_fmt = "{:>4d}" + "{:9.5f}" * 3 + "{:10.3f}" * 5 + "\n"
    for i, zid in enumerate(frames["zone_id"]):
        out.append(zone_fmt.format(int(zid), u[i], v[i], w[i], frames["phi"].iat[i], frames["alpha"].iat[i],
                                   frames["beta"].iat[i], om_[i], sc[i]))   # scale needed by JANA import

    sats = [c for c in refl.columns if c[:1] == "m" and c[1:].isdigit()]          # satellite indices m1, m2, ...
    out.append("\n\nloop_\n" + "".join(f"_refln_{n}\n" for n in (
        "index_h", "index_k", "index_l", *[f"index_m_{c[1:]}" for c in sats], "intensity_meas", "intensity_sigma",
        "zone_axis_id")))
    refl_fmt = "{:>4d}" * (3 + len(sats)) + "{:12.2f}" * 2 + "{:>6d}\n"
    for row in refl[["h", "k", "l", *sats, "Io", "Isigma", "zone_id"]].itertuples(index=False):
        *idx, io, sg, zid = row
        out.append(refl_fmt.format(*(int(i) for i in idx), io, sg, int(zid)))
    path = Path(path)
    path.write_text("".join(out))
    log.info("cif_pets file written: %s", path)
    return path
