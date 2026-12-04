"""Crystal orientations from the orientation matrices of several data sets (cif_pets files).

The orientation matrix OM holds a*, b*, c* as columns in the laboratory frame (x || tilt axis, y, z || beam).
Plotting a*, b*, c* of many crystals in one frame shows preferred orientation: a cluster of one axis means
the crystals lie on the grid in a preferred way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

from ..core import diffraction as dif
from ..core.datasets import Dataset
from ..core.lattice import direction_angles, unit_cell_parameters


@dataclass
class OrientationSet:
    names: List[str]
    axes: np.ndarray               # (n, 3, 3): [data set, axis (a*, b*, c*), x/y/z], unit vectors
    reference: str                 # 'zero' (OM as stored) or 'mid' (rotated to the middle frame)


def _label(ds: Dataset) -> str:
    if ds.meta.origin:
        return ds.meta.origin.stem.replace("_dyn", "")
    return f"Block {ds.block_id}"


def reciprocal_axes(ds: Dataset, reference: str = "zero") -> np.ndarray:
    """(3, 3) unit vectors a*, b*, c* of one data set. reference='mid' rotates the crystal to the goniometer
    angles of the middle frame instead of alpha = beta = 0."""
    if ds.meta.om is None:
        raise ValueError(f"{ds.label()}: no orientation matrix")
    om = np.asarray(ds.meta.om, dtype=float)
    if reference == "mid" and ds.frames is not None and len(ds.frames):
        mid = ds.frames.iloc[len(ds.frames) // 2]
        rot = dif.goniometer_rotation(float(mid["alpha"]), float(mid.get("beta", 0.0)))
        om = rot @ om
    elif reference not in ("zero", "mid"):
        raise ValueError("reference must be 'zero' or 'mid'")
    cols = om.T                                                   # row i = axis i
    return cols / np.linalg.norm(cols, axis=1, keepdims=True)


def orientation_set(datasets: Sequence[Dataset], reference: str = "zero") -> OrientationSet:
    usable = [ds for ds in datasets if ds.meta.om is not None]
    if not usable:
        raise ValueError("none of the data sets has an orientation matrix")
    return OrientationSet([_label(ds) for ds in usable], np.stack([reciprocal_axes(ds, reference) for ds in usable]),
                          reference)


def equal_area_projection(vectors: np.ndarray, axial: bool = True) -> np.ndarray:
    """Lambert equal-area (Schmidt) projection onto the x-y plane of the upper hemisphere.
    With `axial` the vectors are treated as lines (v and -v are the same): vectors with z < 0 are inverted."""
    v = np.asarray(vectors, dtype=float).reshape(-1, 3)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    if axial:
        v = np.where(v[:, 2:3] < 0, -v, v)
    scale = np.sqrt(2.0 / (1.0 + np.clip(v[:, 2], -1 + 1e-12, 1)))
    return v[:, :2] * scale[:, None]


def cell_table(datasets: Sequence[Dataset]) -> pd.DataFrame:
    """Unit cell parameters from the orientation matrix (and the cell written in the file, if any) and the angles
    between the reciprocal axes and x, y, z."""
    rows = []
    for ds in datasets:
        if ds.meta.om is None:
            continue
        c = unit_cell_parameters(ds.meta.om)
        ang = direction_angles(ds.meta.om, 1)
        row = {"name": _label(ds), "a": c["a"], "b": c["b"], "c": c["c"], "alpha": c["alpha"], "beta": c["beta"],
               "gamma": c["gamma"], "V": c["V"], "frames": 0 if ds.frames is None else len(ds.frames),
               "a*_xyz": tuple(ang[0]), "b*_xyz": tuple(ang[1]), "c*_xyz": tuple(ang[2])}
        if ds.meta.cell:
            row["file_cell"] = tuple(ds.meta.cell)
        rows.append(row)
    return pd.DataFrame(rows)
