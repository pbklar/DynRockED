"""Lattice / orientation-matrix helpers (successor of the lattice part of dynrockmath.py).

The orientation matrix OM is a 3x3 array whose columns are the reciprocal
lattice vectors a*, b*, c* (as in JANA and PETS).
"""
import numpy as np


def unit_cell_parameters(om) -> dict:
    """Direct unit cell (a, b, c in A; angles in deg; V in A^3) from the orientation matrix."""
    om = np.asarray(om, dtype=float)
    a_s, b_s, c_s = om[:, 0], om[:, 1], om[:, 2]
    vs = a_s @ np.cross(b_s, c_s)
    a_d = np.cross(b_s, c_s) / vs
    b_d = np.cross(c_s, a_s) / vs
    c_d = np.cross(a_s, b_s) / vs
    a, b, c = (np.linalg.norm(v) for v in (a_d, b_d, c_d))
    ang = lambda u, v, lu, lv: float(np.degrees(np.arccos(u @ v / (lu * lv))))
    return {"a": float(a), "b": float(b), "c": float(c),
            "alpha": ang(b_d, c_d, b, c), "beta": ang(c_d, a_d, c, a), "gamma": ang(a_d, b_d, a, b),
            "V": float(1 / vs)}


def direction_cosines(om) -> np.ndarray:
    """3x3 array; row i = direction cosines of the i-th reciprocal axis with x, y, z."""
    om = np.asarray(om, dtype=float)
    cols = om.T
    return cols / np.linalg.norm(cols, axis=1, keepdims=True)


def direction_angles(om, decimals=2) -> np.ndarray:
    return np.round(np.degrees(np.arccos(direction_cosines(om))), decimals)
