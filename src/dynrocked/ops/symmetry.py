"""Space-group symmetry in reciprocal space: equivalent reflections, systematic absences, the set of
theoretically possible unique reflections. Works on the operations read from an m50 (dynrocked.io.m50)."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from ..io.m50 import M50

_OFFSET = 512                    # |h| < 512 assumed when packing hkl into one integer key
_BASE = 2 * _OFFSET + 1


def reciprocal_matrices(m50: M50, friedel: bool = False) -> List[np.ndarray]:
    """Integer matrices M with h' = M h for every symmetry operation (centring translations do not change hkl).
    With `friedel` the inversion is added, so h and -h are equivalent."""
    mats = [np.rint(np.linalg.inv(op.rotation.T)).astype(int) for op in m50.symmetry]
    if friedel:
        mats += [-m for m in mats]
    return mats


def pack(hkl: np.ndarray) -> np.ndarray:
    """One integer per (h, k, l); sorting the keys sorts the reflections by h, then k, then l."""
    hkl = np.asarray(hkl, dtype=np.int64)
    return ((hkl[..., 0] + _OFFSET) * _BASE + (hkl[..., 1] + _OFFSET)) * _BASE + (hkl[..., 2] + _OFFSET)


def unpack(key: np.ndarray) -> np.ndarray:
    key = np.asarray(key, dtype=np.int64)
    l = key % _BASE - _OFFSET
    k = (key // _BASE) % _BASE - _OFFSET
    h = key // (_BASE * _BASE) - _OFFSET
    return np.stack([h, k, l], axis=-1)


def equivalent_key(hkl: np.ndarray, mats: Sequence[np.ndarray]) -> np.ndarray:
    """Key of the representative (smallest key) of every reflection's equivalence class."""
    hkl = np.asarray(hkl, dtype=np.int64).reshape(-1, 3)
    if np.abs(hkl).max(initial=0) >= _OFFSET:
        raise ValueError("Miller indices too large")
    keys = np.stack([pack(hkl @ m.T) for m in mats], axis=1)           # (n, n_ops)
    return keys.min(axis=1)


def systematic_absences(hkl: np.ndarray, m50: M50, tol: float = 1e-6) -> np.ndarray:
    """Boolean mask of reflections that are systematically absent (centring, screw axes, glide planes).
    A reflection with R^T h = h is absent if h.t is not an integer for that operation."""
    hkl = np.asarray(hkl, dtype=np.int64).reshape(-1, 3)
    absent = np.zeros(len(hkl), dtype=bool)
    for tc in m50.centering:
        frac = hkl @ np.asarray(tc)
        absent |= np.abs(frac - np.rint(frac)) > tol
    for op in m50.symmetry:
        invariant = np.all(hkl @ op.rotation == hkl, axis=1)
        frac = hkl @ op.translation
        absent |= invariant & (np.abs(frac - np.rint(frac)) > tol)
    return absent


def reciprocal_metric(cell: Sequence[float]) -> np.ndarray:
    """Reciprocal metric tensor G* (d*^2 = h G* h) from a, b, c, alpha, beta, gamma."""
    a, b, c, al, be, ga = cell
    al, be, ga = np.radians([al, be, ga])
    g = np.array([[a * a, a * b * np.cos(ga), a * c * np.cos(be)],
                  [a * b * np.cos(ga), b * b, b * c * np.cos(al)],
                  [a * c * np.cos(be), b * c * np.cos(al), c * c]])
    return np.linalg.inv(g)


def dstar(hkl: np.ndarray, cell: Sequence[float]) -> np.ndarray:
    hkl = np.asarray(hkl, dtype=float).reshape(-1, 3)
    return np.sqrt(np.einsum("ni,ij,nj->n", hkl, reciprocal_metric(cell), hkl))


def possible_unique(m50: M50, dstar_max: float, friedel: bool = False) -> np.ndarray:
    """Keys of all unique, non-absent reflections with 0 < d* <= dstar_max (representative hkl of each class)."""
    a, b, c = m50.cell[:3]
    hmax, kmax, lmax = (int(np.ceil(dstar_max * v)) + 1 for v in (a, b, c))
    if (2 * hmax + 1) * (2 * kmax + 1) * (2 * lmax + 1) > 5e7:
        raise ValueError(f"resolution limit d* = {dstar_max:.2f} 1/A is too high for this cell "
                         "(more than 5e7 reflections would have to be generated)")
    h, k, l = np.meshgrid(np.arange(-hmax, hmax + 1), np.arange(-kmax, kmax + 1), np.arange(-lmax, lmax + 1),
                          indexing="ij")
    hkl = np.stack([h.ravel(), k.ravel(), l.ravel()], axis=1)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    hkl = hkl[dstar(hkl, m50.cell) <= dstar_max]
    hkl = hkl[~systematic_absences(hkl, m50)]
    return np.unique(equivalent_key(hkl, reciprocal_matrices(m50, friedel)))
