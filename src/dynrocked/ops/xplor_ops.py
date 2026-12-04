"""Operations on XPLOR maps: statistics and noise level (sigma), and cutting a map down to the volume around
the atoms of the asymmetric unit (ports of XPLOR_sigma.py, XPLOR_histogram.py, X40plorEXPANSE.py)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ..io.m40 import Atom
from ..io.xplor import POTENTIAL_FACTOR, XplorMap

log = logging.getLogger("dynrocked")
FWHM_TO_SIGMA = 2.35482            # 2 sqrt(2 ln 2)


@dataclass
class MapStatistics:
    n: int
    minimum: float
    maximum: float
    mean: float
    sigma: float                    # sample standard deviation of all values
    rmsd: float
    sigma_fwhm: float               # sigma from the FWHM of the value histogram (nan if not determinable)
    sigma_used: float               # the one to use for contour levels

    def levels(self, multiples: Sequence[float] = (2, 3, 5)) -> Tuple[float, ...]:
        return tuple(m * self.sigma_used for m in multiples)


def histogram_sigma(values: np.ndarray, bins: int = 500) -> float:
    """Sigma from the full width at half maximum of the histogram of the map values (the noise peak)."""
    counts, edges = np.histogram(values, bins=bins)
    full = counts.max()
    half = full / 2
    left = right = None
    state = "LEFT"
    for i in range(bins - 2):
        if state == "LEFT":
            if counts[i] < half <= counts[i + 1]:
                left = 0.5 * (edges[i] + edges[i + 1])
            if counts[i] == full:
                state = "RIGHT"
        elif counts[i] >= half > counts[i + 1]:
            right = 0.5 * (edges[i] + edges[i + 1])
            break
    if left is None or right is None:
        return float("nan")
    return (right - left) / FWHM_TO_SIGMA


def statistics(values: np.ndarray, bins: int = 500) -> MapStatistics:
    v = np.asarray(values, dtype=float).ravel()
    if v.size < 2:
        raise ValueError("a map needs at least two values")
    sigma_d = float(v.std(ddof=1))
    sigma_f = histogram_sigma(v, bins)
    used = sigma_d if not np.isfinite(sigma_f) or 2 * sigma_f < sigma_d else sigma_f   # strong deviation: use the distribution
    return MapStatistics(v.size, float(v.min()), float(v.max()), float(v.mean()), sigma_d,
                         float(np.sqrt((v ** 2).mean())), sigma_f, used)


def to_electron_units(values, factor: float = POTENTIAL_FACTOR):
    """JANA potential values -> e/A (multiplication by the 'CINTHIA' factor)."""
    return np.asarray(values) * factor


# ---------------------------------------------------------------------------------------- cutting
@dataclass
class CutResult:
    map: XplorMap
    atoms: List[tuple]              # adapted (label, occ, x, y, z, *adp)
    cell: Tuple[float, ...]
    ranges: List[dict]


def _metric(cell) -> np.ndarray:
    a, b, c, al, be, ga = cell
    al, be, ga = np.radians([al, be, ga])
    return np.array([[a * a, a * b * np.cos(ga), a * c * np.cos(be)],
                     [a * b * np.cos(ga), b * b, b * c * np.cos(al)],
                     [a * c * np.cos(be), b * c * np.cos(al), c * c]])


def cut_around_atoms(xmap: XplorMap, atoms: Sequence[Atom], limit: float = 1.8, ignore_prefix: str = "B") -> CutResult:
    """New map with the grid of the asymmetric unit extended by `limit` Angstrom along a, b and c. Values farther
    than `limit` from every atom are set to zero. The map is re-expressed in a shifted, shrunken cell, and the
    atom coordinates are transformed accordingly (the result can be shown together with the new atoms in VESTA).
    Atoms whose label starts with `ignore_prefix` are not used (dummy atoms; as in the original program 'B' -
    this also skips real boron, barium, bromine ... so pass '' if there are none)."""
    if any(s != 0 for s in xmap.start) or any(e != n - 1 for e, n in zip(xmap.stop, xmap.grid)):
        raise ValueError("only maps covering the whole cell (grid index 0 .. N-1) can be cut")

    def used(label: str) -> bool:
        return not (ignore_prefix and label.startswith(ignore_prefix))

    sites = {a.xyz for a in atoms if used(a.label)}
    if not sites:
        raise ValueError("no atoms to cut around")
    xyz = np.array(sorted(sites))
    cell, n0 = xmap.cell, xmap.grid
    steps_true, steps, ranges = [], [], []
    for i in range(3):
        lo, hi = xyz[:, i].min(), xyz[:, i].max()
        start, end = lo - limit / cell[i], hi + limit / cell[i]
        first, last = int(round(start * n0[i])), int(round(end * n0[i]))
        true = np.arange(first, last + 1)
        steps_true.append(true)
        steps.append(true % n0[i])
        ranges.append({"axis": "xyz"[i], "asym": (lo, hi), "extended": (start, end), "first": first, "last": last})
    nn = [len(s) for s in steps_true]

    new_cell = tuple(nn[i] / n0[i] * cell[i] for i in range(3)) + tuple(cell[3:])
    gg = _metric(new_cell)
    new_atoms = []
    for a in atoms:
        frac = [(a.xyz[i] * n0[i] - steps_true[i][0]) / nn[i] for i in range(3)]
        new_atoms.append((a.label, a.occupancy, *frac, *a.adp))
    centres = np.array(sorted({tuple(t[2:5]) for t in new_atoms if used(t[0])}))

    nx, ny, nz = nn
    fx = np.arange(nx) / nx
    fy = np.arange(ny) / ny
    values = np.zeros((nz, ny, nx))
    gx, gy = np.meshgrid(fx, fy)
    plane = np.stack([gx.ravel(), gy.ravel()], axis=1)                 # (ny*nx, 2)
    limit2 = limit ** 2
    for z0 in range(nz):
        pts = np.column_stack([plane, np.full(len(plane), z0 / nz)])   # fractional positions of this z section
        d = pts[:, None, :] - centres[None, :, :]                      # (npts, natoms, 3)
        dist2 = np.einsum("pai,ij,paj->pa", d, gg, d)
        near = (dist2 < limit2).any(axis=1).reshape(ny, nx)
        source = xmap.values[steps[2][z0]][np.ix_(steps[1], steps[0])]
        values[z0] = np.where(near, source, 0.0)
    out = XplorMap("CUT_newABC_" + xmap.title, (nx, ny, nz), (0, 0, 0), (nx - 1, ny - 1, nz - 1), new_cell,
                   values, xmap.axis_order)
    log.info("Map cut to %dx%dx%d grid points", nx, ny, nz)
    return CutResult(out, new_atoms, new_cell, ranges)
