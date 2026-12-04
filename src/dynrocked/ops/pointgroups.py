"""Laue classes and lattice centrings as PETS2 uses them, for completeness statistics without space-group operators.

PETS2 only knows the Laue class (for frame scaling and the statistics in the *.logfi file) and the lattice centring
of the cell (`cellCentering` in the *.pts2 file). `laue_symmetry` builds an object with the same attributes the
functions in dynrocked.ops.symmetry read from an m50 (`cell`, `symmetry`, `centering`, `space_group`), so the JANA and
the PETS2 statistics share one implementation. The Laue classes are numbered as in the *.pts2 file
(`integrationmode fit 1 5 ...`: 5 = mmm); trigonal and hexagonal classes use hexagonal axes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..io.m50 import CENTERING, SymOp

# order of the Laue classes in PETS2 (statistics table of the *.logfi file and the number in `integrationmode`)
LAUE_CLASSES = ("-1", "2/m", "112/m", "2/m11", "mmm", "4/m", "4/mmm", "-3", "-31m", "-3m1", "6/m", "6/mmm",
                "m-3", "m-3m")
LAUE_LABELS = {"-1": "-1 (triclinic)", "2/m": "2/m (monoclinic, b unique)", "112/m": "112/m (monoclinic, c unique)",
               "2/m11": "2/m11 (monoclinic, a unique)", "mmm": "mmm (orthorhombic)", "4/m": "4/m (tetragonal)",
               "4/mmm": "4/mmm (tetragonal)", "-3": "-3 (trigonal)", "-31m": "-31m (trigonal)",
               "-3m1": "-3m1 (trigonal)", "6/m": "6/m (hexagonal)", "6/mmm": "6/mmm (hexagonal)",
               "m-3": "m-3 (cubic)", "m-3m": "m-3m (cubic)"}
CENTERINGS = CENTERING                       # P A B C I F R (R: obverse, hexagonal axes)

_M = lambda *rows: np.array(rows, dtype=int)
_2X, _2Y, _2Z = _M([1, 0, 0], [0, -1, 0], [0, 0, -1]), _M([-1, 0, 0], [0, 1, 0], [0, 0, -1]), _M([-1, 0, 0], [0, -1, 0], [0, 0, 1])
_4Z = _M([0, -1, 0], [1, 0, 0], [0, 0, 1])
_3Z = _M([0, -1, 0], [1, -1, 0], [0, 0, 1])                 # hexagonal axes: (x, y, z) -> (-y, x-y, z)
_6Z = _M([1, -1, 0], [1, 0, 0], [0, 0, 1])                  # (x, y, z) -> (x-y, x, z)
_2_110 = _M([0, 1, 0], [1, 0, 0], [0, 0, -1])               # (y, x, -z): the 2-fold of 321 (-> -3m1)
_2_1M10 = _M([0, -1, 0], [-1, 0, 0], [0, 0, -1])            # (-y, -x, -z): the 2-fold of 312 (-> -31m)
_3_111 = _M([0, 0, 1], [1, 0, 0], [0, 1, 0])                # (z, x, y)
_GENERATORS: Dict[str, List[np.ndarray]] = {
    "-1": [], "2/m": [_2Y], "112/m": [_2Z], "2/m11": [_2X], "mmm": [_2X, _2Y], "4/m": [_4Z], "4/mmm": [_4Z, _2X],
    "-3": [_3Z], "-31m": [_3Z, _2_1M10], "-3m1": [_3Z, _2_110], "6/m": [_6Z], "6/mmm": [_6Z, _2_110],
    "m-3": [_2Z, _2X, _3_111], "m-3m": [_4Z, _2X, _3_111]}


def laue_rotations(laue: str) -> List[np.ndarray]:
    """All rotation matrices (direct space) of a Laue class, the inversion included."""
    if laue not in _GENERATORS:
        raise ValueError(f"unknown Laue class {laue!r}; known: {', '.join(LAUE_CLASSES)}")
    group = [np.eye(3, dtype=int), -np.eye(3, dtype=int)]
    todo = list(_GENERATORS[laue])
    while todo:
        g = todo.pop()
        if any(np.array_equal(g, m) for m in group):
            continue
        group.append(g)
        todo += [g @ m for m in group] + [m @ g for m in group]
    return group


def laue_from_number(number: int) -> Optional[str]:
    """Laue class of the PETS2 number (1 = -1 ... 14 = m-3m); None for 0 (no Laue class chosen)."""
    return LAUE_CLASSES[number - 1] if 1 <= number <= len(LAUE_CLASSES) else None


@dataclass
class PointSymmetry:
    """Duck type of dynrocked.io.m50.M50 for the functions of dynrocked.ops.symmetry: Laue class + centring + cell."""
    cell: Tuple[float, ...]
    laue: str
    lattice: str = "P"
    symmetry: List[SymOp] = field(default_factory=list)
    centering: List[Tuple[float, float, float]] = field(default_factory=list)

    @property
    def space_group(self) -> str:
        return f"{self.lattice} {self.laue}"


def laue_symmetry(laue: str, centering: str = "P", cell: Sequence[float] = (1, 1, 1, 90, 90, 90)) -> PointSymmetry:
    lattice = (centering or "P").strip().upper()[:1]
    if lattice not in CENTERINGS:
        raise ValueError(f"unknown lattice centring {centering!r}; known: {', '.join(CENTERINGS)}")
    ops = [SymOp("", r, np.zeros(3)) for r in laue_rotations(laue)]
    return PointSymmetry(tuple(float(v) for v in cell), laue, lattice, ops, [tuple(v) for v in CENTERINGS[lattice]])


def ideal_cell(cell: Sequence[float], laue: str) -> Tuple[float, ...]:
    """The cell with the metric the Laue class requires (equal lengths and fixed angles averaged/set), so that
    symmetry-equivalent reflections have the same d*."""
    a, b, c, al, be, ga = (float(v) for v in cell)
    if laue in ("2/m",):
        al = ga = 90.0
    elif laue == "112/m":
        al = be = 90.0
    elif laue == "2/m11":
        be = ga = 90.0
    elif laue == "mmm":
        al = be = ga = 90.0
    elif laue in ("4/m", "4/mmm"):
        a = b = (a + b) / 2
        al = be = ga = 90.0
    elif laue in ("-3", "-31m", "-3m1", "6/m", "6/mmm"):
        a = b = (a + b) / 2
        al, be, ga = 90.0, 90.0, 120.0
    elif laue in ("m-3", "m-3m"):
        a = b = c = (a + b + c) / 3
        al = be = ga = 90.0
    elif laue not in LAUE_CLASSES:
        raise ValueError(f"unknown Laue class {laue!r}")
    return a, b, c, al, be, ga
