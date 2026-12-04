"""JANA m50 (structure-independent settings): cell, space group, symmetry operations, refinement commands."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

CENTERING = {
    "P": [], "A": [(0, .5, .5)], "B": [(.5, 0, .5)], "C": [(.5, .5, 0)], "I": [(.5, .5, .5)],
    "F": [(0, .5, .5), (.5, 0, .5), (.5, .5, 0)],
    "R": [(2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)],          # obverse setting, hexagonal axes
}
_TERM = re.compile(r"[+-]?[xyz]|[+-]?\d+/\d+|[+-]?\d*\.\d+|[+-]?\d+")


@dataclass
class SymOp:
    text: str                       # as written in the m50, e.g. '-x+1/2 y z'
    rotation: np.ndarray            # 3x3 integer matrix R: x' = R x + t
    translation: np.ndarray         # fractional translation t (3,)


@dataclass
class M50:
    path: Path
    title: str = ""
    cell: Tuple[float, ...] = ()
    space_group: str = ""
    space_group_number: Optional[int] = None
    lattice: str = "P"
    symmetry: List[SymOp] = field(default_factory=list)
    centering: List[Tuple[float, float, float]] = field(default_factory=list)
    z_units: Optional[float] = None
    formula: str = ""
    refine: List[str] = field(default_factory=list)       # lines of the refine block
    cycles: Optional[int] = None


def parse_symop(text: str) -> SymOp:
    """'-x -y+1/2 z+1/2' (three blank separated components) or 'x,y,z' -> SymOp."""
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError(f"symmetry operation needs three components: {text!r}")
    rot = np.zeros((3, 3), dtype=int)
    trans = np.zeros(3)
    for i, comp in enumerate(parts):
        for term in _TERM.findall(comp.lower()):
            if term[-1] in "xyz":
                rot[i, "xyz".index(term[-1])] += -1 if term.startswith("-") else 1
            else:
                trans[i] += float(Fraction(term))
    return SymOp(text.strip(), rot, trans % 1.0)


def read_m50(path) -> M50:
    path = Path(path)
    m = M50(path=path)
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        key, _, rest = line.partition(" ")
        rest = rest.strip()
        if key == "title":
            m.title = rest
        elif key == "cell":
            m.cell = tuple(float(v) for v in rest.split()[:6])
        elif key == "spgroup":
            parts = rest.split()
            m.space_group = parts[0]
            m.space_group_number = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        elif key == "lattice":
            m.lattice = rest[:1].upper() or "P"
        elif key == "symmetry":
            m.symmetry.append(parse_symop(rest))
        elif key == "unitsnumb":
            m.z_units = float(rest.split()[0])
        elif key == "atlist":
            m.formula = rest
        elif key == "refine":
            block = []
            for ln in lines[i + 1:]:
                if ln.startswith("end refine"):
                    break
                block.append(ln)
            m.refine = block
            text = " ".join(block)
            c = re.search(r"\bcycles\s+(\d+)", text)
            m.cycles = int(c.group(1)) if c else None
    if not m.cell:
        raise ValueError(f"{path.name}: no 'cell' line found")
    if not m.symmetry:
        m.symmetry.append(parse_symop("x y z"))
    m.centering = [tuple(v) for v in CENTERING.get(m.lattice, CENTERING.get(m.space_group[:1].upper(), []))]
    return m
