"""JANA m40 (atoms): read atom sites for maps, VESTA export and occupancy edits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class Atom:
    label: str
    occupancy: float
    xyz: Tuple[float, float, float]
    adp: Tuple[float, ...]                    # (Uiso,) or (U11, U22, U33, U12, U13, U23)

    def as_tuple(self):
        """LABEL occ x y z *U, the layout the VESTA writer takes."""
        return (self.label, self.occupancy, *self.xyz, *self.adp)


def read_m40(path) -> List[Atom]:
    """Atoms of an m40 file (no s.u.s, no modulated structures)."""
    lines = Path(path).read_text().splitlines()
    if not lines:
        raise ValueError(f"{path}: empty file")
    n_atoms = int(lines[0][:5])
    atoms: List[Atom] = []
    for i, line in enumerate(lines):
        if line[:1].isupper():                                # atom line
            adps = [float(lines[i + 1][j * 9:(j + 1) * 9]) for j in range(6)]
            if sum(adps[1:]) == 0:
                adps = adps[:1]                               # isotropic
            atoms.append(Atom(line[0:9].rstrip(), float(line[18:27]),
                              (float(line[27:36]), float(line[36:45]), float(line[45:54])), tuple(adps)))
        elif len(atoms) == n_atoms or "s.u. block" in line or line.startswith("--------------"):
            break
    return atoms
