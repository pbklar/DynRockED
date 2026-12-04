"""VESTA project files (*.vesta): structure (from m40 atoms), unit cell, electron density map link and
isosurface levels. Port of XX/Vesta.py."""
from __future__ import annotations

from typing import Optional, Sequence

from ..core.chemistry import label_to_element

BONDS = """SBOND
  1     H     O    1.20000    2.10000  0  0  0  0  5  0.150  0.200 180 180 180
  2     O     H    0.00000    1.20000  0  1  0  0  1  0.150  0.200 180 180 180
  3     N     H    0.00000    1.20000  0  1  0  0  1  0.150  0.200 180 180 180
  4     C     H    0.00000    1.20000  0  1  0  0  1  0.150  0.200 180 180 180
  5     C     O    0.00000    1.97249  0  2  1  0  1  0.150  0.200 180 180 180
  6     C     C    0.00000    1.89002  0  2  0  0  1  0.150  0.200 180 180 180
  7     C     N    0.00000    1.79202  0  2  1  0  1  0.150  0.200 180 180 180
  8     C     S    0.00000    2.15002  0  2  0  0  1  0.150  0.200 180 180 180
  9    Na     O    0.00000    2.95693  0  1  1  0  1  0.150  0.200 180 180 180
 10    Al     O    0.00000    2.10740  0  1  1  0  1  0.150  0.200 180 180 180
 11    Si     O    0.00000    1.99002  0  1  1  0  1  0.150  0.200 180 180 180
 12     P     O    0.00000    2.08646  0  1  1  0  1  0.150  0.200 180 180 180
 13    Co     O    0.00000    2.40493  0  1  1  0  1  0.150  0.200 180 180 180
 14     B     F    0.00000    1.76646  0  1  1  0  1  0.150  0.200 180 180 180
  0 0 0 0
"""


def vesta_file(title: str = "VESTA", unitcell: Sequence[float] = (), atoms: Sequence[Sequence] = (),
               ciflink: Optional[str] = None, xplorlink: Optional[str] = None,
               isosurface: Sequence[float] = ()) -> str:
    """Text of a VESTA file. `atoms`: tuples (label, occ, x, y, z) or (label, occ, x, y, z, Uiso) or
    (label, occ, x, y, z, u11, u22, u33, u12, u13, u23). The structure is written in P1."""
    text = "#VESTA_FORMAT_VERSION 3.3.0\n\n\nCRYSTAL\n\nTITLE\n" + title + "\n\n"
    text += "GROUP\n1 1 P 1\n"
    text += "SYMOP\n 0.000000  0.000000  0.000000  1  0  0   0  1  0   0  0  1   1\n -1.0 -1.0 -1.0  0 0 0  0 0 0  0 0 0\n"
    if ciflink:
        text += "IMPORT_STRUCTURE\n" + ciflink + "\n\n"
    if xplorlink:
        text += "IMPORT_DENSITY 1\n+1.000000 " + xplorlink + "\n\n"
    if len(unitcell):
        text += "CELLP\n" + ("{:10.6f} " * 6).format(*unitcell)[:-1]
        text += "\n  0.000000   0.000000   0.000000   0.000000   0.000000   0.000000\n"
    if atoms:
        structure = idp = adp = ""
        for i, atom in enumerate(atoms):
            if len(atom) not in (5, 6, 11):
                raise ValueError(f"5, 6 or 11 site parameters needed (label occ x y z [Uiso | u11 u22 u33 u12 u13 u23]): {atom}")
            ident = f"{i + 1:>3d} "
            label = f"{atom[0]:>10s} "
            structure += (ident + f"{label_to_element(atom[0]):>2s} " + label + f"{atom[1]:7.4f} "
                          + ("{:10.6f} " * 3).format(*atom[2:5]) + "   1a       1\n"
                          + "                            0.000000   0.000000   0.000000  0.00\n")
            if len(atom) == 6:
                idp += ident + label + f"{atom[5]:9.6f}\n"
                adp += ident + label + (f"{0:10.5f} " * 6) + "\n"      # six zeros: otherwise VESTA mixes up ADPs
            elif len(atom) == 11:
                idp += ident + label + f"{sum(atom[5:8]) / 3:9.6f}\n"
                adp += ident + label + ("{:10.5f} " * 6).format(*atom[5:11]) + "\n"
        text += "STRUC\n" + structure + "  0 0 0 0 0 0 0\n"
        if idp:
            text += "THERI 1\n" + idp + "  0 0 0\n"
        if adp:
            text += "THERM\n" + adp + "  0 0 0 0 0 0 0 0\n"
        text += BONDS
    if len(isosurface):
        text += "\nSTYLE\nISURF\n"
        for i, level in enumerate(isosurface):
            color = "255 " * (3 - i) + "  0 " * i if 0 <= i <= 3 else "  0   0 255"
            text += f"{i + 1:>3d}   1 {level:10.4f} {color}127 255\n"
        text += "  0   0   0   0\n"
    return text
