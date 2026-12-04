"""XPLOR/CNS formatted maps as written by JANA (Fourier maps, electrostatic potential).

Layout: blank line, '1', title, 'NX AMIN AMAX NY BMIN BMAX NZ CMIN CMAX', 'a b c alpha beta gamma', 'ZYX',
then for every z section a line with its index followed by the values (x fastest, then y), 6 per line in E12.5.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np

_FLOAT = re.compile(r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?|[-+]?\d+\.(?:[EeDd][-+]?\d+)?")
# JANA's potential-to-e/A factor ("CINTHIA factor", derived from 4 pi eps0 / (e sigma) ...)
POTENTIAL_FACTOR = 3.32491847
POTENTIAL_FACTOR_OLD = 3.32367


@dataclass
class XplorMap:
    title: str
    grid: Tuple[int, int, int]                 # nx, ny, nz
    start: Tuple[int, int, int]                # first grid index along a, b, c
    stop: Tuple[int, int, int]                 # last grid index (inclusive)
    cell: Tuple[float, float, float, float, float, float]
    values: np.ndarray = field(repr=False)     # shape (nz, ny, nx)
    axis_order: str = "ZYX"


def read_xplor(path) -> XplorMap:
    lines = Path(path).read_text().splitlines()
    if len(lines) < 8:
        raise ValueError(f"{path}: not an XPLOR file (too short)")
    try:
        g = [int(v) for v in lines[3].split()]
        cell = tuple(float(v) for v in lines[4].replace("D", "E").split())
        if len(g) != 9 or len(cell) != 6:
            raise ValueError
    except ValueError:
        raise ValueError(f"{path}: unexpected XPLOR header (grid line / cell line)") from None
    nx, ny, nz = g[0], g[3], g[6]
    values: list = []
    for line in lines[6:]:
        if "E" in line or "e" in line:                         # a data line; z index lines have no exponent
            values.extend(_FLOAT.findall(line))
    arr = np.array([float(v.replace("D", "E")) for v in values])
    if arr.size != nx * ny * nz:
        raise ValueError(f"{path}: expected {nx * ny * nz} values, found {arr.size}")
    return XplorMap(lines[2].strip(), (nx, ny, nz), (g[1], g[4], g[7]), (g[2], g[5], g[8]), cell,
                    arr.reshape(nz, ny, nx), lines[5].strip() or "ZYX")


def format_xplor(m: XplorMap) -> str:
    nz = m.grid[2]
    out = ["", "    1", m.title,
           "".join(f"{n:8d}{a:8d}{b:8d}" for n, a, b in zip(m.grid, m.start, m.stop)),
           "".join(f"{c:12.4E}" for c in m.cell), m.axis_order]
    for z in range(nz):
        out.append(f"{z:8d}")
        flat = m.values[z].reshape(-1)
        for i in range(0, flat.size, 6):
            out.append("".join(f"{v:12.5E}" for v in flat[i:i + 6]))
    return "\n".join(out) + "\n"


def write_xplor(m: XplorMap, path) -> Path:
    path = Path(path)
    path.write_text(format_xplor(m))
    return path
