"""Completeness of several PETS2 data sets combined (to choose which crystals to merge).

The reflections come from <job>.cif_pets (the kinematical list PETS2 writes with "finalize integration"; one line
per measured reflection), or from <job>_dyn.cif_pets if that is all there is. PETS2 knows no space group: the
symmetry is a Laue class (equivalent reflections; Friedel pairs are equivalent) and the lattice centring of the
cell (absences); screw axes and glide planes are ignored, as in the PETS2 statistics. Only main reflections are
counted (satellites of modulated structures are skipped).

d* of all reflections (measured and possible) comes from one cell: the mean cell of the chosen data sets with the
metric of the Laue class, so the shells of all data sets are the same and a reflection and its equivalents fall
into the same shell. A data set whose cell differs from the others is reported. The data sets must be indexed in the same setting (PETS2 indexes each crystal on
its own: an axis swap or, for Laue classes lower than the lattice symmetry, a twin-related indexing gives a too
low combined completeness).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..io import pts as ptsio
from ..io.pets import read_cif_pets
from .merged_stats import shell_statistics
from .pointgroups import LAUE_CLASSES, ideal_cell, laue_symmetry
from .symmetry import dstar, equivalent_key, possible_unique, reciprocal_matrices, systematic_absences, unpack

CELL_TOLERANCE = 0.02            # relative difference of a, b, c from the mean cell that gives a warning
ANGLE_TOLERANCE = 1.0            # degrees


@dataclass
class PetsReflections:
    """Reflections of one PETS2 data set with what the completeness needs to know about it."""
    label: str
    path: Path                                  # the cif_pets file
    reflections: pd.DataFrame                   # h k l Io Isigma (main reflections only)
    cell: tuple
    dstar_max: Optional[float] = None           # from the *.pts2 settings
    laue: Optional[str] = None                  # Laue class PETS2 used (integrationmode)
    centering: str = "P"
    dynamic: bool = False                       # read from <job>_dyn.cif_pets
    satellites: int = 0                         # satellite reflections skipped
    pts: Optional[Path] = None


def _pts_for_cif(cif: Path) -> Optional[Path]:
    stem = cif.stem[:-4] if cif.stem.endswith("_dyn") else cif.stem
    for ext in ptsio.EXTENSIONS:
        if (cif.parent / f"{stem}{ext}").is_file():
            return cif.parent / f"{stem}{ext}"
    return None


def read_pets_reflections(path) -> PetsReflections:
    """A PETS2 job (*.pts2: its <job>.cif_pets) or a cif_pets file (settings from the *.pts2 next to it)."""
    path = Path(path)
    if path.suffix.lower() in ptsio.EXTENSIONS:
        pts, cif = path, ptsio.kinematic_cif_pets(path)
        if cif is None:
            raise FileNotFoundError(f"{path.name}: no {path.stem}.cif_pets yet (finalize the integration in PETS2)")
    else:
        cif, pts = path, _pts_for_cif(path)
    if not cif.is_file():
        raise FileNotFoundError(f"file not found: {cif}")
    ds = read_cif_pets(cif)
    refl = ds.reflections
    sats = [c for c in refl.columns if c[:1] == "m" and c[1:].isdigit()]
    main = (refl[sats] == 0).all(axis=1) if sats else pd.Series(True, index=refl.index)
    settings, item = ({}, None) if pts is None else (ptsio.read_settings(pts), ptsio.cell_item(pts))
    cell = ds.meta.cell or (item.cell if item else None)
    if cell is None:
        raise ValueError(f"{cif.name}: no cell parameters")
    dmax = settings.get("dstarmax")
    return PetsReflections(
        label=(pts or cif).stem.removesuffix("_dyn"), path=cif,
        reflections=refl.loc[main, ["h", "k", "l", "Io", "Isigma"]].reset_index(drop=True), cell=tuple(cell),
        dstar_max=dmax if isinstance(dmax, float) else None, laue=ptsio.laue_class(settings),
        centering=(item.centering if item else "P") or "P", dynamic=cif.stem.endswith("_dyn"),
        satellites=int((~main).sum()), pts=pts)


def mean_cell(sets: Sequence[PetsReflections]) -> tuple:
    return tuple(float(v) for v in np.mean([s.cell for s in sets], axis=0))


def cell_warnings(sets: Sequence[PetsReflections]) -> List[str]:
    """Data sets whose cell differs from the mean cell (other setting, other phase, wrong calibration)."""
    if len(sets) < 2:
        return []
    ref = np.array(mean_cell(sets))
    out = []
    for s in sets:
        c = np.array(s.cell)
        rel = np.abs(c[:3] / ref[:3] - 1)
        ang = np.abs(c[3:] - ref[3:])
        if rel.max() > CELL_TOLERANCE or ang.max() > ANGLE_TOLERANCE:
            out.append(f"{s.label}: cell {' '.join(f'{v:.3f}' for v in c[:3])} {' '.join(f'{v:.1f}' for v in c[3:])} "
                       f"differs from the mean cell (other setting or axis order?)")
    return out


@dataclass
class CompletenessResult:
    shells: pd.DataFrame                        # combined data: one row per shell + 'all'
    single: Dict[str, pd.DataFrame]             # each data set alone (same shells)
    summary: pd.DataFrame                       # per data set: reflections, unique, completeness alone, only here
    laue: str
    centering: str
    cell: tuple
    dstar_max: float
    notes: List[str] = field(default_factory=list)

    @property
    def completeness(self) -> float:
        return float(self.shells.iloc[-1]["completeness"])


def combined_completeness(sets: Sequence[PetsReflections], laue: Optional[str] = None, centering: Optional[str] = None,
                          dstar_max: Optional[float] = None, shells: int = 10, spacing: str = "volume",
                          ) -> CompletenessResult:
    """Completeness of the union of the data sets by resolution shell, of each data set alone, and how many
    unique reflections only one data set contributes. Laue class, centring and d*max default to those of the
    first data set (its *.pts2 settings)."""
    if not sets:
        raise ValueError("choose at least one data set")
    laue = laue or next((s.laue for s in sets if s.laue), None) or "-1"
    if laue not in LAUE_CLASSES:
        raise ValueError(f"unknown Laue class {laue!r}; known: {', '.join(LAUE_CLASSES)}")
    centering = (centering or sets[0].centering or "P").upper()
    cell = ideal_cell(mean_cell(sets), laue)
    sym = laue_symmetry(laue, centering, cell)
    if dstar_max is None:
        given = [s.dstar_max for s in sets if s.dstar_max]
        dstar_max = max(given) if given else None
    frames = []
    for i, s in enumerate(sets):
        df = s.reflections[["h", "k", "l", "Io", "Isigma"]].copy()
        df["dstar"] = dstar(df[["h", "k", "l"]].to_numpy(), cell)
        df["set"] = i
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    if dstar_max is None:
        dstar_max = float(data["dstar"].max())
    if not dstar_max > 0:
        raise ValueError("d*max must be positive")
    possible = dstar(unpack(possible_unique(sym, dstar_max)), cell)
    resolution = 1.0 / dstar_max
    combined = shell_statistics(data, sym, shells, resolution, spacing=spacing, possible_dstar=possible)
    single = {s.label: shell_statistics(data[data["set"] == i], sym, shells, resolution, spacing=spacing,
                                        possible_dstar=possible) for i, s in enumerate(sets)}

    hkl = data[["h", "k", "l"]].to_numpy()
    keep = (data["dstar"].to_numpy() <= dstar_max * (1 + 1e-12)) & ~systematic_absences(hkl, sym)
    keys = pd.DataFrame({"key": equivalent_key(hkl[keep], reciprocal_matrices(sym)), "set": data["set"].to_numpy()[keep]})
    owners = keys.drop_duplicates().groupby("key")["set"].nunique()
    only = keys.drop_duplicates()
    only = only[only["key"].map(owners) == 1]["set"].value_counts()
    rows = []
    for i, s in enumerate(sets):
        alone = single[s.label].iloc[-1]
        rows.append({"data set": s.label, "reflections": int(alone["n_reflections"]), "unique": int(alone["n_unique"]),
                     "completeness": float(alone["completeness"]), "only here": int(only.get(i, 0)),
                     "Laue (PETS2)": s.laue or "", "centring": s.centering, "d*max": s.dstar_max,
                     "file": s.path.name})
    notes = cell_warnings(sets)
    notes += [f"{s.label}: {s.path.name} (frame-based list; redundancy is inflated)" for s in sets if s.dynamic]
    notes += [f"{s.label}: {s.satellites} satellite reflections skipped" for s in sets if s.satellites]
    other = sorted({s.laue for s in sets if s.laue and s.laue != laue})
    if other:
        notes.append(f"Laue class {laue} used; PETS2 used {', '.join(other)} for some data sets")
    return CompletenessResult(combined, single, pd.DataFrame(rows), laue, centering, cell, float(dstar_max), notes)


def shells_text(res: CompletenessResult) -> str:
    """The combined statistics in the layout of the PETS2 logfi table."""
    lines = [f"Laue class {res.laue}, lattice {res.centering}, mean cell "
             + " ".join(f"{v:.4f}" for v in res.cell[:3]) + "  " + " ".join(f"{v:.2f}" for v in res.cell[3:])
             + f", d*max {res.dstar_max:.3f} 1/A",
             " d*-range    d-range  Nobs  Nall  Nthr  compl.  rdnd.   <I/s>"]
    for r in res.shells.itertuples():
        if r.shell == "all":
            lines.append(" " + "-" * 62)
        d_low = "Inf." if not np.isfinite(r.d_low) else f"{r.d_low:.2f}"
        lines.append(f"{r.dstar_low:4.2f}-{r.dstar_high:4.2f} {d_low:>5}-{r.d_high:4.2f} {r.n_obs:5d} {r.n_unique:5d} "
                     f"{r.n_possible:5d}  {r.completeness:6.3f} {r.redundancy:6.2f} {r.mean_i_over_sigma:7.2f}")
    return "\n".join(lines)


def summary_text(res: CompletenessResult) -> str:
    t = res.summary.copy()
    t["completeness"] = t["completeness"].map(lambda v: f"{v:.3f}")
    t["d*max"] = t["d*max"].map(lambda v: "" if v is None or v != v else f"{v:.2f}")
    return t.to_string(index=False)
