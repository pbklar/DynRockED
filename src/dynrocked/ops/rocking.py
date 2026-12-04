"""Rocking curves from the .allint files of a JANA 'saveallint' run (see dynrocked.io.rocking)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core import diffraction as dif
from ..core.datasets import BlockMeta, Dataset
from ..io.rocking import RockingJob, read_allint, rocking_angles

log = logging.getLogger("dynrocked")


@dataclass
class RockingCurves:
    job: RockingJob
    table: pd.DataFrame                 # h k l g d2x azimuth Sg RSg DSg RSg_ok DSg_ok use  (nominal frame geometry)
    sg: np.ndarray                      # (n reflections, steps): excitation error at every sub-frame
    intensity: np.ndarray               # (n reflections, steps): calculated intensity (NaN: not calculated)

    def index(self, hkl: Tuple[int, int, int]) -> int:
        match = np.nonzero((self.table[["h", "k", "l"]].to_numpy() == np.array(hkl)).all(axis=1))[0]
        if not len(match):
            raise KeyError(f"reflection {hkl[0]} {hkl[1]} {hkl[2]} is not in the rocking curves")
        return int(match[0])

    def profile(self, hkl) -> Tuple[np.ndarray, np.ndarray]:
        i = self.index(tuple(hkl))
        return self.sg[i], self.intensity[i]

    def by_abs_sg(self) -> List[Tuple[int, int, int]]:
        """hkl sorted by |Sg| on the nominal frame (closest to the Bragg condition first)."""
        order = self.table["Sg"].abs().sort_values(kind="stable").index
        return [tuple(int(v) for v in self.table.loc[i, ["h", "k", "l"]]) for i in order]


def nominal_geometry(job: RockingJob, hkl: np.ndarray, wavelength: float) -> pd.DataFrame:
    """g, d2x, azimuth, Sg, RSg, DSg of reflections on the ORIGINAL frame the rocking curves belong to."""
    om = np.asarray(job.om, dtype=float)
    xyz = dif.xyz_from_hkl(om, hkl)
    rotated = dif.rotate(xyz, dif.goniometer_rotation(job.alpha, job.beta, job.ed_phi, job.ed_theta))
    sg = dif.excitation_error(dif.wavevector(wavelength), rotated)
    return pd.DataFrame({
        "g": np.linalg.norm(xyz, axis=1), "d2x": dif.distance_to_x_axis(rotated),
        "azimuth": dif.azimuth(rotated), "Sg": sg,
        "RSg": dif.rsg(sg, rotated, job.phi, job.geometry),
        "DSg": dif.rc_half_width_limit(sg, rotated, job.phi, job.geometry)})


def read_rocking_curves(job: RockingJob, wavelength: Optional[float] = None) -> RockingCurves:
    """Read job.steps .allint files and put the profiles of every reflection together."""
    wavelength = wavelength or job.wavelength
    if not wavelength:
        raise ValueError("wavelength unknown (not found in m90/m95): pass it explicitly")
    missing = [job.allint_file(i).name for i in (1, job.steps) if not job.allint_file(i).is_file()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found: run the new JANA job in Jana2006 "
                                f"(refinement with 0 cycles) first")

    rows: Dict[tuple, int] = {}
    chunks = []
    for step in range(job.steps):
        hkl, intensity, sg = read_allint(job.allint_file(step + 1))
        ids = np.empty(len(hkl), dtype=int)
        for n, key in enumerate(map(tuple, hkl.tolist())):
            ids[n] = rows.setdefault(key, len(rows))          # reflections in order of first appearance
        chunks.append((ids, intensity, sg))
    if not rows:
        raise ValueError("the .allint files contain no reflections")
    intensity = np.full((len(rows), job.steps), np.nan)
    sg_steps = np.full((len(rows), job.steps), np.nan)
    for step, (ids, i_values, sg_values) in enumerate(chunks):
        intensity[ids, step] = i_values
        sg_steps[ids, step] = sg_values

    hkl = np.array(list(rows), dtype=int)
    table = pd.concat([pd.DataFrame(hkl, columns=["h", "k", "l"]), nominal_geometry(job, hkl, wavelength)], axis=1)
    table["RSg_ok"] = table["RSg"] <= job.rsg_max
    table["DSg_ok"] = table["DSg"] >= job.dsg_min
    table["use"] = table["RSg_ok"] & table["DSg_ok"]
    log.info("%d rocking curves read from %d .allint files", len(table), job.steps)
    return RockingCurves(job, table, sg_steps, intensity)


def missing_allint(job: RockingJob) -> List[Path]:
    return [job.allint_file(i) for i in range(1, job.steps + 1) if not job.allint_file(i).is_file()]


def rocking_dataset(job: RockingJob, wavelength: Optional[float] = None) -> Dataset:
    """The .allint files of a simulated job as a block, as if a JANA job had been read: one frame per sub-frame
    (zone_id = point of the rocking curve), one reflection row per sub-frame with Ic and Sg from JANA. There is
    no Io. g, d2x, azimuth and Sg_frame / RSg_frame / DSg_frame (on the original frame) come from the orientation
    matrix; 'use' marks the reflections that fulfil the RSg/DSg limits of the original job."""
    wavelength = wavelength or job.wavelength
    if not wavelength:
        raise ValueError("wavelength unknown (not found in m90/m95): pass it explicitly")
    missing = missing_allint(job)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {job.steps} .allint files missing (first: {missing[0].name}). Run "
            f"{Path(job.job).name} in Jana2006 (refinement with 0 cycles) first; Jana2020 does not write them.")
    parts = []
    for step in range(1, job.steps + 1):
        hkl, intensity, sg = read_allint(job.allint_file(step))
        part = pd.DataFrame(hkl, columns=["h", "k", "l"])
        part["zone_id"], part["Ic"], part["Sg"] = step, intensity, sg
        parts.append(part)
    refl = pd.concat(parts, ignore_index=True)
    if refl.empty:
        raise ValueError("the .allint files contain no reflections")
    unique = refl[["h", "k", "l"]].drop_duplicates().to_numpy(int)
    nominal = nominal_geometry(job, unique, wavelength)
    nominal.insert(0, "h", unique[:, 0])
    nominal.insert(1, "k", unique[:, 1])
    nominal.insert(2, "l", unique[:, 2])
    nominal = nominal.rename(columns={"Sg": "Sg_frame", "RSg": "RSg_frame", "DSg": "DSg_frame"})
    nominal["use"] = ((nominal["RSg_frame"] <= job.rsg_max) & (nominal["DSg_frame"] >= job.dsg_min)).astype(int)
    refl = refl.merge(nominal, on=["h", "k", "l"], how="left")

    alphas, betas = rocking_angles(job.alpha, job.beta, job.phi, job.steps, job.geometry)
    frames = pd.DataFrame({"zone_id": np.arange(1, job.steps + 1), "alpha": alphas, "beta": betas,
                           "delta_alpha": alphas - job.alpha, "delta_beta": betas - job.beta,
                           "phi": 0.0, "EDphi": job.ed_phi, "EDtheta": job.ed_theta})
    meta = BlockMeta(origin=Path(job.job), source_format="rocking", source_block_id=job.block,
                     wavelength=wavelength, geometry=job.geometry, om=np.asarray(job.om, dtype=float),
                     info={"source": job.source, "block": job.block, "frame": job.frame, "steps": job.steps,
                           "rsg_max": job.rsg_max, "dsg_min": job.dsg_min})
    log.info("%d calculated intensities of %d reflections read from %d .allint files",
             len(refl), len(unique), job.steps)
    return Dataset(meta, frames, refl)


def profiles_csv(rc: RockingCurves) -> str:
    """Text of the Excel-readable output: geometry table, then Sg and I lines per reflection
    (column B holds the first step)."""
    lines = ["HKL,g,d2x,azimuth,Sg,RSg,Dsg,<RSgmax,>DSgmin,Ref?"]
    for row in rc.table.itertuples(index=False):
        lines.append(f"{row.h:4d}{row.k:4d}{row.l:4d}" + "".join(f",{v:10.4f}" for v in
                     (row.g, row.d2x, row.azimuth, row.Sg, row.RSg, row.DSg)) +
                     f",{int(row.RSg_ok)},{int(row.DSg_ok)},{int(row.use)}")
    lines += ["", ""]
    fmt = lambda values: "," + ",".join("" if v != v else f"{v:7.4f}" for v in values)
    for i, row in enumerate(rc.table.itertuples(index=False)):
        lines += [f"{row.h} {row.k} {row.l}", fmt(rc.sg[i]), fmt(rc.intensity[i])]
    return "\n".join(lines) + "\n"


def write_profiles_csv(rc: RockingCurves, path) -> Path:
    path = Path(path)
    path.write_text(profiles_csv(rc))
    return path
