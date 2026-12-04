"""JANA2006/2020 readers: m42 (frames), m83 (reflections), m90/m95 (wavelength).

Ported from DynRock zones.py / reflections.py. The fixed-column slices encode
knowledge about the file formats and are kept as they were.
TODO: ref reader (only needed when the .ref file holds the full Fo/Fc list, i.e. print 2/3).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.datasets import BlockMeta, Dataset

log = logging.getLogger("dynrocked")

JANA_EXTENSIONS = (".m40", ".m42", ".m50", ".m80", ".m83", ".m90", ".m95", ".ref")


def job_files(path) -> Dict[str, Path]:
    """Existing files of a JANA job, keyed by extension without dot ('m42', 'm83' ...)."""
    stem = Path(path).with_suffix("")
    return {ext[1:]: stem.with_suffix(ext) for ext in JANA_EXTENSIONS if stem.with_suffix(ext).is_file()}


# ----------------------------------------------------------------------------- m42
def read_m42(path) -> dict:
    """Parse an m42 file into plain lists: one entry per refinement block in the
    configuration part, one entry per frame in the frame part."""
    lines = Path(path).read_text().splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.strip() == "end")

    cfg = {k: [] for k in ("iedt", "tiltcorr", "nzones", "intsteps", "gmax_BW", "Sgmax_BW",
                           "Sgmax", "RSgmax", "DSgmin", "OM")}
    iedt = tiltcorr = False
    nzones = intsteps = 0
    om = None
    dsgmin = -1.0
    for i, line in enumerate(lines[:end]):
        if line.startswith("threads"):
            d = line.split()
            tiltcorr, iedt = d[3] == "1", d[5] == "1"
        elif line.startswith("nzones"):
            d = line.split()
            nzones, intsteps = int(d[1]), int(d[3])
        elif line.startswith("ormat"):
            om = np.array([ln.split() for ln in lines[i + 1:i + 4]], dtype=float)
        elif line.startswith("omega"):
            d = line.split()
            off = 2 if "sca" in line else 0
            if "dsgmin" in line:
                dsgmin = float(d[11 + off])
            for key, val in (("iedt", iedt), ("tiltcorr", tiltcorr), ("nzones", nzones),
                             ("intsteps", intsteps), ("gmax_BW", float(d[3])),
                             ("Sgmax_BW", float(d[5 + off])), ("Sgmax", float(d[7 + off])),
                             ("RSgmax", float(d[9 + off])), ("DSgmin", dsgmin), ("OM", om)):
                cfg[key].append(val)

    cols = {k: [] for k in ("zone_id", "u", "v", "w", "alpha", "beta", "phi", "in_refinement",
                            "scale", "thickness", "EDphi", "EDtheta")}
    for i, line in enumerate(lines):
        if line.startswith("# Zone"):
            nxt, scl, edc = lines[i + 1], lines[i + 2], lines[i + 3]
            cols["zone_id"].append(int(line[6:].split()[0]))
            for name, k in zip("uvw", (0, 1, 2)):
                cols[name].append(float(nxt[k * 9:k * 9 + 9]))
            cols["alpha"].append(float(nxt[27:36]))
            cols["beta"].append(float(nxt[36:45]))
            cols["phi"].append(float(nxt[45:54]))
            cols["in_refinement"].append(int(nxt[60] == "T"))
            cols["scale"].append(float(scl[:9]))
            cols["thickness"].append(float(scl[9:18]))
            cols["EDphi"].append(float(edc[:9]))
            cols["EDtheta"].append(float(edc[9:18]))
        elif line.startswith("---------------"):     # s.u. block
            break
    return {"path": Path(path), "config": cfg, "frames": cols, "commands": lines[0].strip() if lines else "",
            "header": lines[:end + 1]}


def load_m42(path) -> List[Dataset]:
    """One Dataset (frames only) per refinement block of the m42 file."""
    m42 = read_m42(path)
    cfg, frames = m42["config"], pd.DataFrame(m42["frames"])
    datasets, start = [], 0
    for i, nz in enumerate(cfg["nzones"]):
        meta = BlockMeta(origin=Path(path), source_block_id=i + 1, source_format="jana",
                         geometry="continuous" if cfg["iedt"][i] else "precession",
                         om=np.array(cfg["OM"][i], dtype=float))
        meta.stats["g_max"] = cfg["gmax_BW"][i]
        meta.stats["Sg_max"] = cfg["Sgmax"][i]
        meta.stats["RSg_max"] = cfg["RSgmax"][i]
        datasets.append(Dataset(meta, frames.iloc[start:start + nz].reset_index(drop=True), None))
        start += nz
    return datasets


# ----------------------------------------------------------------------------- m83
# line lengths of kinematical / dynamical m83 files (Jana2006 / Jana2020)
_M83_KIN = (150, 165)
_M83_DYN = (154, 155, 156, 157, 169, 170, 171, 172, 173, 174)


def read_m83(path) -> Dict[int, pd.DataFrame]:
    """Reflection tables keyed by JANA block id."""
    rows: Dict[int, list] = {}
    for line in Path(path).read_text().splitlines(keepends=True):
        n = len(line)
        zone = None
        block = 1
        if n in _M83_KIN:
            pass
        elif n in _M83_DYN:
            zone = line.split()[-1]
            if "%" in zone:
                zone, blk = zone.split("%")
                block = int(blk)
        else:
            continue
        io = float(line[29:42])
        isigma = float(line[45:57])
        fo = float(line[76:84])
        rows.setdefault(block, []).append((
            int(line[0:4]), int(line[4:8]), int(line[8:12]),
            int(zone) if zone else -1,
            io, float(line[14:27]), isigma,
            fo, float(line[86:94]),
            isigma / (2 * fo) if io >= 0.01 * isigma else 5 * np.sqrt(isigma),   # Fsigma
            1 / float(line[96:104]),                                             # Fweight
            float(line[64:74]),                                                  # wDF
            float(line[104:119]),                                                # M80Factor
            int(line[58] == "o")))
    cols = ["h", "k", "l", "zone_id", "Io", "Ic", "Isigma", "Fo", "Fc", "Fsigma", "Fweight",
            "wDF", "M80Factor", "obs_flag"]
    out = {}
    for block, data in rows.items():
        df = pd.DataFrame(data, columns=cols)
        if (df["zone_id"] < 0).all():                  # kinematical refinement: no frames
            df = df.drop(columns="zone_id")
        out[block] = df
    return out


# ----------------------------------------------------------------------------- wavelength
def _wavelength(path, block_keyword: str, block_id: int) -> Optional[float]:
    block, value = 0, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("end") or line.startswith("Data"):
                break
            if line.startswith(block_keyword):
                block = int(line.split("Block")[-1])
            elif line.startswith("lambda") and block == block_id:
                value = float(line.split()[1])
    return value


def find_wavelength(files: Dict[str, Path], block_id: int) -> Optional[float]:
    """Wavelength from m90, else m95 (like DynRock's set_wavelength)."""
    for ext, keyword in (("m90", "datblock"), ("m95", "refblock")):
        if ext in files:
            wl = _wavelength(files[ext], keyword, block_id)
            if wl:
                return wl
    return None


# ----------------------------------------------------------------------------- job
def load_job(path) -> List[Dataset]:
    """Load a JANA job (any of its files may be given): frames from m42, reflections from m83."""
    files = job_files(path)
    if "m42" not in files:
        raise FileNotFoundError(f"no .m42 file next to {path}")
    datasets = load_m42(files["m42"])
    reflections = read_m83(files["m83"]) if "m83" in files else {}
    if not reflections:
        log.warning("no reflections found (m83 missing or empty)")
    for ds in datasets:
        sid = ds.meta.source_block_id
        ds.reflections = reflections.get(sid)
        ds.meta.wavelength = find_wavelength(files, sid)
        if ds.reflections is not None:
            ds.meta.stats["reflections_from"] = "m83"    # kinematical data have no zone_id column
    return datasets
