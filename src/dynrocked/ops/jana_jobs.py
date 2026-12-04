"""Create and edit JANA job files (m42, m50, m90, m95).

Ports of DynRock-era scripts:
  pets2jana.py / cif_pets_to_m95_m42_m50.py   update_m42 / update_m50 / write_m90 / write_m95
  M42_editor.py                               thickness batches
and the frame flags written by the frame check (replaces edout2m42.py).
Text is edited line by line so that settings this code does not know are kept.
"""
from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..core.datasets import Dataset
from ..io.jana_format import jana9

log = logging.getLogger("dynrocked")

STARS = "*" * 79
DEFAULT_ZONE_SCALE = " 2000.001 800.0001 0.000000 0.000000                        1100\n"
DEFAULT_ZONE_ED = " 0.000000 0.000000                                          00\n"
JOB_EXTENSIONS = (".m40", ".m42", ".m50", ".m90", ".m95")


def _ub_lines(om) -> List[str]:
    return ["".join(f"{v:12.6f}" for v in row) + "\n" for row in np.asarray(om, dtype=float)]


def unique_base(base: Path) -> Path:
    """`base` if no <base>.m50 exists, else base+a ... base+g (never overwrite an existing job)."""
    if not base.with_suffix(".m50").exists():
        return base
    for suffix in "abcdefg":
        test = base.parent / (base.name + suffix)
        if not test.with_suffix(".m50").exists():
            return test
    return base.parent / (base.name + "_new")


# ---------------------------------------------------------------------------------------- cif_pets info
@dataclass
class PetsInfo:
    """What pets2jana needs from a dyn.cif_pets file besides frames and reflections."""
    cell: tuple
    wavelength: float
    om: np.ndarray
    precession: bool
    dstar_max: float
    rsg_ideal: float


def pets_info(ds: Dataset) -> PetsInfo:
    if ds.meta.om is None or ds.meta.wavelength is None:
        raise ValueError("the cif_pets data has no orientation matrix or wavelength")
    cell = ds.meta.cell
    if cell is None:
        from ..core.lattice import unit_cell_parameters
        c = unit_cell_parameters(ds.meta.om)
        cell = (c["a"], c["b"], c["c"], c["alpha"], c["beta"], c["gamma"])
    text = ds.meta.details or ""

    def number(label: str, kind=float):
        m = re.search(rf"{label}\s*:\s*([-+0-9.eE]+)", text)
        try:
            return kind(m.group(1)) if m else None
        except ValueError:
            return None

    merged, step = number("merged frames", int), number("step between frames", int)
    rsg = max(0.4, min(0.9, step / merged)) if merged and step else 0.6
    return PetsInfo(tuple(cell), float(ds.meta.wavelength), np.asarray(ds.meta.om, dtype=float),
                    (ds.meta.geometry or "").lower() == "precession", number("dstarmax") or 0.8, rsg)


# ---------------------------------------------------------------------------------------- m42
def _frame_lines(frame: pd.Series, flags: str = "      T   1\n") -> str:
    values = "".join(jana9(frame[c]) for c in ("u", "v", "w", "alpha", "beta", "phi"))
    return f"{values}{flags}"


def update_m42(ds: Dataset, info: PetsInfo, template: Optional[str] = None) -> str:
    """m42 text for the frames of `ds`. With a template (text of an existing m42) its settings, frame flags,
    scales and thicknesses are kept and only orientation matrix, nzones and the frame angles are replaced."""
    frames = ds.frames.reset_index(drop=True)
    for col in ("u", "v", "w"):
        if col not in frames:
            frames[col] = 0.0
    out: List[str] = []
    if not template:
        out += ["commands\n", "calcdyn 1 usewks 0 scalefc 1 usetwver 0\n",
                f"threads 8 tiltcorr 1 iedt {0 if info.precession else 1}\n",
                f"nzones {len(frames)} intsteps 128\n", "ormat\n", *_ub_lines(info.om),
                f"omega 0 gmax {info.dstar_max + 0.05:.2f} sgmax 0.01 sgmaxr 0.1 "
                f"csgmaxr {info.rsg_ideal + 0.03:.2f} dsgmin 0.0015\n", "end\n", STARS + "\n"]
        for _, f in frames.iterrows():
            out += [f"# Zone {int(f.zone_id)} 0.0000\n", _frame_lines(f), DEFAULT_ZONE_SCALE, DEFAULT_ZONE_ED]
    else:
        lines = template.splitlines(keepends=True)
        if not any(ln.strip().startswith("nzones") for ln in lines) or not any(ln.strip().startswith("ormat") for ln in lines):
            raise ValueError("the m42 template has no 'nzones' or 'ormat' line")
        idx = 0
        while idx < len(lines):                                     # header up to and including nzones
            line = lines[idx]
            idx += 1
            if line.strip().startswith("nzones"):
                parts = line.split()
                out.append(f"nzones {len(frames)}" + (" " + " ".join(parts[2:]) if len(parts) > 2 else "") + "\n")
                break
            out.append(line)
        while idx < len(lines):                                     # up to and including 'ormat'
            line = lines[idx]
            idx += 1
            out.append(line)
            if line.strip().startswith("ormat"):
                break
        out += _ub_lines(info.om)                                   # replaces the three old lines
        idx += 3
        while idx < len(lines) and not lines[idx].strip().startswith("# Zone"):
            out.append(lines[idx])                                  # omega, mosaicity, end, separators ...
            idx += 1
        zones = []
        while idx < len(lines):
            line = lines[idx]
            if line.strip().startswith("s.u.") or line.startswith("---"):
                break
            if line.strip().startswith("# Zone"):
                zones.append(lines[idx:idx + 4])
                idx += 4
            else:
                idx += 1
        for i, (_, f) in enumerate(frames.iterrows()):
            out.append(f"# Zone {int(f.zone_id)} 0.0000\n")
            if i < len(zones) and len(zones[i]) == 4:
                old = zones[i][1]
                out.append(_frame_lines(f, old[54:] if len(old) > 54 else "\n"))
                out += [zones[i][2], zones[i][3]]
            else:
                out += [_frame_lines(f), DEFAULT_ZONE_SCALE, DEFAULT_ZONE_ED]
    out.append("-" * 28 + "   s.u. block   " + "-" * 35 + "\n")
    out.append(" 0.036804\n 0.000000 0.000000 0.000000\n 0.000000 0.000000 0.000000\n")
    for _, f in frames.iterrows():
        out.append(f"# Zone {int(f.zone_id)}\n 0.000000 0.000000 0.000000 0.000000\n 0.000000 0.000000\n")
    out.append("-" * 79 + "\n")
    return "".join(out)


def _number(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".") or "0"


def update_m50(template: str, cell: Sequence[float], cell_su: Optional[Sequence[float]] = None) -> str:
    """m50 text with the 'cell' line (and the 'esdcell' line, if s.u.s are given) replaced; all other lines
    stay as they are."""
    lines = template.splitlines(keepends=True)
    if not any(line.startswith("cell") for line in lines):
        raise ValueError("the m50 template has no 'cell' line")
    for i, line in enumerate(lines):
        if line.startswith("cell"):
            lines[i] = "cell " + " ".join(_number(c) for c in cell) + "\n"
        elif line.startswith("esdcell") and cell_su is not None:
            lines[i] = "esdcell " + " ".join(_number(s) for s in cell_su) + "\n"
    return "".join(lines)


# ---------------------------------------------------------------------------------------- m90 / m95
def format_m90(ds: Dataset, wavelength: float) -> str:
    """m90 reflection file. Intensities are scaled down when they would not fit into 9 characters.
    Systematically absent reflections are NOT removed."""
    r = ds.reflections
    io, sg = r["Io"].to_numpy(float), r["Isigma"].to_numpy(float)
    exponent = np.ceil(np.log10(io.max()) - 6) if len(io) and io.max() > 0 else 0
    if exponent > 0:
        factor = 10 ** (-exponent)
        io, sg = io * factor, sg * factor
    out = [f"eformat91 0\ndatblock Block1\nnref {len(r)} obslim 3 sctom90 1 norefitems 1 diffscales 1 dataave 0 "
           "scalelim 10 hklf5 0\n", "wshelxa -999 wshelxb -999\n",
           f"radtype 3 dattype 1\nlambda {wavelength:.5f} lpfactor 3\ndatcolltemp 293\nend\nData Block1\n"]
    for i, (h, k, l, zone) in enumerate(r[["h", "k", "l", "zone_id"]].to_numpy(int)):
        out.append(f"{h:4d}{k:4d}{l:4d}{io[i]:9.1f}{sg[i]:9.1f}{zone:4d}"
                   "   0   1  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000   0.000000E+00"
                   f"{i + 1:12d}001\n")
    return "".join(out)


def format_m95(ds: Dataset, info: PetsInfo, source_name: str = "dummy.cif_pets") -> str:
    """Header-only m95 (JANA's 'create refinement reflection file' will not work with it)."""
    n = len(ds.reflections)
    cell = "".join(f"{c:9.4f}" for c in info.cell)
    return ("commcell" + cell + "\ncommcellesd 0 0 0 0 0 0\ntrcell\n"
            "    1.000000    0.000000    0.000000\n    0.000000    1.000000    0.000000\n"
            "    0.000000    0.000000    1.000000\n"
            f"refblock Block1\nsourcefile {source_name}\n"
            "difcode 15 correspond 1 corrlp -1 corrabs 0 hklf5 0 useexpcorr 1\n"
            f"lambda {info.wavelength:.5f} radtype 3 polarization 3 datcolltemp 293\n"
            f"nref {n} ndim95 3 nlines {2 * n} scmax 1 scale 1\n"
            "cell" + cell + "\normat\n" + "".join(_ub_lines(info.om)) + "run 32 1\nend\nData Block1\n")


def new_job_folder(cif_pets: Path, job_name: str) -> Path:
    """Subfolder <job_name> next to the cif_pets file; <job_name>_2, _3 ... if that one already holds the job."""
    folder = Path(cif_pets).parent / job_name
    n = 2
    while folder.exists() and any(folder.glob(job_name + ".m*")):
        folder = Path(cif_pets).parent / f"{job_name}_{n}"
        n += 1
    return folder


def create_job_from_pets(ds: Dataset, template_base: Path, out_base: Path, source_name: str,
                         update_geometry: bool = True, update_cell: bool = True) -> List[Path]:
    """New job <out_base>.m40/.m42/.m50/.m90/.m95 from a cif_pets dataset and a template job:
       m40 copied unchanged; m42 settings kept, orientation matrix and frame angles from the cif_pets
       (scales and thicknesses kept) if `update_geometry`, else copied; m50 with the cell and its s.u.s of the
       cif_pets if `update_cell`, else copied; m90 written from the cif_pets; m95 header only."""
    template_base = Path(template_base).with_suffix("")
    for ext in (".m40", ".m42", ".m50"):
        if not template_base.with_suffix(ext).is_file():
            raise FileNotFoundError(f"template job file {template_base.with_suffix(ext)} not found")
    if out_base.with_suffix(".m50").exists() or out_base.with_suffix(".m42").exists():
        raise FileExistsError(f"{out_base} already exists: a job is never overwritten")
    info = pets_info(ds)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    m42_text = template_base.with_suffix(".m42").read_text()
    m50_text = template_base.with_suffix(".m50").read_text()
    texts = {".m42": update_m42(ds, info, m42_text) if update_geometry else m42_text,
             ".m50": update_m50(m50_text, info.cell, ds.meta.cell_su) if update_cell else m50_text,
             ".m90": format_m90(ds, info.wavelength), ".m95": format_m95(ds, info, source_name)}
    shutil.copyfile(template_base.with_suffix(".m40"), out_base.with_suffix(".m40"))
    written = [out_base.with_suffix(".m40")]
    for ext, text in texts.items():
        out_base.with_suffix(ext).write_text(text)
        written.append(out_base.with_suffix(ext))
    return written


# ---------------------------------------------------------------------------------------- thickness batches
@dataclass
class ThicknessBatches:
    batch_id: np.ndarray          # per frame, 1-based
    factor: np.ndarray            # 1/cos(alpha)
    monotonic: np.ndarray         # 1/cos(alpha) for alpha >= 0, 2 - 1/cos(alpha) for alpha < 0
    step: float                   # width of one batch in units of the thickness factor
    table: pd.DataFrame           # batch, frames, alpha_low, alpha_high, factor_low, factor_high


def assign_thickness_batches(alpha: Sequence[float], n_batches: int) -> ThicknessBatches:
    """Split frames into batches of similar path length 1/cos(alpha) through the crystal (one refined
    thickness parameter per batch). Negative angles use 2 - 1/cos so that the function rises monotonically."""
    alpha = np.asarray(alpha, dtype=float)
    n = len(alpha)
    if n_batches < 1 or n_batches > n:
        raise ValueError(f"number of batches must be between 1 and the number of frames ({n})")
    factor = 1 / np.cos(np.radians(alpha))
    mono = np.where(alpha < 0, 2 - factor, factor)
    span = mono.max() - mono.min()
    if span <= 0:
        raise ValueError("all frames have the same thickness factor: batches cannot be assigned")
    step = span / n_batches
    ids = np.minimum(((mono - mono.min()) / step).astype(int) + 1, n_batches)
    ids[0], ids[-1] = 1, n_batches
    rows = []
    for i in range(n_batches):
        lo, hi = mono.min() + step * i, mono.min() + step * (i + 1)
        a = lambda t: (-1 if t < 1 else 1) * np.degrees(np.arccos(1 / (2 - t if t < 1 else t)))
        a_lo, a_hi = a(lo), a(hi)
        rows.append({"batch": i + 1, "frames": int((ids == i + 1).sum()), "alpha_low": a_lo, "alpha_high": a_hi,
                     "factor_low": 1 / np.cos(np.radians(a_lo)), "factor_high": 1 / np.cos(np.radians(a_hi))})
    return ThicknessBatches(ids, factor, mono, step, pd.DataFrame(rows))




# ---------------------------------------------------------------------------------------- frame lines
def _edit_frame_lines(m42_text: str, n_expected: int, edit: Callable[[int, str], str]) -> str:
    """Apply edit(frame_index, line) to the first line of every frame (the line after '# Zone' with the T/F flag
    in column 61) of all blocks, in file order; the s.u. block is left alone."""
    lines = m42_text.splitlines(keepends=True)
    out, i, prev_zone = [], 0, False
    for n, line in enumerate(lines):
        if line.startswith("---"):                             # s.u. block: keep the rest as it is
            out.extend(lines[n:])
            break
        if prev_zone and len(line.rstrip("\r\n")) >= 61 and line[60] in "TF":
            if i >= n_expected:
                raise ValueError(f"the m42 has more frame lines than the {n_expected} expected")
            line = edit(i, line)
            i += 1
        prev_zone = line.startswith("# Zone")
        out.append(line)
    if i != n_expected:
        raise ValueError(f"the m42 has {i} frame lines but {n_expected} were expected")
    return "".join(out)


def set_thickness_batches(m42_text: str, batch_id: Sequence[int]) -> str:
    """m42 text whose frame lines carry the new thickness batch id (the last field of the first frame line)."""
    return _edit_frame_lines(m42_text, len(batch_id), lambda i, line: line[:61] + f"{int(batch_id[i]):>4d}" + "\n")


def set_frame_flags(m42_text: str, deactivate: Sequence[bool]) -> str:
    """m42 text in which the frames marked True are switched off ('T' -> 'F' in column 61); the flags of all
    other frames stay as they are. `deactivate` has one entry per frame of all blocks, in file order."""
    return _edit_frame_lines(m42_text, len(deactivate),
                             lambda i, line: line[:60] + "F" + line[61:] if deactivate[i] else line)


def write_with_backup(path: Path, text: str) -> Path:
    """Write `text` to `path`; the previous content is kept as <path>.bak. Returns the backup path."""
    path = Path(path)
    backup = path.with_name(path.name + ".bak")
    if path.exists():
        shutil.copyfile(path, backup)
    path.write_text(text)
    return backup
