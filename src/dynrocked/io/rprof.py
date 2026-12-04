"""Reflection profiles written by PETS2: *.rprofall (all reflections) and *.rprofstr (the stronger ones).

Every profile starts with a line '#  N' and has one line per point:
    h k l  g  Sg  RSg  Iobs  Isigma  Icalc(profile)  frame  azimuth(rad)
Blank lines separate the profiles. The points of one profile are the same reflection on consecutive frames.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ..core.datasets import BlockMeta, Dataset

log = logging.getLogger("dynrocked")

EXTENSIONS = (".rprofall", ".rprofstr")
FILE_COLUMNS = ("h", "k", "l", "g", "Sg", "RSg", "Io", "Isigma", "Ic", "zone_id", "azimuth")
INT_COLUMNS = ("h", "k", "l", "zone_id")


def read_rprof(path) -> pd.DataFrame:
    """Profile points as a table: the columns of FILE_COLUMNS (azimuth converted to degrees, as in the rest
    of dynrocked) plus 'profile', the number of the profile in the file."""
    rows: List[list] = []
    profile = 0
    for n, line in enumerate(Path(path).read_text(errors="replace").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        if text.startswith("#"):
            number = text[1:].strip()
            profile = int(number) if number.isdigit() else profile + 1
            continue
        tokens = text.split()
        if len(tokens) != len(FILE_COLUMNS):
            raise ValueError(f"{Path(path).name}, line {n}: expected {len(FILE_COLUMNS)} values, found {len(tokens)}")
        try:
            rows.append([float(t) for t in tokens] + [profile])
        except ValueError:
            raise ValueError(f"{Path(path).name}, line {n}: not a number in {text!r}") from None
    if not rows:
        raise ValueError(f"{Path(path).name} contains no reflection profiles")
    table = pd.DataFrame(rows, columns=list(FILE_COLUMNS) + ["profile"])
    for col in INT_COLUMNS + ("profile",):
        table[col] = table[col].astype(int)
    table["azimuth"] = np.degrees(table["azimuth"])
    return table


def pts_for(path) -> Path | None:
    """The PETS2 project that wrote a file: <stem>.pts2 (or .pts) in the same folder, also for names like
    <stem>_dyn.rprofall."""
    path = Path(path)
    stem = path.stem
    while True:
        for ext in (".pts2", ".pts"):
            candidate = path.with_name(stem + ext)
            if candidate.is_file():
                return candidate
        if "_" not in stem:
            return None
        stem = stem.rsplit("_", 1)[0]


def load_rprof(path) -> List[Dataset]:
    """One block with all profile points; the frame table lists the frames that occur. Wavelength and geometry
    come from the PETS2 project next to the file, if there is one."""
    path = Path(path)
    refl = read_rprof(path)
    frames = pd.DataFrame({"zone_id": np.unique(refl["zone_id"].to_numpy())})
    meta = BlockMeta(origin=path, source_format="rprof", source_block_id=1,
                     info={"profiles": int(refl["profile"].nunique()),
                           "strong_only": path.suffix.lower() == ".rprofstr"})
    pts = pts_for(path)
    if pts is not None:
        from .pts import read_settings
        try:
            settings = read_settings(pts)
            meta.wavelength = settings.get("lambda")
            meta.geometry = settings.get("geometry")
            meta.info["pts"] = str(pts)
        except (OSError, ValueError) as exc:
            log.warning("%s: could not read %s: %s", path.name, pts.name, exc)
    log.info("%s: %d profiles, %d points", path.name, meta.info["profiles"], len(refl))
    return [Dataset(meta, frames, refl)]
