"""Format detection: path -> list of (raw) Datasets."""
from __future__ import annotations

from pathlib import Path
from typing import List

from ..core.datasets import Dataset
from . import jana, pets, pts, rprof


def detect_format(path: Path) -> str:
    if path.is_dir():
        return "jana"
    name = path.name.lower()
    if name.endswith("cif_pets"):
        return "cif_pets"
    suffix = path.suffix.lower()
    if suffix in pts.EXTENSIONS:
        return "pets2"
    if suffix in rprof.EXTENSIONS:
        return "rprof"
    if suffix in jana.JANA_EXTENSIONS:
        return "jana"
    raise ValueError(f"unknown file type: {path.name}")


def load(path) -> List[Dataset]:
    path = Path(path)
    fmt = detect_format(path)
    if fmt == "cif_pets":
        return pets.load_cif_pets(path)
    if fmt == "pets2":
        return pts.load_pts(path)
    if fmt == "rprof":
        return rprof.load_rprof(path)
    if path.is_dir():
        candidates = sorted(path.glob("*.m42"))
        if not candidates:
            raise FileNotFoundError(f"no .m42 file in {path}")
        path = candidates[0]
    return jana.load_job(path)
