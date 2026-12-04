"""PETS2 project files (*.pts / *.pts2 / *.pt2): settings, distortion block, the image list, the cell list
(orientation matrix, cell, centring), and the PETS2 job as a block (frames = image list) together with the files
PETS2 wrote next to it and into <job>_petsdata."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.datasets import BlockMeta, Dataset

log = logging.getLogger("dynrocked")

_TOKEN = re.compile(r'"[^"]*"|\S+')
EXTENSIONS = (".pts2", ".pts", ".pt2")
FLOAT_KEYS = ("lambda", "aperpixel", "phi", "omega", "delta", "dstarmax", "dstarmin", "reflectionsize")


def _to_float(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


@dataclass
class DistortionBlock:
    """Raw content of the 'distortions ... enddistortions' block of a PETS2 file (34 numbers)."""
    values: np.ndarray
    units: str = "percent"
    calibration: Optional[float] = None


EXPECTED_VALUES = 34            # 4 centre + 12 radial + 12 tangential + 6 Sg


def read_distortions(path) -> DistortionBlock:
    units, calibration, block, inside, found = "percent", None, [], False, False
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        tokens = raw.split("#", 1)[0].split()                 # PETS2 comments start with '#'
        if not tokens:
            continue
        key = tokens[0].lower()
        if key == "distortunits" and len(tokens) > 1:
            units = tokens[1].lower()
        elif key in ("calibration", "aperpixel") and len(tokens) > 1 and calibration is None:
            calibration = _to_float(tokens[1])
        elif key == "distortions":
            inside, found = True, True
        elif key == "enddistortions":
            inside = False
        elif inside:
            block.extend(_to_float(t) for t in tokens)
    if not found:
        raise ValueError(f"no 'distortions' block found in {path}")
    if len(block) != EXPECTED_VALUES:
        raise ValueError(f"expected {EXPECTED_VALUES} numbers in the distortions block, found {len(block)}")
    if units not in ("percent", "pixels"):
        raise ValueError(f"distortunits must be 'percent' or 'pixels', found {units!r}")
    return DistortionBlock(np.array(block), units, calibration)


@dataclass
class ImageList:
    """The image table of a PETS2 file together with the text around it (to write it back unchanged)."""
    before: List[str]
    after: List[str]
    table: pd.DataFrame
    block: List[str] = field(default_factory=list)          # original lines of the table (incl. comments)
    row_index: List[int] = field(default_factory=list)      # index into `block` of every table row

    def to_text(self) -> str:
        """The file with the values of `table` written back. Only values that changed are replaced, in the
        original line, with the number of decimals of the original value, so the layout stays as PETS wrote it."""
        columns = list(self.table.columns)
        original = _parse_rows(self.block, self.row_index, columns)
        numeric = [c for c in columns if c != "imgname"]
        same = (self.table[numeric] == original[numeric]) | (self.table[numeric].isna() & original[numeric].isna())
        lines = list(self.block)
        for r in np.nonzero((~same).any(axis=1).to_numpy())[0]:
            bi = self.row_index[r]
            line = lines[bi]
            for col in (c for c in numeric if not same.iloc[r][c]):
                s, e = [(m.start(), m.end()) for m in _TOKEN.finditer(line)][columns.index(col)]
                token = line[s:e]
                decimals = len(token.split(".")[1]) if "." in token and "E" not in token.upper() else 4
                line = line[:s] + f"{float(self.table.at[self.table.index[r], col]):.{decimals}f}" + line[e:]
            lines[bi] = line
        return "".join(self.before) + "".join(lines) + "".join(self.after)


def _parse_rows(block: List[str], row_index: List[int], columns: List[str]) -> pd.DataFrame:
    rows = [[t.strip('"') for t in _TOKEN.findall(block[i])] for i in row_index]
    df = pd.DataFrame(rows, columns=columns)
    for col in df.columns:
        if col != "imgname":
            df[col] = pd.to_numeric(df[col], errors="raise")
    return df


# Image list of older PETS2 versions (no 'imagelistheader'); order as in the '#columns:' comment of those files.
OLD_IMAGELIST_COLUMNS = ("imgname", "alpha", "beta", "domega", "intscale", "magcorr", "elliamp", "elliph",
                         "useforcalc", "alphaorig", "betaorig", "domegaorig")


def read_imagelist(path) -> ImageList:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    columns: Optional[List[str]] = None
    start = end = None
    for i, line in enumerate(lines):
        text = line.strip()
        if text.startswith("imagelistheader"):
            columns = text.split()[1:]
        elif text == "imagelist":
            start = i + 1
        elif text == "endimagelist" and start is not None:
            end = i
            break
    if start is None:
        raise ValueError(f"{path}: no 'imagelist' block found")
    end = len(lines) if end is None else end
    block = lines[start:end]
    row_index = [i for i, line in enumerate(block) if line.strip() and not line.lstrip().startswith("#")]
    if columns is None:                                     # older PETS2: fixed columns, no header line
        width = len(_TOKEN.findall(block[row_index[0]])) if row_index else len(OLD_IMAGELIST_COLUMNS)
        if width > len(OLD_IMAGELIST_COLUMNS):
            raise ValueError(f"{path}: image list without 'imagelistheader' has {width} columns, "
                             f"expected at most {len(OLD_IMAGELIST_COLUMNS)}")
        columns = list(OLD_IMAGELIST_COLUMNS[:width])
    return ImageList(lines[:start], lines[end:], _parse_rows(block, row_index, columns), block, row_index)


def write_imagelist(image_list: ImageList, path) -> Path:
    path = Path(path)
    path.write_text(image_list.to_text(), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------ settings
def read_settings(path) -> Dict[str, object]:
    """Single-line keywords of a PETS2 file: {keyword: value}. Numbers of FLOAT_KEYS become float (the first
    value of the line), 'virtualframes' becomes (merge, step, ...) as ints, 'geometry' a lower-case word;
    everything else stays a list of the words after the keyword. Blocks (imagelist ... endimagelist,
    distortions ... enddistortions, ...) are skipped."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    words = [ln.split("#", 1)[0].split() for ln in lines]
    block_ends = {w[0].lower() for w in words if w and w[0].lower().startswith("end")}
    out: Dict[str, object] = {}
    end = None
    for tokens in words:
        if not tokens:
            continue
        key = tokens[0].lower()
        if end is not None:
            if key == end:
                end = None
            continue
        if "end" + key in block_ends:
            end = "end" + key
            continue
        values = tokens[1:]
        try:
            if key in FLOAT_KEYS and values:
                out[key] = _to_float(values[0])
            elif key == "virtualframes" and values:
                out[key] = tuple(int(float(v)) for v in values)
            elif key == "geometry" and values:
                out[key] = values[0].lower()
            else:
                out[key] = values
        except ValueError:
            out[key] = values
    return out


# ------------------------------------------------------------------------------------------ cell list
@dataclass
class CellItem:
    """One `cellItem ... endCellItem` entry of the cell list (in the *.pts2 file or <job>_petsdata/<job>.celllist)."""
    flags: List[str]
    name: str = ""
    ub: Optional[np.ndarray] = None               # 3x3 orientation matrix (rows as in the file = UB of the cif_pets)
    cell: Optional[tuple] = None
    cell_su: Optional[tuple] = None
    symmetry: str = ""                            # PETS2 crystal-system letter (a m o t h c)
    centering: str = "P"
    qvec: Optional[tuple] = None                  # modulation vector (modulated structures)


def read_cell_items(text: str) -> List[CellItem]:
    items: List[CellItem] = []
    cur: Optional[CellItem] = None
    rows: List[List[float]] = []
    matrix = None
    for line in text.splitlines():
        w = line.split("#", 1)[0].split()
        if not w:
            continue
        key = w[0]
        if key == "cellItem":
            cur, matrix = CellItem(flags=w[1:]), None
        elif cur is None:
            continue
        elif key == "endCellItem":
            items.append(cur)
            cur = None
        elif key in ("ubmatrix", "celldir"):
            matrix, rows = key, []
        elif matrix and len(w) == 3 and all(_is_number(x) for x in w):
            rows.append([_to_float(x) for x in w])
            if len(rows) == 3:
                if matrix == "ubmatrix":
                    cur.ub = np.array(rows)
                matrix = None
        else:
            matrix = None
            values = [_to_float(x) for x in w[1:] if _is_number(x)]
            if key == "name":
                cur.name = line.split("name", 1)[1].strip()
            elif key == "cell" and len(values) >= 6:
                cur.cell = tuple(values[:6])
            elif key == "cellsu" and len(values) >= 6:
                cur.cell_su = tuple(values[:6])
            elif key == "cellSymmetry" and len(w) > 1:
                cur.symmetry = w[1]
            elif key == "cellCentering" and len(w) > 1:
                cur.centering = w[1].upper()
            elif key == "qvec" and len(values) >= 3:
                cur.qvec = tuple(values[:3])
    return items


def _is_number(token: str) -> bool:
    try:
        _to_float(token)
        return True
    except ValueError:
        return False


def petsdata_dir(pts) -> Path:
    """The folder PETS2 writes its working files to: <folder>/<job>_petsdata."""
    pts = Path(pts)
    return pts.parent / f"{pts.stem}_petsdata"


def cell_item(pts) -> Optional[CellItem]:
    """The cell PETS2 uses: from the cell list in the *.pts2 file (newer versions) or in
    <job>_petsdata/<job>.celllist; the item flagged 'primary', else 'active', else the first."""
    pts = Path(pts)
    sources = [pts, petsdata_dir(pts) / f"{pts.stem}.celllist"]
    for src in sources:
        if not src.is_file():
            continue
        items = read_cell_items(src.read_text(encoding="utf-8", errors="replace"))
        if items:
            for flag in ("primary", "active"):
                chosen = [i for i in items if flag in i.flags]
                if chosen:
                    return chosen[0]
            return items[0]
    return None


def laue_class(settings: Dict[str, object]) -> Optional[str]:
    """Laue class PETS2 uses for frame scaling and statistics: third value of `integrationmode`
    (1 = -1 ... 5 = mmm ... 14 = m-3m; 0 = none)."""
    from ..ops.pointgroups import laue_from_number        # ops imports io, not the other way round at import time
    values = settings.get("integrationmode")
    try:
        return laue_from_number(int(float(values[2])))      # type: ignore[index]
    except (TypeError, ValueError, IndexError):
        return None


# ------------------------------------------------------------------------------------------ the PETS2 job
def related_files(pts) -> Dict[str, List[Path]]:
    """Files PETS2 wrote next to a project <stem>.pts2: <stem>*.cif_pets, *.rprofall, *.rprofstr
    (names that continue the stem with '.' or '_')."""
    pts = Path(pts)
    stem = pts.stem
    found: Dict[str, List[Path]] = {"cif_pets": [], "rprofall": [], "rprofstr": []}
    for f in sorted(pts.parent.iterdir()) if pts.parent.is_dir() else []:
        rest = f.name[len(stem):]
        if not f.is_file() or not f.name.startswith(stem) or not rest[:1] in "._":
            continue
        low = f.name.lower()
        for kind in found:
            if low.endswith("." + kind) or (kind == "cif_pets" and low.endswith("cif_pets")):
                found[kind].append(f)
                break
    logfi = petsdata_dir(pts) / "logs" / f"{stem}.logfi"
    found["logfi"] = [logfi] if logfi.is_file() else []
    return found


def kinematic_cif_pets(pts) -> Optional[Path]:
    """<job>.cif_pets (the kinematical reflection list, one line per measured reflection); if missing,
    <job>_dyn.cif_pets (frame-based; reflections of overlapping virtual frames repeat)."""
    pts = Path(pts)
    for name in (f"{pts.stem}.cif_pets", f"{pts.stem}_dyn.cif_pets"):
        if (pts.parent / name).is_file():
            return pts.parent / name
    return None


def find_pts_files(folder) -> List[Path]:
    """All *.pts2 files in a folder and its subfolders, sorted by path."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"folder not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".pts2")


def load_pts(path) -> List[Dataset]:
    """A PETS2 project as one block: frames = image list (zone_id = image number), settings in meta.info."""
    path = Path(path)
    settings = read_settings(path)
    try:
        table = read_imagelist(path).table.copy()
    except ValueError:
        log.warning("%s has no image list", path.name)
        table = pd.DataFrame()
    table.insert(0, "zone_id", np.arange(1, len(table) + 1))
    geometry = settings.get("geometry")
    item = cell_item(path)
    meta = BlockMeta(origin=path, source_format="pets2", source_block_id=1,
                     wavelength=settings.get("lambda"),
                     geometry=geometry if geometry in ("continuous", "precession") else None,
                     om=None if item is None else item.ub,
                     cell=None if item is None else item.cell, cell_su=None if item is None else item.cell_su,
                     info={"settings": settings, "geometry": geometry, "laue": laue_class(settings),
                           "centering": None if item is None else item.centering,
                           "cell_name": None if item is None else item.name,
                           "qvec": None if item is None else item.qvec,
                           "files": {k: [str(p) for p in v] for k, v in related_files(path).items()}})
    return [Dataset(meta, table, None)]
