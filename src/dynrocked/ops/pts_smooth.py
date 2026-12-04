"""Polynomial smoothing of frame-wise columns of a PETS2 image list (e.g. beam centres), port of
smooth_centers_alex.py. The fit is made against the frame index (0, 1, 2, ...)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from ..io.pts import ImageList


@dataclass
class SmoothResult:
    image_list: ImageList                          # with smoothed columns
    original: Dict[str, np.ndarray]
    fitted: Dict[str, np.ndarray]
    coefficients: Dict[str, np.ndarray]            # highest power first (numpy.polyfit)
    rms_change: Dict[str, float]


def smooth_columns(image_list: ImageList, columns: Sequence[str], order: int = 1) -> SmoothResult:
    """Replace each column by its polynomial fit of the given order."""
    table = image_list.table
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise ValueError(f"column(s) {missing} not in the image list; available: {', '.join(table.columns)}")
    if "imgname" in columns:
        raise ValueError("'imgname' cannot be smoothed")
    if order < 0 or order >= len(table):
        raise ValueError(f"polynomial order must be between 0 and {len(table) - 1}")
    x = np.arange(len(table), dtype=float)
    new = table.copy()
    original, fitted, coeffs, rms = {}, {}, {}, {}
    for col in columns:
        y = table[col].to_numpy(float)
        c = np.polyfit(x, y, order)
        fit = np.polyval(c, x)
        new[col] = fit
        original[col], fitted[col], coeffs[col] = y, fit, c
        rms[col] = float(np.sqrt(np.mean((y - fit) ** 2)))
    out = ImageList(image_list.before, image_list.after, new, image_list.block, image_list.row_index)
    return SmoothResult(out, original, fitted, coeffs, rms)
